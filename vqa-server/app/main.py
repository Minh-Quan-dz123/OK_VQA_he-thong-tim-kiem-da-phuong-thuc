"""
main.py — FastAPI VQA Server (giai đoạn 3 của kế hoạch).
=======================================================

    POST /api/v1/vqa : ảnh + câu hỏi (+ các đoạn Wikipedia) -> câu trả lời ngắn
    GET  /health     : model nào đang chạy, thật hay mock
    GET  /docs       : trang thử API, upload ảnh ngay trên trình duyệt

Chạy (ở thư mục gốc repo, venv vqa-server đang bật):
    VLM thật (nạp ~20 giây, mỗi câu ~45 giây trên CPU):
        uvicorn app.main:app --app-dir vqa-server --port 8003
    VLM giả (khởi động tức thì, để thử API):
        $env:VQA_MOCK="true"; uvicorn app.main:app --app-dir vqa-server --port 8003

Cổng theo quy ước: HyDE 8001, Retrieval 8002, VQA 8003.

Khác với Retrieval Service (chặng 4), endpoint ở đây là "def" (không phải "async def"):
| | Retrieval (chặng 4) | VQA (chặng 5) |
|---|---|---|
| Ràng buộc | Lucene/Java chỉ an toàn trên MỘT luồng | PyTorch chạy được trên luồng phụ |
| Thời gian mỗi request | ~0,1–11 giây | ~45 giây (CPU) |
| Nếu dùng async def | | Cả server "đứng hình" 45 giây: /health cũng không trả lời |
| Chọn | async def (một luồng) | def (luồng phụ) + KHÓA để VLM xử lý lần lượt |

Vì sao cần KHÓA (Lock)? Hai request cùng lúc mà cùng chạy VLM thì hai bên giành nhau
CPU, cả hai đều chậm gấp đôi, RAM tăng vọt. Khóa bắt chúng XẾP HÀNG: xong câu này
mới tới câu kia. Giống một quầy giao dịch chỉ có một nhân viên: khách lấy số thứ tự,
nhưng bảo vệ ở cửa (/health) vẫn trả lời khách hỏi đường bình thường.
"""
from __future__ import annotations

import io
import json
import os
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from pydantic import TypeAdapter, ValidationError

from .config import load_vlm_settings
from .prompts import build_prompt, extract_answer
from .schemas import Context, VQAResponse

MAX_IMAGE_BYTES = 10 * 1024 * 1024   # 10MB; ảnh COCO chỉ khoảng 100–300KB
STATE: dict = {}
VLM_LOCK = threading.Lock()
CONTEXTS_ADAPTER = TypeAdapter(list[Context])   # kiểm tra "danh sách các Context"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Nạp VLM MỘT lần khi server bật (thật hoặc mock, tùy biến VQA_MOCK)."""
    mock = os.getenv("VQA_MOCK", "false").lower() == "true"
    s = load_vlm_settings()
    if mock:
        from .mock_vlm import MockVLM

        STATE["vlm"] = MockVLM()
    else:
        from .vlm import QwenVLM

        STATE["vlm"] = QwenVLM(s)
    STATE["settings"], STATE["mock"] = s, mock
    print(f"VQA Server sẵn sàng | VLM: {'MOCK' if mock else s.model_id}")
    yield
    STATE.clear()


app = FastAPI(title="OK-VQA VQA Server", version="1.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    s = STATE["settings"]
    return {"status": "ok", "mock": STATE["mock"],
            "model": "mock" if STATE["mock"] else s.model_id,
            "revision": None if STATE["mock"] else s.revision,
            "dtype": s.dtype, "device": s.device,
            "max_image_tokens": s.max_pixels // (28 * 28),
            "prompt_style": os.getenv("VQA_PROMPT_STYLE", "plan"),
            "busy": VLM_LOCK.locked()}   # True nếu đang có câu hỏi được xử lý


def _parse_contexts(contexts_json: str | None) -> list[dict]:
    """Mở gói chuỗi JSON thành danh sách đoạn văn, kiểm tra từng đoạn có "text".

    Rỗng / không gửi thì trả về [] (Base 1). Sai định dạng thì báo HTTP 422 nói rõ lỗi gì.
    """
    if not contexts_json or not contexts_json.strip():
        return []
    try:
        items = CONTEXTS_ADAPTER.validate_python(json.loads(contexts_json))
    except json.JSONDecodeError as e:
        raise HTTPException(422, f"contexts_json không phải JSON hợp lệ: {e}")
    except ValidationError as e:
        raise HTTPException(422, f"contexts_json sai cấu trúc (mỗi phần tử cần 'text'): {e.errors()[:2]}")
    return [c.model_dump() for c in items]


@app.post("/api/v1/vqa", response_model=VQAResponse)
def vqa(
    image: UploadFile = File(..., description="Ảnh (jpg/png)"),
    question: str = Form(..., min_length=1, description="Câu hỏi"),
    contexts_json: str | None = Form(None, description="JSON list các đoạn văn {title, text}; bỏ trống = Base 1"),
    max_words_per_context: int | None = Form(None, ge=1, description="Cắt mỗi đoạn còn N từ (tùy chọn)"),
) -> dict:
    """Ảnh + câu hỏi (+ context) -> câu trả lời ngắn.

    Các bước:
        1. Đọc và kiểm tra ảnh (dung lượng, có đúng là ảnh không)
        2. Mở gói contexts_json
        3. Tạo prompt (prompts.build_prompt, giống hệt trên Kaggle)
        4. Gọi VLM (xếp hàng qua VLM_LOCK)
        5. Lọc đáp án ngắn (prompts.extract_answer)
    """
    # File(...) và Form(...): dấu "..." nghĩa là BẮT BUỘC; thiếu thì FastAPI tự trả lỗi 422
    data = image.file.read(MAX_IMAGE_BYTES + 1)
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(413, "Ảnh lớn hơn 10MB")
    try:
        # io.BytesIO: biến dãy byte trong bộ nhớ thành "file ảo" để PIL đọc như đọc file thật
        pil = Image.open(io.BytesIO(data))
        pil.load()   # đọc hẳn dữ liệu ảnh ngay bây giờ để phát hiện file hỏng
    except (UnidentifiedImageError, OSError):
        raise HTTPException(422, "File gửi lên không phải ảnh hợp lệ")

    contexts = _parse_contexts(contexts_json)
    # Kiểu câu lệnh cuối prompt ("plan" hoặc "qwen"), chốt sau khi so sánh trên dev100 (buổi 7)
    prompt = build_prompt(question, contexts, max_words_per_context, style=os.getenv("VQA_PROMPT_STYLE", "plan"))

    with VLM_LOCK:
        out = STATE["vlm"].generate(pil, prompt)

    return {"answer": extract_answer(out["raw_output"]), "raw_output": out["raw_output"], "prompt": prompt,
            "n_contexts": len(contexts), "n_input_tokens": out["n_input_tokens"],
            "n_image_tokens": out["n_image_tokens"], "seconds": out["seconds"],
            "model": "mock" if STATE["mock"] else STATE["settings"].model_id, "mock": STATE["mock"]}
