"""
main.py — FastAPI HyDE Server (giai đoạn 1 của kế hoạch).
========================================================

    POST /api/v1/hyde : ảnh + câu hỏi -> hypothetical_document (P_hypo) + query_vector (V_query)
    GET  /health      : model nào đang chạy, thật hay mock
    GET  /docs        : trang thử API (upload ảnh ngay trên trình duyệt)

Cổng theo quy ước: HyDE 8001, Retrieval 8002, VQA 8003.

Chạy (ở thư mục gốc repo, venv hyde-server):
    Mock (khởi động tức thì, để thử API và ghép Pipeline):
        $env:HYDE_MOCK="true"; python -m uvicorn app.main:app --app-dir hyde-server --port 8001
    Thật (nạp Qwen2.5-VL ~7,6GB + BGE-M3 ~2,3GB RAM):
        python -m uvicorn app.main:app --app-dir hyde-server --port 8001

Lưu ý tốc độ ở chế độ thật trên laptop: VQA sinh ~4 token mất ~45 giây; HyDE sinh tới 160
token nên có thể mất RẤT lâu (hàng chục phút). Muốn thử nhanh trên laptop thì giảm độ dài:
    $env:HYDE_MAX_NEW_TOKENS="40"
Chạy hàng loạt thì dùng Kaggle (buổi 6). Server ở đây chủ yếu để Pipeline gọi đúng API.

Thiết kế giống VQA Server (chặng 5, buổi 6): endpoint dùng "def" (luồng phụ) + KHÓA,
để một yêu cầu chạy lâu không làm cả server "đứng hình", và VLM xử lý lần lượt từng câu.
"""
from __future__ import annotations

import io
import os
import threading
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from .config import load_embed_settings, load_vlm_settings
from .hyde_prompt import build_hyde_prompt, clean_hypothetical
from .schemas import HydeResponse

MAX_IMAGE_BYTES = 10 * 1024 * 1024
STATE: dict = {}
LOCK = threading.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Nạp VLM + encoder MỘT lần khi server bật (thật hoặc mock, tùy biến HYDE_MOCK)."""
    mock = os.getenv("HYDE_MOCK", "false").lower() == "true"
    vlm_s = load_vlm_settings()
    if mock:
        from .mock import MockEncoder, MockHydeVLM

        STATE["vlm"], STATE["encoder"] = MockHydeVLM(), MockEncoder()
        STATE["embed_model"] = "mock"
    else:
        from .embedding import HydeEncoder
        from .vlm import QwenVLM

        emb_s = load_embed_settings()          # đọc model/revision BGE-M3 từ file meta chặng 3
        STATE["vlm"], STATE["encoder"] = QwenVLM(vlm_s), HydeEncoder(emb_s)
        STATE["embed_model"] = f"{emb_s.model_id}@{emb_s.revision[:10]}"
    STATE["vlm_s"], STATE["mock"] = vlm_s, mock
    print(f"HyDE Server sẵn sàng | {'MOCK' if mock else vlm_s.model_id} | max_new_tokens={vlm_s.max_new_tokens}")
    yield
    STATE.clear()


app = FastAPI(title="OK-VQA HyDE Server", version="1.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    s = STATE["vlm_s"]
    return {"status": "ok", "mock": STATE["mock"],
            "vlm_model": "mock" if STATE["mock"] else f"{s.model_id}@{s.revision[:10]}",
            "embed_model": STATE["embed_model"], "max_new_tokens": s.max_new_tokens,
            "busy": LOCK.locked()}


@app.post("/api/v1/hyde", response_model=HydeResponse)
def hyde(
    image: UploadFile = File(..., description="Ảnh (jpg/png)"),
    question: str = Form(..., min_length=1, description="Câu hỏi"),
) -> dict:
    """Ảnh + câu hỏi -> P_hypo + V_query.

    Các bước (giống hệt hyde_batch.run_hyde trên Kaggle, chỉ khác là xử lý một câu):
        1. Đọc và kiểm tra ảnh
        2. VLM viết đoạn văn theo prompt kiểu B (hyde_prompt.build_hyde_prompt)
        3. Làm sạch thành P_hypo (hyde_prompt.clean_hypothetical)
        4. BGE-M3 encode P_hypo thành V_query
    """
    data = image.file.read(MAX_IMAGE_BYTES + 1)
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(413, "Ảnh lớn hơn 10MB")
    try:
        pil = Image.open(io.BytesIO(data))
        pil.load()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(422, "File gửi lên không phải ảnh hợp lệ")

    with LOCK:
        out = STATE["vlm"].generate(pil, build_hyde_prompt(question))
        p_hypo = clean_hypothetical(out["raw_output"], question=question)
        t0 = time.perf_counter()
        vector = STATE["encoder"].encode_one(p_hypo)
        embed_seconds = round(time.perf_counter() - t0, 3)

    s = STATE["vlm_s"]
    return {"hypothetical_document": p_hypo, "query_vector": vector, "raw_output": out["raw_output"],
            "used_fallback": p_hypo == question.strip(), "n_words": len(p_hypo.split()),
            "n_image_tokens": out["n_image_tokens"], "gen_seconds": out["seconds"], "embed_seconds": embed_seconds,
            "vlm_model": "mock" if STATE["mock"] else s.model_id, "embed_model": STATE["embed_model"],
            "mock": STATE["mock"]}
