"""
server.py — GPU backend của bản demo: bọc engine.DemoEngine thành API HTTP.
==========================================================================

Chạy trên Kaggle (2 GPU T4), mở ra Internet qua đường hầm cloudflared, laptop gọi vào:

    GET  /health   : trạng thái, tên model, có đang bận không
    POST /hyde     : multipart (image, question)            -> P_hypo + V_query
    POST /answer   : multipart (image, question, contexts)  -> ứng viên + điểm + đáp án cuối
                     contexts là CHUỖI JSON: {"adv1": [{"title", "text"}, ...], "adv2": [...]}

Bảo vệ bằng mã truy cập: mọi request (trừ /health) phải có header X-Demo-Token trùng mã server
in ra lúc bật. Đường hầm cloudflared là địa chỉ công khai, không có mã thì ai biết địa chỉ cũng
dùng được GPU của bạn.

Xử lý LẦN LƯỢT (khóa LOCK), giống vqa-server: GPU chỉ chạy một câu một lúc, câu sau chờ.
Hàm xử lý là `def` thường (không async): FastAPI chạy nó ở luồng phụ, nên /health vẫn trả lời
trong lúc model đang bận.

Thử trên laptop KHÔNG cần GPU (model giả, xem mock.py):
    python demo/backend/server.py --mock --port 8010
"""
from __future__ import annotations

import argparse
import io
import json
import secrets
import sys
import threading
from pathlib import Path

from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

MAX_IMAGE_BYTES = 10 * 1024 * 1024


def read_image(upload: UploadFile) -> Image.Image:
    """Đọc ảnh tải lên; quá 10MB hoặc không phải ảnh thì trả lỗi HTTP rõ ràng."""
    data = upload.file.read(MAX_IMAGE_BYTES + 1)
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(413, "Ảnh lớn hơn 10MB")
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(422, "File gửi lên không phải ảnh hợp lệ")
    return img.convert("RGB")


def parse_contexts(raw: str) -> dict[str, list[dict]]:
    """Kiểm tra chuỗi JSON đoạn văn: phải là {nguồn: [{"title", "text"}, ...]}."""
    try:
        data = json.loads(raw or "{}")
    except json.JSONDecodeError:
        raise HTTPException(422, "contexts không phải JSON hợp lệ")
    if not isinstance(data, dict):
        raise HTTPException(422, "contexts phải là object {nguồn: [đoạn văn]}")
    out = {}
    for src, items in data.items():
        if not isinstance(items, list) or not all(isinstance(x, dict) and "text" in x for x in items):
            raise HTTPException(422, f"contexts[{src}] phải là danh sách {{title, text}}")
        out[src] = [{"title": x.get("title", ""), "text": x["text"]} for x in items]
    return out


def create_app(engine, token: str | None, info: dict | None = None) -> FastAPI:
    """Tạo ứng dụng FastAPI quanh một engine đã nạp model.

    Tham số:
        engine : engine.DemoEngine (model thật hoặc giả)
        token  : mã truy cập; None thì không kiểm tra (chỉ nên dùng khi test)
        info   : thông tin hiển thị ở /health (tên model, revision, ...)
    """
    app = FastAPI(title="OK-VQA demo GPU backend", version="1.0")
    lock = threading.Lock()
    info = dict(info or {})

    def check(x_demo_token: str | None) -> None:
        """Sai mã truy cập thì trả 401."""
        if token and not secrets.compare_digest(x_demo_token or "", token):
            raise HTTPException(401, "Sai hoặc thiếu mã truy cập (header X-Demo-Token)")

    @app.get("/health")
    def health() -> dict:
        """Kiểm tra server còn sống không, có đang xử lý câu nào không."""
        return {"status": "ok", "busy": lock.locked(), **info}

    @app.post("/hyde")
    def hyde(image: UploadFile = File(...), question: str = Form(..., min_length=1),
             x_demo_token: str | None = Header(None)) -> dict:
        """Bước 1: ảnh + câu hỏi -> P_hypo + V_query."""
        check(x_demo_token)
        img = read_image(image)
        with lock:
            return engine.hyde(img, question)

    @app.post("/answer")
    def answer(image: UploadFile = File(...), question: str = Form(..., min_length=1),
               contexts: str = Form("{}"), x_demo_token: str | None = Header(None)) -> dict:
        """Bước 3: ảnh + câu hỏi + đoạn văn -> ứng viên có điểm + đáp án cuối."""
        check(x_demo_token)
        img = read_image(image)
        ctx = parse_contexts(contexts)
        with lock:
            return engine.answer(img, question, ctx)

    return app


def build_mock_engine():
    """Engine với model giả (mock.py): chạy được trên mọi máy, không tải model nào."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from demo.backend import loader
    from demo.backend.engine import DemoEngine
    from demo.backend.mock import MockEncoder, MockVLM

    loader.setup()
    vlm = MockVLM()
    return DemoEngine(vlm, vlm, MockEncoder())


def main() -> None:
    """Chạy server trên laptop với model giả (bản thật bật từ notebook Kaggle)."""
    ap = argparse.ArgumentParser(description="GPU backend của demo (bản model giả để thử trên laptop)")
    ap.add_argument("--mock", action="store_true", help="dùng model giả (bắt buộc khi chạy bằng file này)")
    ap.add_argument("--port", type=int, default=8010)
    ap.add_argument("--token", default=None, help="mã truy cập; bỏ trống thì không kiểm tra")
    args = ap.parse_args()
    if not args.mock:
        raise SystemExit("Bản model thật chạy bằng notebook demo/kaggle/okvqa_demo_backend.ipynb. "
                         "Trên laptop dùng: python demo/backend/server.py --mock")
    import uvicorn

    app = create_app(build_mock_engine(), args.token, {"mock": True, "vlm_model": "mock", "hyde_model": "mock"})
    print(f"GPU backend (MODEL GIẢ) chạy ở http://127.0.0.1:{args.port}")
    uvicorn.run(app, host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
