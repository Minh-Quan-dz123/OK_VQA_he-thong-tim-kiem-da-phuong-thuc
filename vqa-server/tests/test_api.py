"""
test_api.py — Kiểm thử VQA API với MockVLM (không nạp model, chạy trong vài giây).

Chạy (ở thư mục gốc repo):
    python -m pytest vqa-server/tests -v

Ảnh dùng để test được TẠO NGAY trong bộ nhớ bằng PIL (ô vuông 32×32 màu đỏ),
không cần file ảnh thật trên ổ đĩa.
"""
import io
import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import app.main as main  # noqa: E402


def png_bytes() -> bytes:
    """Tạo một ảnh PNG 32×32 màu đỏ trong bộ nhớ."""
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), "red").save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def client(monkeypatch):
    """Bật server ở chế độ mock. "with" để chạy lifespan (nạp VLM giả)."""
    monkeypatch.setenv("VQA_MOCK", "true")
    # Cố định style prompt khi test, không phụ thuộc VQA_PROMPT_STYLE trong .env của từng máy
    monkeypatch.setenv("VQA_PROMPT_STYLE", "plan")
    with TestClient(main.app) as c:
        yield c


def post(client, question="What animal is this?", contexts=None, image=None, **extra):
    data = {"question": question, **extra}
    if contexts is not None:
        data["contexts_json"] = contexts if isinstance(contexts, str) else json.dumps(contexts)
    files = {"image": ("x.png", image if image is not None else png_bytes(), "image/png")}
    return client.post("/api/v1/vqa", data=data, files=files)


def test_health(client):
    j = client.get("/health").json()
    assert j["mock"] is True and j["max_image_tokens"] == 256


def test_base1_khong_context(client):
    r = post(client)
    assert r.status_code == 200
    j = r.json()
    assert j["answer"] == "unknown" and j["n_contexts"] == 0
    assert j["prompt"].endswith("Based on the image, answer the question in 1 to 3 words.")


def test_co_context_va_truong_thua_bi_bo_qua(client):
    """Gửi thẳng passages kiểu Retrieval (có score, rank...) vẫn chạy; mock trả về tiêu đề đoạn [1]."""
    ctx = [{"chunk_id": "c1", "title": "Okapi", "text": "The okapi is ...", "score": 0.9, "rank": 1},
           {"title": "Giraffe", "text": "Giraffes are ..."}]
    j = post(client, contexts=ctx).json()
    assert j["answer"] == "Okapi" and j["n_contexts"] == 2
    assert "[2] Giraffe: Giraffes are ..." in j["prompt"]


@pytest.mark.parametrize("kwargs, msg", [
    (dict(image=b"day khong phai anh"), "không phải ảnh"),
    (dict(contexts="{khong phai json"), "không phải JSON"),
    (dict(contexts=[{"title": "Okapi"}]), "cần 'text'"),
])
def test_bao_loi_ro_rang(client, kwargs, msg):
    r = post(client, **kwargs)
    assert r.status_code == 422 and msg in r.json()["detail"]


def test_thieu_cau_hoi(client):
    r = client.post("/api/v1/vqa", files={"image": ("x.png", png_bytes(), "image/png")})
    assert r.status_code == 422
