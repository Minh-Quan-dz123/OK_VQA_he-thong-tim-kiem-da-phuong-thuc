"""
test_api.py — Kiểm thử HyDE API ở chế độ MOCK (không nạp model, chạy trong vài giây).

Chạy: python -m pytest hyde-server/tests -v
"""
import io
import math
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import app.main as main  # noqa: E402
from app.mock import MockEncoder  # noqa: E402


def png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), "green").save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("HYDE_MOCK", "true")
    with TestClient(main.app) as c:
        yield c


def post(client, question="How long do these animals live?", image=None):
    return client.post("/api/v1/hyde", data={"question": question},
                       files={"image": ("x.png", image if image is not None else png_bytes(), "image/png")})


def test_health(client):
    j = client.get("/health").json()
    assert j["mock"] is True and j["max_new_tokens"] == 160


def test_hyde_tra_ve_dung_dinh_dang_cho_retrieval(client):
    r = post(client)
    assert r.status_code == 200
    j = r.json()
    assert "How long do these animals live?" in j["hypothetical_document"]
    v = j["query_vector"]
    assert len(v) == 1024 and math.isclose(math.sqrt(sum(x * x for x in v)), 1.0, rel_tol=1e-5)
    assert j["used_fallback"] is False


def test_mock_encoder_xac_dinh():
    """Cùng văn bản -> cùng vector; khác văn bản -> khác vector."""
    e = MockEncoder()
    assert e.encode_one("zebra") == e.encode_one("zebra")
    assert e.encode_one("zebra") != e.encode_one("okapi")


def test_anh_hong_va_thieu_cau_hoi(client):
    assert post(client, image=b"khong phai anh").status_code == 422
    r = client.post("/api/v1/hyde", files={"image": ("x.png", png_bytes(), "image/png")})
    assert r.status_code == 422
