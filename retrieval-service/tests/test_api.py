"""
test_api.py — Kiểm thử FastAPI server với service GIẢ (không cần Docker, Java hay model).
=======================================================================================

TestClient của FastAPI gửi request "như thật" vào app ngay trong bộ nhớ, không
mở cổng mạng. Ta thay load_settings và build_service bằng bản giả (monkeypatch),
nên server khởi động tức thì.

Chạy: python -m pytest retrieval-service/tests -v
"""
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import app.main as main  # noqa: E402
from test_fusion_service import FakeDense, FakeReranker, FakeSparse, fake_fetch  # noqa: E402
from app.service import RetrievalService  # noqa: E402


class FakeSettings:
    reranker_model_id, reranker_revision, bm25_k1, bm25_b, rrf_k = "fake", "rev", 0.9, 0.4, 60


@pytest.fixture
def client(monkeypatch):
    """Tạo TestClient với service giả. "with" để chạy lifespan (bật/tắt server)."""
    sparse, dense = FakeSparse(), FakeDense()
    sparse.num_docs, dense.num_points = 4, 4
    monkeypatch.setattr(main, "load_settings", lambda: FakeSettings())
    monkeypatch.setattr(main, "build_service",
                        lambda s, load_reranker=True: RetrievalService(sparse, dense, FakeReranker(), fake_fetch))
    with TestClient(main.app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["lucene_docs"] == 4


def test_retrieve_dung_format_ke_hoach(client):
    """Gửi đúng request mẫu trong kế hoạch (chỉ 4 trường) thì phải chạy với giá trị mặc định."""
    r = client.post("/api/v1/retrieve", json={
        "hypothetical_document": "The image shows a zebra...",
        "query_vector": [0.1] * 1024, "top_k_retrieval": 50, "top_k_rerank": 3})
    assert r.status_code == 200
    ps = r.json()["passages"]
    assert [p["chunk_id"] for p in ps] == ["c4", "c3", "c1"]
    assert {"chunk_id", "title", "text", "score"} <= set(ps[0])


def test_mode_sai_bi_chan_boi_pydantic(client):
    r = client.post("/api/v1/retrieve", json={"hypothetical_document": "q", "mode": "abc"})
    assert r.status_code == 422


def test_thieu_vector_bao_loi_ro_rang(client):
    r = client.post("/api/v1/retrieve", json={"hypothetical_document": "q", "mode": "dense"})
    assert r.status_code == 422
    assert "query_vector" in r.json()["detail"]
