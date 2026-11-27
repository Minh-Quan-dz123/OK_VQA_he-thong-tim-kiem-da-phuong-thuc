"""
test_fusion_service.py — Kiểm thử tự động cho RRF và luồng điều phối (KHÔNG cần Docker/model).
=============================================================================================

Chạy (ở thư mục gốc repo):
    python -m pytest retrieval-service/tests -v

Vì sao test được mà không cần Docker hay model thật?
    RetrievalService nhận các thành phần từ bên ngoài (dependency injection).
    Ở đây ta "cắm" các bản GIẢ: kết quả cố định, chạy tức thì. Nhờ vậy kiểm tra
    được LOGIC (RRF, sắp xếp, chọn top-K, xử lý lỗi) một cách độc lập, chính xác,
    trong chưa tới 1 giây. Giống thử mạch điện bằng pin thay vì cắm điện lưới.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.fusion import rrf  # noqa: E402
from app.service import RetrievalService  # noqa: E402


# ===========================================================================
# 1. RRF: kiểm tra đúng công thức S(d) = Σ 1/(k + r_s(d))
# ===========================================================================
def test_rrf_dung_cong_thuc():
    """Tính tay rồi so: A hạng 1 BM25 + hạng 3 Dense; B chỉ có hạng 1 Dense."""
    out = rrf({"sparse": ["A", "C"], "dense": ["B", "C", "A"]}, k=60)
    s = {o["chunk_id"]: o["rrf_score"] for o in out}
    assert s["A"] == pytest.approx(1 / 61 + 1 / 63)
    assert s["B"] == pytest.approx(1 / 61)
    assert s["C"] == pytest.approx(1 / 62 + 1 / 62)
    # Được cả hai nhánh "bầu" (A, C) phải đứng trên B (chỉ một nhánh bầu)
    assert [o["chunk_id"] for o in out] == ["A", "C", "B"]
    assert out[0]["ranks"] == {"sparse": 1, "dense": 3}


def test_rrf_mot_nhanh_giu_nguyen_thu_tu():
    """Chỉ một nhánh có kết quả thì RRF phải giữ nguyên thứ tự gốc."""
    out = rrf({"sparse": ["X", "Y", "Z"], "dense": []})
    assert [o["chunk_id"] for o in out] == ["X", "Y", "Z"]


def test_rrf_top_n_va_trung_lap():
    """top_n cắt đúng số lượng; ID lặp trong một nhánh chỉ được tính một lần."""
    out = rrf({"sparse": ["A", "A", "B"], "dense": ["C"]}, top_n=2)
    assert len(out) == 2
    assert out[0]["ranks"]["sparse"] == 1


# ===========================================================================
# 2. Service: các thành phần giả
# ===========================================================================
class FakeSparse:
    def search(self, text, k):
        return [("c1", 9.0), ("c2", 8.0), ("c3", 7.0)][:k]


class FakeDense:
    def search(self, vector, k):
        return [("c3", 0.9), ("c4", 0.8), ("c1", 0.7)][:k]


class FakeReranker:
    """Cho c4 điểm cao nhất, dù c4 chỉ xếp hạng 2 ở nhánh Dense."""
    def score(self, query, passages):
        table = {"T4": 0.95, "T3": 0.6, "T1": 0.5, "T2": 0.1}
        return [table[p.split("\n")[0]] for p in passages]


def fake_fetch(ids):
    return {i: {"chunk_id": i, "title": "T" + i[1:], "text": "text " + i, "url": None} for i in ids}


def make(reranker=FakeReranker()):
    return RetrievalService(FakeSparse(), FakeDense(), reranker, fake_fetch)


def test_hybrid_rerank_doi_thu_tu():
    """Reranker phải đẩy c4 (điểm 0.95) lên đầu, dù RRF xếp c1/c3 cao hơn."""
    res = make().retrieve("q", [0.1] * 1024, 50, 20, 3, mode="hybrid", rerank=True)
    assert [p["chunk_id"] for p in res["passages"]] == ["c4", "c3", "c1"]
    assert res["passages"][0]["rank"] == 1
    assert res["passages"][0]["score"] == pytest.approx(0.95)
    assert {"sparse", "dense", "fusion", "postgres", "rerank"} <= set(res["timings_ms"])


def test_hybrid_khong_rerank_theo_rrf():
    """Không rerank thì thứ tự theo RRF: c1 và c3 có mặt ở cả hai nhánh nên đứng đầu."""
    res = make().retrieve("q", [0.1] * 1024, 50, 20, 2, mode="hybrid", rerank=False)
    assert {p["chunk_id"] for p in res["passages"]} == {"c1", "c3"}
    assert res["passages"][0]["rerank_score"] is None


def test_che_do_sparse_khong_can_vector():
    """mode=sparse: không gửi vector vẫn chạy, và không có kết quả nhánh dense."""
    res = make().retrieve("q", None, 50, 20, 3, mode="sparse", rerank=False, debug=True)
    assert [p["chunk_id"] for p in res["passages"]] == ["c1", "c2", "c3"]
    assert res["debug"]["dense"] == []


@pytest.mark.parametrize("kwargs, msg", [
    (dict(text="q", vector=None, mode="dense"), "query_vector"),
    (dict(text="", vector=[0.1] * 1024, mode="sparse"), "hypothetical_document"),
    (dict(text="q", vector=[0.1] * 1024, mode="abc"), "mode"),
    (dict(text="q", vector=[0.1] * 1024, top_k_rerank=30), "top_k"),
])
def test_bao_loi_dau_vao(kwargs, msg):
    """Đầu vào sai phải báo ValueError có thông báo rõ ràng (server đổi thành HTTP 422)."""
    with pytest.raises(ValueError, match=msg):
        make().retrieve(**kwargs)


def test_khong_co_reranker():
    """Service chạy không kèm reranker mà request vẫn đòi rerank thì phải báo lỗi rõ ràng."""
    with pytest.raises(ValueError, match="reranker"):
        make(reranker=None).retrieve("q", [0.1] * 1024, rerank=True)
