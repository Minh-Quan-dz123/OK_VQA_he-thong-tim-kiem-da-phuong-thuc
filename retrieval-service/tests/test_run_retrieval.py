"""
test_run_retrieval.py — Kiểm tra chạy hàng loạt + CHẠY TIẾP với service giả (không cần Docker/model).

Chạy: python -m pytest retrieval-service/tests -v
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from test_fusion_service import FakeDense, FakeReranker, FakeSparse, fake_fetch  # noqa: E402
from app.service import RetrievalService  # noqa: E402
from tools.run_retrieval import run_config  # noqa: E402


class CountingService(RetrievalService):
    """Service giả có đếm số lần gọi retrieve, để kiểm tra chạy tiếp không chạy lại câu cũ."""
    calls = 0

    def retrieve(self, *a, **kw):
        CountingService.calls += 1
        return super().retrieve(*a, **kw)


def test_run_config_va_chay_tiep(tmp_path):
    svc = CountingService(FakeSparse(), FakeDense(), FakeReranker(), fake_fetch)
    records = [{"question_id": i, "question": f"q{i}"} for i in range(3)]
    queries = {i: {"text": f"q{i}", "vector": [0.1] * 1024} for i in range(3)}
    out = tmp_path / "x.jsonl"

    run_config(svc, records[:2], queries, "hybrid_rerank", out)
    assert run_config(svc, records, queries, "hybrid_rerank", out) == 1   # chỉ chạy thêm câu thứ 3
    assert CountingService.calls == 3

    rows = [json.loads(line) for line in out.open(encoding="utf-8")]
    assert [r["question_id"] for r in rows] == [0, 1, 2]
    p = rows[0]["passages"]
    assert [x["chunk_id"] for x in p] == ["c4", "c3", "c1", "c2"]          # reranker giả xếp lại, giữ hết ứng viên
    assert p[0]["rerank_score"] == 0.95


def test_bm25_khong_can_vector(tmp_path):
    svc = RetrievalService(FakeSparse(), FakeDense(), None, fake_fetch)
    records = [{"question_id": 1, "question": "q"}]
    run_config(svc, records, {1: {"text": "q", "vector": None}}, "bm25", tmp_path / "b.jsonl")
    row = json.loads((tmp_path / "b.jsonl").read_text(encoding="utf-8"))
    assert [x["chunk_id"] for x in row["passages"]] == ["c1", "c2", "c3"]