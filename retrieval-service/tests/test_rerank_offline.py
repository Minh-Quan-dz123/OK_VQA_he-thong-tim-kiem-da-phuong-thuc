"""
test_rerank_offline.py — Kiểm tra logic rerank offline bằng reranker GIẢ (không cần model).

Chạy (ở thư mục retrieval-service, venv retrieval-service):
    python -m pytest tests/test_rerank_offline.py -v
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.service import passage_text as service_passage_text  # noqa: E402
from tools.rerank_offline import (  # noqa: E402
    compare_runs, done_ids, passage_text, read_jsonl, rerank_file, rerank_row,
)


class FakeReranker:
    """Reranker giả: điểm lấy từ bảng tra theo tiêu đề đoạn, và ghi lại mọi lần gọi."""

    def __init__(self, table):
        self.table, self.calls = table, []

    def score(self, query, passages):
        self.calls.append((query, list(passages)))
        return [self.table[p.split("\n")[0]] for p in passages]


def make_row(qid, titles, query="P_hypo text"):
    """Dòng giống file hybrid: thứ tự RRF = thứ tự titles, rrf_score giảm dần."""
    return {"question_id": qid, "query": query, "passages": [
        {"chunk_id": f"c_{t}", "title": t, "text": f"  text of {t}  ", "rank": i,
         "score": 1 / (60 + i), "rrf_score": 1 / (60 + i)}
        for i, t in enumerate(titles, 1)]}


# ----------------------------------------------------------------------------- passage_text
@pytest.mark.parametrize("row", [
    {"title": "Okapi", "text": " The okapi is a giraffid. "},
    {"title": "  ", "text": "No title here"},
    {"title": None, "text": "Null title"},
    {"text": "Missing title key"},
])
def test_passage_text_matches_service(row):
    """Bản sao phải cho ĐÚNG cùng chuỗi với service.passage_text (lệch là rerank lệch)."""
    assert passage_text(row) == service_passage_text(row)


# ----------------------------------------------------------------------------- rerank_row
def test_rerank_sorts_by_score_and_renumbers():
    row = make_row(1, ["A", "B", "C"])
    out = rerank_row(FakeReranker({"A": 0.1, "B": 0.9, "C": 0.5}), row)
    assert [p["title"] for p in out["passages"]] == ["B", "C", "A"]
    assert [p["rank"] for p in out["passages"]] == [1, 2, 3]
    assert [p["rrf_rank"] for p in out["passages"]] == [2, 3, 1]
    assert all(p["score"] == p["rerank_score"] for p in out["passages"])


def test_tie_broken_by_rrf_score():
    """Bằng điểm rerank thì đoạn có RRF cao hơn đứng trước (giống service.py)."""
    out = rerank_row(FakeReranker({"A": 0.5, "B": 0.5, "C": 0.9}), make_row(1, ["A", "B", "C"]))
    assert [p["title"] for p in out["passages"]] == ["C", "A", "B"]


def test_reranker_receives_query_and_title_newline_text():
    fake = FakeReranker({"A": 0.1})
    rerank_row(fake, make_row(1, ["A"], query="The okapi lives in Congo."))
    query, passages = fake.calls[0]
    assert query == "The okapi lives in Congo."
    assert passages == ["A\ntext of A"]


def test_input_row_not_modified():
    row = make_row(1, ["A", "B"])
    before = json.dumps(row, sort_keys=True)
    rerank_row(FakeReranker({"A": 0.1, "B": 0.9}), row)
    assert json.dumps(row, sort_keys=True) == before


def test_empty_query_rejected():
    with pytest.raises(ValueError):
        rerank_row(FakeReranker({"A": 0.1}), make_row(1, ["A"], query="   "))


# ----------------------------------------------------------------------------- rerank_file
def test_rerank_file_resumes(tmp_path):
    rows = [make_row(1, ["A", "B"]), make_row(2, ["B", "A"])]
    out = tmp_path / "out.jsonl"
    fake = FakeReranker({"A": 0.2, "B": 0.8})
    rerank_file(fake, rows[:1], out)
    assert done_ids(out) == {1}
    result = rerank_file(fake, rows, out)
    assert len(fake.calls) == 2                  # câu 1 không bị chấm lại
    assert [r["question_id"] for r in result] == [1, 2]
    assert len(read_jsonl(out)) == 2


def test_done_ids_skips_broken_last_line(tmp_path):
    p = tmp_path / "x.jsonl"
    p.write_text('{"question_id": 1, "passages": []}\n{"question_id": 2, "pass', encoding="utf-8")
    assert done_ids(p) == {1}


# ----------------------------------------------------------------------------- compare_runs
def test_compare_identical_passes():
    fake = FakeReranker({"A": 0.2, "B": 0.8, "C": 0.5})
    rows = [rerank_row(fake, make_row(i, ["A", "B", "C"])) for i in range(3)]
    res = compare_runs(rows, rows, k=3)
    assert res["verdict"] == "ĐẠT" and res["identical_top3"] == 3


def test_compare_near_tie_swap_passes():
    """Hai đoạn chênh 1e-5 đổi chỗ: lệch số thực GPU/CPU, không phải lỗi."""
    ref = [rerank_row(FakeReranker({"A": 0.50001, "B": 0.5, "C": 0.1}), make_row(1, ["A", "B", "C"]))]
    ours = [rerank_row(FakeReranker({"A": 0.5, "B": 0.50001, "C": 0.1}), make_row(1, ["A", "B", "C"]))]
    res = compare_runs(ours, ref, k=3)
    assert res["verdict"] == "ĐẠT" and len(res["near_tie_swaps"]) == 1


def test_compare_real_mismatch_fails():
    ref = [rerank_row(FakeReranker({"A": 0.9, "B": 0.1}), make_row(1, ["A", "B"]))]
    ours = [rerank_row(FakeReranker({"A": 0.1, "B": 0.9}), make_row(1, ["A", "B"]))]
    res = compare_runs(ours, ref, k=2)
    assert res["verdict"] == "LỖI" and len(res["real_mismatches"]) == 1


def test_compare_missing_question_fails():
    fake = FakeReranker({"A": 0.2})
    ref = [rerank_row(fake, make_row(i, ["A"])) for i in (1, 2)]
    res = compare_runs(ref[:1], ref, k=1)
    assert res["verdict"] == "LỖI" and res["missing"] == [2]
