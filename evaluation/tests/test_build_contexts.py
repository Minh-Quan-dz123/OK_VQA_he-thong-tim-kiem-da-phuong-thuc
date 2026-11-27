"""
test_build_contexts.py — Kiểm tra cầu nối retrieval -> context cho VQA.

Chạy (ở thư mục gốc repo):
    python -m pytest evaluation/tests/test_build_contexts.py -v
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from build_contexts import EXPERIMENTS, build_experiment, source_name, top_contexts  # noqa: E402


def make_row(qid, n=20, shuffle=False):
    passages = [{"chunk_id": f"c{qid}_{i}", "title": f"T{i}", "text": f"word " * (10 + i),
                 "url": "u", "rank": i, "score": 1 / (60 + i), "rrf_score": 1 / (60 + i)}
                for i in range(1, n + 1)]
    if shuffle:
        passages = passages[::-1]
    return {"question_id": qid, "query": "q", "passages": passages}


def write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_source_names():
    assert source_name("base2", "val") == "question_bm25_val.jsonl"
    assert source_name("adv1", "val") == "hyde_hybrid_val.jsonl"
    assert source_name("adv2", "dev100") == "hyde_hybrid_rerank_dev100.jsonl"
    assert set(EXPERIMENTS) == {"base2", "base3", "base4", "adv1", "adv2"}


def test_top_contexts_takes_first_k_by_rank_even_if_shuffled():
    ctx = top_contexts(make_row(1, shuffle=True), k=5)
    assert [c["rank"] for c in ctx] == [1, 2, 3, 4, 5]
    assert set(ctx[0]) == {"chunk_id", "title", "text", "rank", "score"}


def test_top_contexts_keeps_full_text():
    """Không cắt bớt từ: VLM phải thấy đúng đoạn mà retrieval đã chấm."""
    row = make_row(1)
    assert top_contexts(row, k=1)[0]["text"] == row["passages"][0]["text"]


def test_top_contexts_rejects_empty_text():
    row = make_row(1)
    row["passages"][0]["text"] = "  "
    with pytest.raises(ValueError):
        top_contexts(row)


def test_build_experiment_orders_by_eval_and_counts_short(tmp_path):
    write(tmp_path / "hyde_hybrid_val.jsonl", [make_row(2), make_row(1, n=3)])
    rows, stats = build_experiment("adv1", "val", [1, 2], k=5, retrieval_dir=tmp_path)
    assert [r["question_id"] for r in rows] == [1, 2]
    assert len(rows[0]["contexts"]) == 3 and len(rows[1]["contexts"]) == 5
    assert stats["questions_with_fewer_than_k"] == 1
    assert rows[0]["experiment"] == "adv1" and rows[0]["source"] == "hyde_hybrid_val.jsonl"


def test_build_experiment_rejects_missing_question(tmp_path):
    write(tmp_path / "question_bm25_val.jsonl", [make_row(1)])
    with pytest.raises(ValueError, match="thiếu 1"):
        build_experiment("base2", "val", [1, 2], retrieval_dir=tmp_path)


def test_build_experiment_rejects_duplicates(tmp_path):
    write(tmp_path / "question_dense_val.jsonl", [make_row(1), make_row(1)])
    with pytest.raises(ValueError, match="trùng"):
        build_experiment("base3", "val", [1], retrieval_dir=tmp_path)


def test_contexts_work_with_build_prompt_format():
    """Mỗi context có title và text: đúng thứ build_prompt() của vqa-server đọc."""
    for c in top_contexts(make_row(1)):
        assert isinstance(c["title"], str) and isinstance(c["text"], str)
