"""
test_retrieval_metric.py — Kiểm tra Answer-Containment@K và MRR bằng ví dụ TÍNH TAY.

Chạy: python -m pytest evaluation/tests -v
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from retrieval_metric import answer_sets, evaluate_retrieval, first_hit_rank, normalize_text  # noqa: E402


def test_normalize_text():
    assert normalize_text("The African bush-elephant lives 60-70 years.") == "african bush elephant lives 60 70 years"


def test_ranh_gioi_tu():
    """'cat' khớp 'the cat sat' nhưng KHÔNG khớp 'category'."""
    assert first_hit_rank(["a category of things", "the cat sat"], {"cat"}) == 2
    assert first_hit_rank(["a category"], {"cat"}) is None


def test_answer_sets_any_major_va_bo_yes_no():
    rec = {"answers": ["horn"] * 6 + ["antler"] * 2 + ["yes"] * 2,
           "raw_answers": ["horns"] * 6 + ["antler"] * 2 + ["yes"] * 2}
    s = answer_sets(rec)
    assert s["any"] == {"horn", "horns", "antler"}      # "yes" bị bỏ
    assert s["major"] == {"horn", "horns"}              # antler chỉ 2 phiếu


def record(qid, answers, q="How long do elephants live?"):
    return {"question_id": qid, "question": q, "answers": answers, "raw_answers": answers}


def test_containment_va_mrr_tinh_tay():
    """3 câu: câu 1 trúng ở hạng 2, câu 2 trúng ở hạng 1, câu 3 không trúng.

        Containment@1 = 1/3 = 33,33%     (chỉ câu 2)
        Containment@3 = 2/3 = 66,67%     (câu 1, câu 2)
        MRR@20 = (1/2 + 1/1 + 0) / 3 = 50%
    """
    records = [record(1, ["70 years"] * 10), record(2, ["zebra"] * 10), record(3, ["okapi"] * 10)]
    runs = {
        1: [{"title": "Elephant", "text": "a calf can groom"}, {"title": "Elephant", "text": "can live up to 70 years in the wild"}],
        2: [{"title": "Zebra", "text": "African equines"}],            # trúng nhờ TIÊU ĐỀ
        3: [{"title": "Giraffe", "text": "tall mammal"}],
    }
    s = evaluate_retrieval(records, runs, ks=(1, 3, 20))["summary"]["major"]
    assert s["containment@1"] == pytest.approx(33.33)
    assert s["containment@3"] == pytest.approx(66.67)
    assert s["mrr@20"] == pytest.approx(50.0)


def test_cau_chi_co_yes_no_bi_loai_va_cau_thieu_ket_qua():
    records = [record(1, ["yes"] * 10, q="Is it a mammal?"), record(2, ["zebra"] * 10)]
    s = evaluate_retrieval(records, {})["summary"]
    assert s["n_skipped_yes_no_only"] == 1
    assert s["n_missing_runs"] == 1
    assert s["major"]["containment@5"] == 0