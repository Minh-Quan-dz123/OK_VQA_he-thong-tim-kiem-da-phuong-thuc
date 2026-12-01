"""
test_gating.py — Kiểm tra gating.py (chặng 8) bằng dữ liệu tự tạo, không cần model.

Chạy (ở thư mục gốc repo): python -m pytest evaluation/tests -v
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import gating  # noqa: E402


def rec(qid, answer):
    """Một câu hỏi giả: 10 người cùng trả lời `answer`."""
    return {"question_id": qid, "question": "q?", "answers": [answer] * 10, "raw_answers": [answer] * 10}


# 4 câu. Base 1 đúng câu 1, 2 (tự tin cao) và sai câu 3, 4 (tự tin thấp).
# Context: sai câu 1 (bị lừa), đúng câu 3, 4; câu 2 model "viết văn".
RECORDS = [rec(1, "collie"), rec(2, "horn"), rec(3, "okapi"), rec(4, "7")]
BASE = {1: {"prediction": "collie", "answer_prob_first": 0.95, "answer_logprob_mean": -0.05},
        2: {"prediction": "horn", "answer_prob_first": 0.90, "answer_logprob_mean": -0.10},
        3: {"prediction": "giraffe", "answer_prob_first": 0.30, "answer_logprob_mean": -1.20},
        4: {"prediction": "5", "answer_prob_first": 0.40, "answer_logprob_mean": -0.90}}
RAG = {1: {"prediction": "Border Collie"}, 2: {"prediction": "the animal has two ossicones on"},
       3: {"prediction": "okapi"}, 4: {"prediction": "7"}}


def test_hai_dau_mut_cua_nguong():
    """tau = -inf luôn giữ Base 1; tau = +inf luôn dùng context."""
    assert all(c["used"] == "base1" for c in gating.apply_policy(BASE, RAG, "answer_prob_first", -math.inf, False).values())
    assert all(c["used"] == "rag" for c in gating.apply_policy(BASE, RAG, "answer_prob_first", math.inf, False).values())


def test_fallback_cau_dai():
    """Bật fallback_long: câu 2 (context trả lời bằng câu văn 6 từ) phải quay về Base 1."""
    choice = gating.apply_policy(BASE, RAG, "answer_prob_first", math.inf, True)
    assert choice[2] == {"prediction": "horn", "used": "base1"}
    assert choice[3]["used"] == "rag"


def test_tune_tim_duoc_nguong_hoan_hao():
    """Ngưỡng nằm giữa 0,40 và 0,90 tách đúng: giữ Base 1 câu 1-2, dùng context câu 3-4 -> 100 điểm."""
    policy = gating.tune(RECORDS, BASE, RAG)
    assert policy["dev_acc"] == 100.0
    assert policy["dev_base1_acc"] == 50.0 and policy["dev_rag_acc"] == 50.0
    assert policy["dev_rag_share"] == 50.0


def test_evaluate_policy_va_oracle():
    policy = {"key": "answer_prob_first", "tau": 0.9, "fallback_long": False}
    res = gating.evaluate_policy(RECORDS, BASE, RAG, policy)
    assert res["acc"] == 100.0 and res["oracle_acc"] == 100.0 and res["rag_share"] == 50.0
    assert {x["question_id"]: x["used"] for x in res["evaluation"]["per_question"]} == \
        {1: "base1", 2: "base1", 3: "rag", 4: "rag"}


def test_thieu_do_tu_tin_thi_dung_context():
    base = {1: {"prediction": "", "answer_prob_first": None}}
    choice = gating.apply_policy(base, {1: {"prediction": "collie"}}, "answer_prob_first", 0.5, False)
    assert choice[1] == {"prediction": "collie", "used": "rag"}


def test_fallback_cac_luat():
    assert gating.fallback_reason("cat", "") == "empty"
    assert gating.fallback_reason("horse", "The image does not provide", "The image does not provide enough") == "refusal"
    assert gating.fallback_reason("dog", "The dog appears to", "The dog appears to be herding") == "sentence"
    assert gating.fallback_reason("leaves", "twigs leaves bark and fruit") == "long"
    assert gating.fallback_reason("collie", "Border Collie") == "contains"
    assert gating.fallback_reason("collie", "Collie") is None            # giống nhau sau chuẩn hóa: giữ
    assert gating.fallback_reason("elephant trainer", "mahout") is None  # kiến thức mới: giữ context


def test_evaluate_fallback():
    res = gating.evaluate_fallback(RECORDS, BASE, RAG)
    # câu 1 "Border Collie" -> contains -> collie (đúng); câu 2 là câu văn -> horn (đúng); câu 3, 4 giữ context (đúng)
    assert res["acc"] == 100.0 and res["rag_share"] == 50.0
    assert res["reasons"] == {"contains": 1, "sentence": 1}   # câu 2 mở đầu "the animal has..."
