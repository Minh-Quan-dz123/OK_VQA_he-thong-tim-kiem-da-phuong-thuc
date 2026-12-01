"""
test_verify_select.py — Kiểm tra cách chọn ứng viên của chặng 12 bằng dữ liệu tự tạo.
Chạy: python -m pytest evaluation/tests -v
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import verify_select as vs  # noqa: E402


def lp(s, n=2):
    """Log-xác-suất giả: tổng s trên n token."""
    return {"logprob_sum": s, "logprob_mean": s / n}


def rec(qid, answer):
    return {"question_id": qid, "question": "q?", "answers": [answer] * 10, "raw_answers": [answer] * 10}


# Câu 1: cần kiến thức, đoạn văn làm "mahout" tăng mạnh. Câu 2: đoạn văn quá chi tiết ("Border Collie").
ROWS = [
    {"question_id": 1, "base1": "elephant trainer", "candidates": [
        {"answer": "elephant trainer", "noctx": lp(-0.9), "ctx_adv1": lp(-1.4)},
        {"answer": "mahout", "noctx": lp(-3.0), "ctx_adv1": lp(-0.3)}]},
    {"question_id": 2, "base1": "collie", "candidates": [
        {"answer": "collie", "noctx": lp(-0.5), "ctx_adv1": lp(-0.8)},
        {"answer": "border collie", "noctx": lp(-2.5), "ctx_adv1": lp(-1.5, 3)}]},
]
RECORDS = [rec(1, "mahout"), rec(2, "collie")]


def test_lambda_0_giu_base1_lambda_1_tin_doan_van():
    assert vs.select(ROWS[0], "adv1", 0.0, "sum") == "elephant trainer"
    assert vs.select(ROWS[0], "adv1", 0.5, "sum") == "elephant trainer"   # -1.15 vs -1.65
    assert vs.select(ROWS[0], "adv1", 1.0, "sum") == "mahout"             # -1.40 vs -0.30
    assert vs.select(ROWS[1], "adv1", 1.0, "sum") == "collie"             # đoạn văn không đủ kéo


def test_tune_chon_lambda_nho_nhat_dat_diem_cao_nhat():
    best = vs.tune(RECORDS, ROWS, "adv1")
    assert best["dev_acc"] == 100.0
    # mahout thắng khi -0.9 + λ(-0.5) < -3.0 + λ(2.7), tức λ > 0.65625 -> λ nhỏ nhất trên lưới là 0.7
    assert best["lam"] == 0.7 and best["agg"] == "sum"


def test_evaluate_choice_va_tran_ung_vien():
    res = vs.evaluate_choice(RECORDS, ROWS, "adv1", 1.0, "sum")
    assert res["acc"] == 100.0 and res["base1_acc"] == 50.0 and res["candidate_oracle"] == 100.0
    assert res["changed"] == {"n": 1, "better": 1, "worse": 0}


def test_khong_co_ung_vien_thi_lay_base1():
    assert vs.select({"question_id": 3, "base1": "cat", "candidates": []}, "adv1", 1.0, "sum") == "cat"


def test_build_candidates_gop_bo_trung_loai_sai_dinh_dang():
    c = vs.build_candidates("elephant trainer",
                            ["Elephant trainer", "trainer", "The man is riding an elephant", "mahout"],
                            {"adv1": "mahout", "adv2": "The image does not provide"})
    assert [x["answer"] for x in c] == ["elephant trainer", "trainer", "mahout"]
    assert c[0]["sources"] == ["base1", "beam1"] and c[2]["sources"] == ["beam4", "anchor_adv1"]
    assert vs.build_candidates("", [], {})[0]["answer"] == "none"
    assert [x["answer"] for x in vs.build_candidates("collie", ["border collie"], {})] == ["collie", "border collie"]


def test_cross_validate_va_bootstrap():
    rows = ROWS * 3
    recs = RECORDS * 3
    rows = [{**r, "question_id": r["question_id"] + 10 * i} for i in range(3) for r in ROWS]
    recs = [{**x, "question_id": x["question_id"] + 10 * i} for i in range(3) for x in RECORDS]
    cv = vs.cross_validate(recs, rows, "adv1", k=3)
    assert cv["acc"] == 100.0 and len(cv["params"]) == 3
    ci = vs.bootstrap_diff(recs, cv["preds"], {r["question_id"]: r["base1"] for r in rows}, n=200)
    assert ci["diff"] == 50.0 and ci["ci95"][0] <= 50.0 <= ci["ci95"][1]
