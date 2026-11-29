"""
test_lora.py — Kiểm tra phần dữ liệu của lora.py (chặng 10): chọn đáp án đích, tạo ví dụ, lịch lr.
Không cần torch/peft. Chạy: python -m pytest vqa-server/tests -v
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.lora import build_examples, choose_target, lr_at  # noqa: E402
from app.prompts import build_prompt  # noqa: E402


def rec(qid, answers, question="What is this?"):
    return {"question_id": qid, "question": question, "image_file": f"{qid}.jpg", "answers": answers}


def test_choose_target_da_so():
    assert choose_target(rec(1, ["robin"] * 4 + ["cardinal"] * 2 + ["sparrow"] * 4)) == "robin"
    assert choose_target(rec(2, ["cat"] * 6 + ["house cat"] * 4)) == "cat"


def test_choose_target_bang_so_lan_thi_uu_tien_ngan_roi_chu_cai():
    assert choose_target(rec(3, ["house cat"] * 5 + ["cat"] * 5)) == "cat"
    assert choose_target(rec(4, ["zebra"] * 5 + ["horse"] * 5)) == "horse"


def test_choose_target_khong_co_dap_an():
    with pytest.raises(ValueError):
        choose_target(rec(5, ["", " "]))


def test_build_examples_co_va_khong_context():
    cfg = {"layout": "context_first", "guard": False, "max_contexts": 1}
    ctx = {1: [{"title": "Okapi", "text": "The okapi is related to the giraffe."},
               {"title": "Zebra", "text": "Stripes."}]}
    ex = build_examples([rec(1, ["giraffe"] * 10), rec(2, ["cat"] * 10), rec(3, ["dog"] * 10)],
                        ctx, cfg, exclude_ids={3})
    assert [(e["question_id"], e["has_context"]) for e in ex] == [(1, True), (1, False), (2, False)]
    assert all(e["target"] in ("giraffe", "cat") for e in ex)
    assert "Okapi" in ex[0]["prompt"] and "Zebra" not in ex[0]["prompt"]      # chỉ giữ top-1
    assert ex[1]["prompt"] == build_prompt("What is this?", None, style="qwen")  # đúng prompt Base 1


def test_lr_at_warmup_roi_giam():
    vals = [lr_at(s, 10, 2) for s in range(10)]
    assert vals[0] == 0.5 and vals[1] == 1.0
    assert vals[2] > vals[5] > vals[9] > 0
