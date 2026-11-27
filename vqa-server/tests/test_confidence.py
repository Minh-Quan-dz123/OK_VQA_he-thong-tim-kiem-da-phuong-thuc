"""
test_confidence.py — Kiểm tra answer_confidence (chặng 8) bằng logits tự tạo, không cần model.

Cần torch; máy chưa cài torch thì test được BỎ QUA (không báo lỗi).
Chạy: python -m pytest vqa-server/tests -v
"""
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch = pytest.importorskip("torch")

from app.vlm import answer_confidence  # noqa: E402

EOS = 9


def logits_for(probs: list[float]):
    """Tạo tensor [1, vocab] mà sau softmax ra đúng phân phối probs (dùng log làm logits)."""
    return torch.tensor([[math.log(p) if p > 0 else -1e9 for p in probs]])


def test_tu_tin_va_dung_o_token_ket_thuc():
    vocab = 10
    step1 = [0.0] * vocab; step1[3] = 0.8; step1[4] = 0.2     # token 3 với xác suất 0,8
    step2 = [0.0] * vocab; step2[5] = 0.5; step2[6] = 0.5     # token 5 với xác suất 0,5
    step3 = [0.0] * vocab; step3[EOS] = 1.0                   # token kết thúc: không tính
    out = answer_confidence([logits_for(step1), logits_for(step2), logits_for(step3)],
                            torch.tensor([3, 5, EOS]), {EOS})
    assert out["n_answer_tokens"] == 2
    assert out["answer_prob_first"] == pytest.approx(0.8, abs=1e-4)
    assert out["answer_logprob_mean"] == pytest.approx((math.log(0.8) + math.log(0.5)) / 2, abs=1e-4)


def test_cau_tra_loi_rong():
    step = [0.0] * 10; step[EOS] = 1.0
    out = answer_confidence([logits_for(step)], torch.tensor([EOS]), {EOS})
    assert out == {"answer_logprob_mean": None, "answer_prob_first": None, "n_answer_tokens": 0}
