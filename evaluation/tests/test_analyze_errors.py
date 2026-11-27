"""
test_analyze_errors.py — Kiểm tra quy tắc phân loại lỗi bằng đúng các ví dụ đã gặp ở buổi 5–6.

Chạy: python -m pytest evaluation/tests -v
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from analyze_errors import error_kind, question_type  # noqa: E402


@pytest.mark.parametrize("pred, gts, kind", [
    ("time and love", {"love", "trust"}, "dai_hon"),                     # buổi 5, câu 8825
    # Câu 53555 thật: đáp án có cả "sheepdog" (2 người) -> câu trả lời CHỨA "sheepdog", thêm từ
    ("old english sheepdog", {"sheep dog", "sheepdog", "shaggy dog", "furry"}, "dai_hon"),
    # Giới hạn của so khớp chữ: không có "sheepdog" thì không thấy chữ chung nào
    # ("sheepdog" ≠ "sheep" + "dog"), nên rơi vào sai_han dù rất gần nghĩa
    ("old english sheepdog", {"sheep dog", "shaggy dog", "furry"}, "sai_han"),
    ("sheepdog", {"sheep dog", "furry"}, "khac_khoang_trang"),          # buổi 5, câu 53555
    ("dog", {"sheep dog"}, "ngan_hon"),
    ("brown bear", {"black bear"}, "chung_tu"),
    ("horse", {"zebra"}, "sai_han"),
    ("", {"zebra"}, "rong"),
])
def test_error_kind(pred, gts, kind):
    assert error_kind(pred, gts) == kind


@pytest.mark.parametrize("q, t", [
    ("What type of dog is this?", "what type/kind/breed"),
    ("How many legs does it have?", "how many / how much"),
    ("How long do elephants live?", "how long / how old / how fast..."),
    ("Where do these animals live?", "where"),
    ("Is this animal a mammal?", "có/không (is, are, does, can...)"),
    ("What does it take to bond with a dog?", "what / which (khác)"),
])
def test_question_type(q, t):
    assert question_type(q) == t