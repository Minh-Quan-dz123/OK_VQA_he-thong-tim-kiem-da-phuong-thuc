"""
test_prompts.py — Kiểm tra build_prompt và extract_answer (không cần model, chạy tức thì).

Chạy (ở thư mục gốc repo):
    python -m pytest vqa-server/tests -v
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.prompts import INSTRUCTION_NO_CONTEXT, INSTRUCTION_WITH_CONTEXT, build_prompt, extract_answer  # noqa: E402


def test_prompt_base1_khong_context():
    p = build_prompt("  What is this animal? ")
    assert p == f"Question: What is this animal?\n{INSTRUCTION_NO_CONTEXT}"


def test_prompt_co_context_dung_ke_hoach():
    ctx = [{"title": "Okapi", "text": "The okapi is\n the only   relative."},
           {"title": "Giraffe", "text": "Giraffes are tall."}]
    lines = build_prompt("Closest relative?", ctx).split("\n")
    assert lines == [
        "Question: Closest relative?",
        "Context:",
        "[1] Okapi: The okapi is the only relative.",     # khoảng trắng thừa đã được gộp
        "[2] Giraffe: Giraffes are tall.",
        INSTRUCTION_WITH_CONTEXT,
    ]


def test_kieu_qwen():
    assert build_prompt("Q?", style="qwen").endswith("Answer the question using a single word or phrase.")
    assert build_prompt("Q?", [{"title": "T", "text": "x"}], style="qwen").endswith(
        "answer the question using a single word or phrase.")
    with pytest.raises(ValueError):
        build_prompt("Q?", style="abc")


def test_cat_ngan_context():
    p = build_prompt("Q?", [{"title": "T", "text": "a b c d e f"}], max_words_per_context=3)
    assert "[1] T: a b c\n" in p


@pytest.mark.parametrize("raw, expected", [
    ("Okapi", "Okapi"),
    ("Answer: Okapi.", "Okapi"),
    ("The answer is okapi", "okapi"),
    ("Okapi\nThe okapi is related to giraffes.", "Okapi"),
    ("**Okapi**", "Okapi"),
    ('"okapi"', "okapi"),
    ("  ", ""),
    ("one two three four five six seven", "one two three four five"),   # cắt còn 5 từ
])
def test_extract_answer(raw, expected):
    assert extract_answer(raw) == expected
