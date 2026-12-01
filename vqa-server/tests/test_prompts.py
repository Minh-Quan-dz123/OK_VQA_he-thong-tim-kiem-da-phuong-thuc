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


# -----------------------------------------------------------------------------
# Chặng 8: bố cục context_first, câu dặn chống nhiễu, giới hạn K đoạn
# -----------------------------------------------------------------------------
from app.prompts import CONTEXT_HEADER, FINAL_INSTRUCTION, GUARD_INSTRUCTION  # noqa: E402

CTX3 = [{"title": "Okapi", "text": "The okapi is a relative."},
        {"title": "Giraffe", "text": "Giraffes are tall."},
        {"title": "Zebra", "text": "Zebras have stripes."}]


def test_mac_dinh_van_giu_prompt_chang_7():
    """Tham số mới để mặc định thì prompt phải Y HỆT chặng 7 (tái lập kết quả cũ)."""
    old = build_prompt("Q?", CTX3, style="qwen")
    assert old == build_prompt("Q?", CTX3, style="qwen", layout="question_first", guard=False, show_titles=True)
    assert old.startswith("Question: Q?\nContext:\n[1] Okapi:")


def test_context_first_khong_context_bang_base1_qwen():
    """Không có context thì bố cục mới phải trùng prompt Base 1 kiểu qwen: so sánh công bằng."""
    assert build_prompt("Q?", None, layout="context_first") == build_prompt("Q?", style="qwen")


def test_context_first_co_guard():
    lines = build_prompt("What is this?", CTX3, layout="context_first", guard=True).split("\n")
    assert lines == [
        CONTEXT_HEADER,
        "- Okapi: The okapi is a relative.",
        "- Giraffe: Giraffes are tall.",
        "- Zebra: Zebras have stripes.",
        GUARD_INSTRUCTION,
        "Question: What is this?",
        FINAL_INSTRUCTION,                       # câu lệnh nằm CUỐI, sát chỗ model trả lời
    ]


def test_max_contexts_va_bo_tieu_de():
    p = build_prompt("Q?", CTX3, layout="context_first", max_contexts=2, show_titles=False)
    assert "- The okapi is a relative." in p and "- Giraffes are tall." in p
    assert "Zebra" not in p and "Okapi:" not in p and GUARD_INSTRUCTION not in p


def test_tham_so_sai():
    with pytest.raises(ValueError):
        build_prompt("Q?", CTX3, layout="abc")
    with pytest.raises(ValueError):
        build_prompt("Q?", CTX3, max_contexts=0)


# -----------------------------------------------------------------------------
# Chặng 11: bố cục neo (anchor) + ví dụ mẫu
# -----------------------------------------------------------------------------
from app.prompts import ANCHOR_HEADER, ANCHOR_RULE, FEWSHOT_EXAMPLES  # noqa: E402


def test_anchor_co_dap_an_dau_va_cau_lenh_cuoi():
    lines = build_prompt("What breed?", CTX3, layout="anchor", max_contexts=1, first_answer="collie").split("\n")
    assert lines == [ANCHOR_HEADER, "- Okapi: The okapi is a relative.", "Question: What breed?",
                     "First answer (from the image alone): collie", ANCHOR_RULE, FINAL_INSTRUCTION]


def test_anchor_fewshot_dat_o_dau():
    p = build_prompt("Q?", CTX3, layout="anchor", max_contexts=1, first_answer="cat", fewshot=True)
    assert p.startswith("Examples of how to decide")
    assert p.count("Final answer:") == len(FEWSHOT_EXAMPLES)
    assert p.index("Now the real question:") < p.index(ANCHOR_HEADER)
    assert p.endswith(FINAL_INSTRUCTION)


def test_anchor_khong_context_bang_base1_va_thieu_dap_an_dau_thi_loi():
    assert build_prompt("Q?", None, layout="anchor", first_answer="cat") == build_prompt("Q?", style="qwen")
    with pytest.raises(ValueError):
        build_prompt("Q?", CTX3, layout="anchor", first_answer="  ")
