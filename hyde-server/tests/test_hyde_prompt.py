"""
test_hyde_prompt.py — Kiểm tra prompt HyDE và cách làm sạch P_hypo (không cần model).

Chạy (ở thư mục gốc repo): python -m pytest hyde-server/tests -v
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.hyde_prompt import HYDE_INSTRUCTION, build_hyde_prompt, clean_hypothetical  # noqa: E402


def test_build_prompt():
    p = build_hyde_prompt("  How long do these animals live? ")
    assert p == f"Question: How long do these animals live?\n{HYDE_INSTRUCTION}"
    assert "Start by naming the animal" in p


def test_doan_sach_giu_nguyen():
    raw = "The African elephant is the largest land animal. It can live up to 70 years in the wild."
    assert clean_hypothetical(raw) == raw


def test_bo_cau_dao_dau_va_markdown():
    raw = "Sure! Here is a short paragraph:\n\n**African elephant**\n- The African elephant lives 60 to 70 years."
    assert clean_hypothetical(raw) == "African elephant The African elephant lives 60 to 70 years."


def test_bo_cum_nhac_toi_anh_va_viet_hoa_lai():
    raw = "In the image, the zebra is grazing. Zebras live in Africa."
    assert clean_hypothetical(raw) == "The zebra is grazing. Zebras live in Africa."


def test_cat_do_dai_lui_ve_dau_cham():
    raw = "First sentence is here. " * 10 + "Unfinished tail without end"   # 44 từ
    out = clean_hypothetical(raw, max_words=30)          # phải cắt: 44 > 30
    assert out.endswith(".") and len(out.split()) <= 30
    assert out.count(".") == 7                            # 30 từ = 7 câu trọn + 2 từ thừa -> lùi về 7 câu


def test_rong_thi_dung_cau_hoi():
    assert clean_hypothetical("  ", question="How long do they live?") == "How long do they live?"
    assert clean_hypothetical("Sure!", question="Q?") == "Q?"
