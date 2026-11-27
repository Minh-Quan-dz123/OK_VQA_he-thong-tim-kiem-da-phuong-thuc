"""
test_vqa_metric.py — Kiểm tra cách chấm bằng các ví dụ TÍNH TAY.
================================================================

Chạy (ở thư mục gốc repo):
    python -m pytest evaluation/tests -v

Mỗi test là một dòng trong bảng ở đầu vqa_metric.py, viết thành code. Nếu sau này
ai sửa cách chuẩn hóa hay công thức, test sẽ báo ngay chỗ nào lệch.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vqa_metric import evaluate, normalize_answer, score_question  # noqa: E402


# ===========================================================================
# 1. Chuẩn hóa
# ===========================================================================
@pytest.mark.parametrize("raw, expected", [
    ("The Horns.", "horns"),          # mạo từ + chữ hoa + dấu chấm cuối
    ("  mouth \n", "mouth"),          # khoảng trắng, xuống dòng
    ("Two", "2"),                     # số viết bằng chữ
    ("an elephant", "elephant"),      # mạo từ "an"
    ("toys-r-us", "toys r us"),       # gạch nối giữa chữ -> khoảng trắng
    ("1,000", "1000"),                # dấu phẩy hàng nghìn
    ("2.5", "2.5"),                   # dấu chấm thập phân được giữ
    ("dont know", "don't know"),      # viết tắt thiếu dấu nháy
    ("seventy", "seventy"),           # chỉ đổi zero → ten, KHÔNG đổi "seventy"
])
def test_normalize(raw, expected):
    assert normalize_answer(raw) == expected


# ===========================================================================
# 2. Chấm một câu: đúng bảng tính tay
# ===========================================================================
def gt(n_match: int, total: int = 10, word: str = "okapi"):
    """Tạo danh sách đáp án có đúng n_match lần 'word', phần còn lại là 'deer'."""
    return [word] * n_match + ["deer"] * (total - n_match)


@pytest.mark.parametrize("n, simple, official", [
    (0, 0.0, 0.0),
    (1, 1 / 3, 0.3),
    (2, 2 / 3, 0.6),
    (3, 1.0, 0.9),     # 3 người trùng: simple đủ điểm, official chỉ 0,9
    (4, 1.0, 1.0),
    (10, 1.0, 1.0),
])
def test_bang_tinh_tay(n, simple, official):
    s = score_question("okapi", gt(n))
    assert s["n_match"] == n
    assert s["acc_simple"] == pytest.approx(simple)
    assert s["acc_official"] == pytest.approx(official)


def test_khop_raw_answer_khong_bi_oan():
    """Quyết định 1: "horns" khớp raw_answer "horns" dù answer là "horn"."""
    answers = ["horn"] * 6 + ["antler"] * 2
    raw = ["horns"] * 6 + ["antler"] * 2
    assert score_question("Horns.", answers)["acc_official"] == 0          # chỉ so với answer: bị oan
    assert score_question("Horns.", answers, raw)["acc_official"] == 1.0   # so cả hai dạng: đúng


def test_it_hon_10_dap_an():
    """Câu 1642875 sau khi bỏ 2 ô rỗng còn 8 đáp án: 6 native, 2 unable to tell."""
    answers = ["native"] * 6 + ["unable to tell"] * 2
    assert score_question("native", answers)["acc_official"] == 1.0
    # 2/8 người trùng: (2×1/3 + 6×2/3) / 8 = 0,5833
    assert score_question("unable to tell", answers)["acc_official"] == pytest.approx((2 / 3 + 4) / 8)


def test_tra_loi_rong_luon_0_diem():
    assert score_question("", ["mouth"] * 10)["acc_official"] == 0
    assert score_question("the", ["mouth"] * 10)["acc_official"] == 0   # "the" chuẩn hóa xong thành rỗng


# ===========================================================================
# 3. Chấm cả bộ
# ===========================================================================
def test_hoa_phieu_dap_an_pho_bien_nhat():
    """lion 4 phiếu, tiger 4 phiếu: trả lời con nào cũng tính là đúng đáp án phổ biến nhất."""
    records = [{"question_id": 1, "question": "q", "answers": ["lion"] * 4 + ["tiger"] * 4 + ["cat"] * 2}]
    for pred in ("lion", "Tiger"):
        s = evaluate(records, {1: pred})["summary"]
        assert s["exact_top_answer_rate"] == 100.0
        assert s["questions_with_tied_top_answers"] == 1


def test_evaluate_va_cau_bi_thieu():
    records = [
        {"question_id": 1, "question": "q1", "answers": ["cat"] * 10, "raw_answers": ["cats"] * 10},
        {"question_id": 2, "question": "q2", "answers": ["dog"] * 10, "plant_like": True},
    ]
    res = evaluate(records, {1: "Cats"})          # câu 2 không có dự đoán
    s = res["summary"]
    assert s["n_missing_predictions"] == 1
    assert s["vqa_accuracy_official"] == 50.0      # (1 + 0) / 2
    assert s["plant_like"] == {"n": 1, "vqa_accuracy_official": 0.0}