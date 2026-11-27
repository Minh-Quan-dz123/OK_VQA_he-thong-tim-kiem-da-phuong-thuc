"""
test_compare_vqa.py — Kiểm tra các phép đo chẩn đoán của compare_vqa.py bằng dữ liệu tự tạo.

Chạy (ở thư mục gốc repo):
    python -m pytest evaluation/tests/test_compare_vqa.py -v
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from compare_vqa import analyze, in_context, is_correct, is_long  # noqa: E402


def norm(s):
    """Chuẩn hóa đơn giản cho test: chữ thường, bỏ dấu câu cơ bản."""
    return " ".join(s.lower().replace(".", " ").replace(",", " ").replace(":", " ").split())


def score(acc, pred):
    return {"acc_official": acc, "prediction": pred, "pred_norm": norm(pred), "top_answers": ["x"]}


def test_is_correct_threshold():
    assert is_correct({"acc_official": 0.5}) and not is_correct({"acc_official": 0.3})


def test_is_long():
    assert is_long("The animal known for being") and not is_long("polar bear")


def test_in_context_word_boundary():
    ctx = [{"title": "Cat", "text": "The category of felines."}]
    assert in_context("cat", ctx, norm)             # khớp tiêu đề
    assert not in_context("cate", ctx, norm)        # không khớp nửa từ
    assert in_context("felines", ctx, norm)
    assert not in_context("", ctx, norm)


def make_case():
    """3 câu: (1) bị context lừa, (2) sai -> đúng, (3) trả lời dài."""
    records = {1: {"question": "q1"}, 2: {"question": "q2"}, 3: {"question": "q3"}}
    base = {1: score(1.0, "merino"), 2: score(0.0, "pond"), 3: score(1.0, "run away")}
    exp = {1: score(0.0, "Cotswold sheep"), 2: score(1.0, "puddle"), 3: score(0.0, "Stay calm and slowly")}
    raw = {1: "Cotswold sheep", 2: "puddle", 3: "Stay calm and slowly back"}
    ctx = {1: [{"title": "Cotswold sheep", "text": "A breed from England."}],
           2: [{"title": "Giraffe", "text": "Drinks from a puddle."}],
           3: [{"title": "Bear", "text": "Stay calm and slowly back away."}]}
    hits = {1: False, 2: True, 3: None}
    return exp, base, raw, ctx, records, (lambda rec, c: hits[[k for k, v in records.items() if v is rec][0]])


def test_analyze_counts():
    exp, base, raw, ctx, records, hit_fn = make_case()
    stats, fooled = analyze(exp, base, raw, ctx, records, hit_fn, norm)
    assert stats["n"] == 3
    assert stats["transitions"] == {"dung_dung": 0, "dung_sai": 2, "sai_dung": 1, "sai_sai": 0}
    assert stats["long_answers"]["n"] == 1 and stats["long_answers"]["acc_long"] == 0.0
    # Câu 3 trả lời dài nên KHÔNG tính là "bị lừa", dù cụm từ có trong context
    assert [f["question_id"] for f in fooled] == [1]
    assert stats["fooled_by_context"]["rate_of_base1_correct"] == 50.0


def test_analyze_retrieval_split():
    exp, base, raw, ctx, records, hit_fn = make_case()
    stats, _ = analyze(exp, base, raw, ctx, records, hit_fn, norm)
    co, khong = stats["by_retrieval"]["co_dap_an"], stats["by_retrieval"]["khong_dap_an"]
    assert (co["n"], co["acc_exp"], co["acc_base1"], co["delta"]) == (1, 100.0, 0.0, 100.0)
    assert (khong["n"], khong["acc_exp"], khong["acc_base1"], khong["delta"]) == (1, 0.0, 100.0, -100.0)
