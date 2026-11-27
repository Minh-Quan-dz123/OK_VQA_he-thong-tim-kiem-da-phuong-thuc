"""
test_hyde_batch.py — Kiểm tra chạy HyDE hàng loạt + chạy tiếp, bằng VLM và encoder GIẢ.

Chạy: python -m pytest hyde-server/tests -v
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.hyde_batch import hyde_stats, read_jsonl, run_hyde  # noqa: E402


class FakeVLM:
    """Trả về đoạn văn có câu dạo đầu (để kiểm tra bước làm sạch); câu hỏi chứa 'empty' thì trả về rỗng."""
    def __init__(self):
        self.calls = 0

    def generate(self, image, prompt):
        self.calls += 1
        text = "" if "empty" in prompt else "Sure! Here is a paragraph:\nThe zebra lives in Africa."
        return {"raw_output": text, "n_input_tokens": 300, "n_image_tokens": 247, "seconds": 1.0}


class FakeEncoder:
    def encode_one(self, text):
        return [1.0] + [0.0] * 1023


def records(questions):
    return [{"question_id": i, "question": q, "image_file": f"{i}.jpg"} for i, q in enumerate(questions)]


def test_chay_lam_sach_va_chay_tiep(tmp_path):
    vlm, out = FakeVLM(), tmp_path / "hyde.jsonl"
    run_hyde(vlm, FakeEncoder(), records(["Where do they live?"]), tmp_path, out)
    rows = run_hyde(vlm, FakeEncoder(), records(["Where do they live?", "empty one?"]), tmp_path, out)
    assert vlm.calls == 2                                     # câu đầu không bị chạy lại
    assert rows[0]["hypothetical_document"] == "The zebra lives in Africa."
    assert rows[0]["used_fallback"] is False and len(rows[0]["query_vector"]) == 1024
    assert rows[1]["hypothetical_document"] == "empty one?"   # rỗng thì dùng câu hỏi gốc
    assert rows[1]["used_fallback"] is True
    assert len(read_jsonl(out)) == 2


def test_hyde_stats():
    rows = [{"n_words": 60, "used_fallback": False, "hypothetical_document": "Zebras live in Africa.", "gen_seconds": 4},
            {"n_words": 80, "used_fallback": True, "hypothetical_document": "The image shows a cat.", "gen_seconds": 2}]
    s = hyde_stats(rows)
    assert (s["avg_words"], s["fallback_rate"], s["mentions_image_rate"]) == (70.0, 50.0, 50.0)
