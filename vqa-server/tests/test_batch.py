"""
test_batch.py — Kiểm tra chạy hàng loạt + CHẠY TIẾP, bằng MockVLM (không cần GPU hay model).

Chạy: python -m pytest vqa-server/tests -v
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.batch import garbage_rate, read_jsonl, run_split  # noqa: E402
from app.mock_vlm import MockVLM  # noqa: E402


class CountingVLM(MockVLM):
    """MockVLM có đếm số lần được gọi, để kiểm tra chạy tiếp KHÔNG chạy lại câu đã xong."""
    def __init__(self):
        self.calls = 0

    def generate(self, image, prompt):
        self.calls += 1
        return super().generate(image, prompt)


def records(n):
    return [{"question_id": i, "question": f"q{i}?", "image_file": f"{i}.jpg"} for i in range(n)]


def test_chay_va_chay_tiep(tmp_path):
    out = tmp_path / "pred.jsonl"
    vlm = CountingVLM()
    run_split(vlm, records(3), tmp_path, out)                     # lần 1: chạy 3 câu đầu
    rows = run_split(vlm, records(5), tmp_path, out, log_every=1) # lần 2: bộ 5 câu
    assert vlm.calls == 5                                         # chỉ chạy thêm 2 câu mới
    assert [r["question_id"] for r in rows] == [0, 1, 2, 3, 4]
    assert rows[0]["prediction"] == "unknown" and rows[0]["style"] == "plan"


def test_context_va_style(tmp_path):
    ctx = {1: [{"title": "Okapi", "text": "..."}]}
    rows = run_split(MockVLM(), records(2), tmp_path, tmp_path / "p.jsonl", style="qwen", contexts_by_qid=ctx)
    by_id = {r["question_id"]: r for r in rows}
    assert by_id[1]["prediction"] == "Okapi" and by_id[1]["n_contexts"] == 1
    assert by_id[0]["n_contexts"] == 0 and by_id[0]["style"] == "qwen"


def test_garbage_rate():
    rows = [{"raw_output": "okapi"}, {"raw_output": "!!!!"}, {"raw_output": ""}, {"raw_output": "2"}]
    assert garbage_rate(rows) == 0.5
