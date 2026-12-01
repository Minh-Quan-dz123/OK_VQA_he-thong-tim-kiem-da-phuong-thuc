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


class ConfidentVLM(MockVLM):
    """MockVLM trả thêm độ tự tin, giống QwenVLM chặng 8."""
    def generate(self, image, prompt):
        out = super().generate(image, prompt)
        out.update({"answer_logprob_mean": -0.1, "answer_prob_first": 0.9, "n_answer_tokens": 1})
        return out


def test_prompt_kwargs_va_do_tu_tin(tmp_path):
    ctx = {0: [{"title": "Okapi", "text": "a"}, {"title": "Giraffe", "text": "b"}, {"title": "Zebra", "text": "c"}]}
    cfg = {"layout": "context_first", "guard": True, "max_contexts": 2}
    rows = run_split(ConfidentVLM(), records(2), tmp_path, tmp_path / "p.jsonl", style="qwen",
                     contexts_by_qid=ctx, prompt_kwargs=cfg)
    by_id = {r["question_id"]: r for r in rows}
    assert by_id[0]["prediction"] == "Okapi"           # mock đọc được dòng "- Okapi: ..."
    assert by_id[0]["n_contexts"] == 2                  # đã cắt từ 3 xuống 2 đoạn
    assert by_id[0]["prompt_cfg"] == cfg
    assert by_id[1]["n_contexts"] == 0 and by_id[1]["answer_prob_first"] == 0.9


def test_khong_co_do_tu_tin_thi_khong_ghi(tmp_path):
    rows = run_split(MockVLM(), records(1), tmp_path, tmp_path / "p.jsonl")
    assert "answer_prob_first" not in rows[0] and "prompt_cfg" not in rows[0]


def test_anchor_by_qid_truyen_dung_dap_an_tung_cau(tmp_path):
    ctx = {0: [{"title": "Okapi", "text": "a"}], 1: [{"title": "Zebra", "text": "b"}]}
    rows = run_split(MockVLM(), records(2), tmp_path, tmp_path / "p.jsonl", style="qwen", contexts_by_qid=ctx,
                     prompt_kwargs={"layout": "anchor", "max_contexts": 1}, anchor_by_qid={0: "cat", 1: "dog"})
    assert {r["question_id"]: r["first_answer"] for r in rows} == {0: "cat", 1: "dog"}
