"""Test các khối HTML của giao diện: thoát ký tự lạ, đánh dấu đúng ứng viên được chọn, màu đúng chiều."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from demo.ui_render import (render_candidates, render_passages, render_split_summary, render_status,  # noqa: E402
                            render_verdict)


def row(answer, score, chosen=False, acc=None, delta=0.0):
    return {"index": 0, "answer": answer, "sources": ["base1", "beam2"], "noctx": score, "ctx": score + delta,
            "delta": delta, "score": score, "chosen": chosen, "acc": acc}


def test_escapes_untrusted_text():
    html = render_passages([{"title": "<script>x</script>", "text": "a < b & c"}])
    assert "<script>" not in html and "&lt;script&gt;" in html and "a &lt; b &amp; c" in html
    assert "<script>" not in render_verdict("<b>q</b>", "<i>", "x")


def test_candidates_table():
    html = render_candidates([row("trunk", -1.5, True, 1.0, -0.6), row("memory", -1.7, False, 0.0, -8.3)])
    assert html.count("class=\"chosen\"") == 1 and "trunk" in html and "beam 2" in html
    assert "VQA" in html and "VQA" not in render_candidates([row("a", -1, True)], show_acc=False).split("<table")[1]
    assert "Không có ứng viên" in render_candidates([])


def test_verdict_tone_and_summary_check():
    assert "better" in render_verdict("q", "memory", "trunk", 0.0, 1.0)
    assert "worse" in render_verdict("q", "trunk", "memory", 1.0, 0.0)
    ok = render_split_summary("val", {"n": 787, "base1": 64.9, "final": 67.09, "oracle": 86.12,
                                      "changed": 85, "better": 33, "worse": 16})
    assert "Khớp" in ok
    bad = render_split_summary("val", {"n": 787, "base1": 64.9, "final": 66.0, "oracle": 86.12,
                                       "changed": 85, "better": 33, "worse": 16})
    assert "KHÔNG khớp" in bad


def test_status():
    html = render_status({"backend": {"error": "không kết nối được"}, "retrieval": {"status": "ok", "reranker": None}})
    assert "không kết nối được" in html and "KHÔNG có reranker" in html
