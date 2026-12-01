"""Test chế độ xem lại + xếp hạng ứng viên, trên dữ liệu nhỏ tự tạo (không cần file thật)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import verify_select as vs  # noqa: E402  (demo.core đã thêm evaluation/src vào sys.path)
from demo.core.replay import FILTERS, ReplayStore  # noqa: E402
from demo.core.scoring import answer_counts, rank_candidates, source_label  # noqa: E402


def cand(answer, sources, no, ctx):
    """Một ứng viên theo định dạng file candidates_rescored (chỉ cần logprob_sum / mean)."""
    return {"answer": answer, "sources": sources,
            "noctx": {"logprob_sum": no, "logprob_mean": no / 2},
            "ctx_adv2": {"logprob_sum": ctx, "logprob_mean": ctx / 2}}


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def make_data(tmp_path):
    """3 câu val: câu 1 đổi đáp án và tốt hơn, câu 2 giữ Base 1, câu 3 đổi và tệ hơn."""
    recs = [
        {"question_id": 1, "question": "What is this animal known for?", "image_path": "img/1.jpg",
         "answers": ["trunk"] * 10},
        {"question_id": 2, "question": "What kind of bird is this?", "image_path": "img/2.jpg",
         "answers": ["robin"] * 6 + ["sparrow"] * 4},
        {"question_id": 3, "question": "What breed is the dog?", "image_path": "img/3.jpg",
         "answers": ["beagle"] * 10},
    ]
    rows = [
        {"question_id": 1, "base1": "memory", "beams": ["memory", "trunk"],
         "candidates": [cand("memory", ["base1", "beam1"], -0.9, -9.2), cand("trunk", ["beam2"], -1.5, -2.1)]},
        {"question_id": 2, "base1": "robin", "beams": ["robin", "sparrow"],
         "candidates": [cand("robin", ["base1", "beam1"], -0.5, -1.0), cand("sparrow", ["beam2"], -2.0, -0.5)]},
        {"question_id": 3, "base1": "beagle", "beams": ["beagle", "hound"],
         "candidates": [cand("beagle", ["base1", "beam1"], -1.0, -8.0), cand("hound", ["beam2"], -1.2, -1.0)]},
    ]
    write_jsonl(tmp_path / "eval" / "okvqa_animals_val.jsonl", recs)
    write_jsonl(tmp_path / "cand" / "candidates_rescored_val.jsonl", rows)
    write_jsonl(tmp_path / "ctx" / "contexts_adv2_val.jsonl",
                [{"question_id": 1, "contexts": [{"title": "Elephant", "text": "Elephants have a trunk."}]}])
    (tmp_path / "img").mkdir()
    (tmp_path / "img" / "1.jpg").write_bytes(b"x")
    return {"eval": tmp_path / "eval", "candidates": tmp_path / "cand", "contexts": tmp_path / "ctx",
            "hyde": tmp_path / "hyde", "images_root": tmp_path}


def test_rank_matches_verify_select():
    """Ứng viên xếp đầu phải trùng verify_select.select (đúng code đã cho ra điểm báo cáo)."""
    cands = [cand("a", ["base1"], -1.0, -5.0), cand("b", ["beam2"], -1.2, -1.0), cand("c", ["beam3"], -3, 0)]
    for lam in (0.0, 0.1, 0.5, 1.0):
        ranked = rank_candidates(cands, "adv2", lam, "sum")
        assert ranked[0]["answer"] == vs.select({"base1": "a", "candidates": cands}, "adv2", lam, "sum")
        assert sum(r["chosen"] for r in ranked) == 1
        assert [r["score"] for r in ranked] == sorted((r["score"] for r in ranked), reverse=True)


def test_rank_tie_prefers_first():
    """Bằng điểm thì ứng viên đứng trước (Base 1) thắng, giống select()."""
    cands = [cand("a", ["base1"], -1.0, -1.0), cand("b", ["beam2"], -1.0, -1.0)]
    assert rank_candidates(cands, "adv2", 0.1, "sum")[0]["answer"] == "a"


def test_rank_without_ctx_uses_noctx():
    """Ứng viên không có điểm có-context thì điểm cuối = điểm không-context, delta = 0."""
    c = {"answer": "x", "sources": ["base1"], "noctx": {"logprob_sum": -2.0, "logprob_mean": -1.0}}
    r = rank_candidates([c], "adv2", 0.1, "sum")[0]
    assert r["score"] == -2.0 and r["delta"] == 0


def test_store_summary_and_filters(tmp_path):
    store = ReplayStore(make_data(tmp_path))
    assert store.available_splits() == ["val"]
    assert any("dev100" in m for m in store.missing)       # dev100 thiếu file: bỏ qua, không lỗi
    s = store.split_summary("val")
    assert s["n"] == 3 and s["changed"] == 2 and s["better"] == 1 and s["worse"] == 1
    assert store.find("val", "Đổi và TỐT hơn Base 1") == [1]
    assert store.find("val", "Đổi và TỆ hơn Base 1") == [3]
    assert store.find("val", "Tất cả", "bird") == [2]
    assert set(FILTERS) >= {"Tất cả", "Hệ thống đổi đáp án so với Base 1"}


def test_store_view(tmp_path):
    store = ReplayStore(make_data(tmp_path))
    v = store.view("val", 1)
    assert v["ranked"][0]["answer"] == "trunk" and v["ranked"][0]["acc"] == 1.0
    assert v["image"] is not None and v["contexts"][0]["title"] == "Elephant"
    assert store.view("val", 2)["image"] is None             # ảnh không tồn tại -> None, không lỗi
    assert v["p_hypo"] == ""                                  # không có file HyDE -> chuỗi rỗng


def test_helpers():
    assert source_label("beam3") == "beam 3" and source_label("anchor_adv2") == "neo adv2"
    assert answer_counts({"answers": ["a", "b", "a"]}) == [("a", 2), ("b", 1)]
