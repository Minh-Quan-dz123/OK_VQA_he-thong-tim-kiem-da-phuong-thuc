"""
scoring.py — Xếp hạng ứng viên và chấm điểm, dùng chung cho chế độ xem lại và chạy thật.
=======================================================================================

Không viết lại công thức: gọi thẳng verify_select.candidate_score / select và
vqa_metric.score_question, tức đúng code đã cho ra con số 67.09 trong báo cáo.
"""
from __future__ import annotations

import verify_select as vs
from vqa_metric import score_question

from .settings import FINAL_AGG, FINAL_LAMBDA, FINAL_SOURCE

# Tên hiển thị của các nguồn ứng viên (trường "sources" do verify_select.build_candidates ghi)
SOURCE_LABELS = {
    "base1": "Base 1",
    "anchor_adv1": "neo adv1",
    "anchor_adv2": "neo adv2",
}


def source_label(source: str) -> str:
    """Đổi mã nguồn sang tên dễ đọc: "beam3" -> "beam 3", "anchor_adv2" -> "neo adv2"."""
    if source.startswith("beam"):
        return "beam " + source[4:]
    return SOURCE_LABELS.get(source, source)


def rank_candidates(candidates: list[dict], src: str = FINAL_SOURCE, lam: float = FINAL_LAMBDA,
                    agg: str = FINAL_AGG) -> list[dict]:
    """Tính điểm cuối của từng ứng viên và xếp từ cao xuống thấp.

    Tham số:
        candidates : danh sách ứng viên, mỗi phần tử có "answer", "sources", "noctx", "ctx_<src>"
                     (định dạng file candidates_rescored của chặng 12b, và cũng là định dạng
                     GPU backend trả về ở chế độ chạy thật)
        src, lam, agg : cấu hình chấm (mặc định là cấu hình hệ thống cuối)

    Trả về: danh sách mới (không sửa input), mỗi phần tử:
        {"index", "answer", "sources", "noctx", "ctx", "delta", "score", "chosen"}
        - noctx / ctx : log-xác-suất của ứng viên khi KHÔNG / CÓ đoạn văn (càng gần 0 càng tin)
        - delta       : ctx − noctx, đoạn văn đẩy ứng viên lên (+) hay kéo xuống (−)
        - chosen      : True cho đúng MỘT ứng viên, trùng với verify_select.select()

    Thứ tự phá hòa giống select(): bằng điểm thì ứng viên đứng trước (index nhỏ) thắng.
    """
    key = f"logprob_{agg}"
    rows = []
    for i, c in enumerate(candidates):
        no = c["noctx"][key]
        ct = c.get(f"ctx_{src}", c["noctx"])[key]
        rows.append({"index": i, "answer": c["answer"], "sources": list(c.get("sources", [])),
                     "noctx": no, "ctx": ct, "delta": ct - no,
                     "score": vs.candidate_score(c, src, lam, agg) if f"ctx_{src}" in c else no,
                     "chosen": False})
    rows.sort(key=lambda r: (-r["score"], r["index"]))
    if rows:
        rows[0]["chosen"] = True
    return rows


def question_accuracy(prediction: str, record: dict) -> float:
    """VQA Accuracy chính thức (0..1) của MỘT câu trả lời cho MỘT câu hỏi."""
    return score_question(prediction or "", record["answers"], record.get("raw_answers"))["acc_official"]


def answer_counts(record: dict) -> list[tuple[str, int]]:
    """Đáp án của 10 người chấm, gộp lại và đếm phiếu, nhiều phiếu nhất lên trước.

    Ví dụ: [("robin", 4), ("cardinal", 2), ("sparrow", 2), ("cedar waxwing", 2)]
    """
    counts: dict[str, int] = {}
    for a in record.get("answers", []):
        counts[a] = counts.get(a, 0) + 1
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
