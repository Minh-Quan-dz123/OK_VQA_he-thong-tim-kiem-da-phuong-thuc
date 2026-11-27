"""
gating.py — "Chỉ dùng context khi model không chắc" (adaptive retrieval), chặng 8.
==================================================================================

Vấn đề (chặng 7): context giúp ĐÚNG THÊM vài chục câu Base 1 sai, nhưng làm SAI ĐI hơn 200 câu
Base 1 vốn đúng. Nếu biết trước câu nào Base 1 đã "chắc chắn", ta giữ đáp án Base 1 cho câu đó
và chỉ dùng đáp án có context cho các câu còn lại.

Giống một học sinh làm bài: câu nào chắc thì viết luôn, câu nào phân vân mới lật sách ra tra.
Lật sách cho câu đã chắc chỉ tốn thời gian và dễ bị một đoạn không liên quan làm rối.

Chính sách (policy) gồm 3 thành phần, chọn trên dev100 rồi áp dụng nguyên xi cho val:
    key           : thước đo độ tự tin của Base 1
                    "answer_prob_first"   - xác suất token đầu tiên (0..1)
                    "answer_logprob_mean" - trung bình log-xác-suất các token (≤ 0)
    tau           : ngưỡng. Base 1 tự tin >= tau thì giữ Base 1, ngược lại lấy đáp án có context
    fallback_long : True -> đáp án có context dài hơn LONG_WORDS từ (model "viết văn", gần như chắc
                    chắn 0 điểm) thì quay về Base 1

Module này chỉ dùng thư viện chuẩn + vqa_metric.evaluate, chạy được cả trên Kaggle lẫn laptop.
"""
from __future__ import annotations

import math

from vqa_metric import evaluate

KEYS = ("answer_prob_first", "answer_logprob_mean")
LONG_WORDS = 3     # đáp án OK-VQA trung bình 1,26 từ; hơn 3 từ thì gần như chắc chắn là câu văn


def confidence(row: dict, key: str) -> float:
    """Độ tự tin của một dòng kết quả. Thiếu (câu trả lời rỗng, file cũ) thì coi là thấp nhất (-inf),
    tức là sẽ nhờ tới context."""
    value = row.get(key)
    return -math.inf if value is None else float(value)


def apply_policy(base_rows: dict, rag_rows: dict, key: str, tau: float, fallback_long: bool) -> dict:
    """Ghép đáp án cuối cùng cho từng câu theo chính sách.

    Tham số:
        base_rows : question_id -> dòng kết quả Base 1 (phải có trường độ tự tin `key`)
        rag_rows  : question_id -> dòng kết quả có context
        key, tau, fallback_long : xem đầu file

    Trả về: question_id -> {"prediction": ..., "used": "base1" | "rag"}
    """
    out = {}
    for qid, b in base_rows.items():
        r = rag_rows.get(qid)
        use_base = (r is None or confidence(b, key) >= tau
                    or (fallback_long and len((r.get("prediction") or "").split()) > LONG_WORDS)
                    or not (r.get("prediction") or "").strip())
        out[qid] = {"prediction": b["prediction"] if use_base else r["prediction"],
                    "used": "base1" if use_base else "rag"}
    return out


def score(records: list[dict], choice: dict) -> float:
    """VQA Accuracy (official, %) của một bộ lựa chọn."""
    preds = {qid: c["prediction"] for qid, c in choice.items()}
    return evaluate(records, preds)["summary"]["vqa_accuracy_official"]


def candidate_taus(base_rows: dict, key: str) -> list[float]:
    """Các ngưỡng cần thử: mọi giá trị độ tự tin xuất hiện trong dữ liệu, thêm hai đầu mút.

    -inf : luôn giữ Base 1 (tương đương Base 1 thuần)
    +inf : luôn dùng context (tương đương thí nghiệm có context thuần, trừ khi fallback_long)
    Với 100 câu dev thì chỉ ~100 ngưỡng, thử hết trong chớp mắt.
    """
    values = sorted({confidence(b, key) for b in base_rows.values()} - {-math.inf})
    return [-math.inf, *values, math.inf]


def tune(records: list[dict], base_rows: dict, rag_rows: dict) -> dict:
    """Chọn chính sách tốt nhất trên MỘT tập (dev100). Không bao giờ gọi hàm này trên val.

    Bằng điểm thì chọn ngưỡng ở GIỮA dải các ngưỡng bằng điểm: 100 câu dev rất nhỏ, một ngưỡng
    nằm sát mép dải dễ là "may mắn"; ngưỡng ở giữa ổn định hơn khi chuyển sang val.

    Trả về: {"key", "tau", "fallback_long", "dev_acc", "dev_base1_acc", "dev_rag_acc", "dev_rag_share"}
    """
    best = None
    for key in KEYS:
        if not any(b.get(key) is not None for b in base_rows.values()):
            continue    # file Base 1 không có độ tự tin loại này
        for fallback_long in (False, True):
            taus = candidate_taus(base_rows, key)
            accs = [score(records, apply_policy(base_rows, rag_rows, key, t, fallback_long)) for t in taus]
            top = max(accs)
            tied = [t for t, a in zip(taus, accs) if a == top]
            tau = tied[len(tied) // 2]
            if best is None or top > best["dev_acc"]:
                best = {"key": key, "tau": tau, "fallback_long": fallback_long, "dev_acc": top}
    if best is None:
        raise ValueError("Base 1 không có trường độ tự tin nào: cần kết quả chạy bằng vlm.py chặng 8")
    choice = apply_policy(base_rows, rag_rows, best["key"], best["tau"], best["fallback_long"])
    best["dev_base1_acc"] = score(records, {q: {"prediction": b["prediction"]} for q, b in base_rows.items()})
    best["dev_rag_acc"] = score(records, {q: {"prediction": r["prediction"]} for q, r in rag_rows.items()})
    best["dev_rag_share"] = round(100 * sum(c["used"] == "rag" for c in choice.values()) / len(choice), 1)
    return best


def evaluate_policy(records: list[dict], base_rows: dict, rag_rows: dict, policy: dict) -> dict:
    """Áp dụng chính sách ĐÃ CHỌN (từ dev100) lên một tập khác (val) và chấm điểm.

    Trả về: {"acc", "base1_acc", "rag_acc", "oracle_acc", "rag_share", "evaluation"}
        oracle_acc : trần điểm nếu biết trước nên chọn bên nào (chỉ để tham khảo, không đạt được)
    """
    choice = apply_policy(base_rows, rag_rows, policy["key"], policy["tau"], policy["fallback_long"])
    result = evaluate(records, {q: c["prediction"] for q, c in choice.items()})
    base_eval = evaluate(records, {q: b["prediction"] for q, b in base_rows.items()})
    rag_eval = evaluate(records, {q: r["prediction"] for q, r in rag_rows.items()})
    b_acc = {x["question_id"]: x["acc_official"] for x in base_eval["per_question"]}
    r_acc = {x["question_id"]: x["acc_official"] for x in rag_eval["per_question"]}
    oracle = 100 * sum(max(b_acc[q], r_acc.get(q, 0.0)) for q in b_acc) / len(b_acc)
    for x in result["per_question"]:
        x["used"] = choice[x["question_id"]]["used"]
    return {"acc": result["summary"]["vqa_accuracy_official"],
            "base1_acc": base_eval["summary"]["vqa_accuracy_official"],
            "rag_acc": rag_eval["summary"]["vqa_accuracy_official"],
            "oracle_acc": round(oracle, 2),
            "rag_share": round(100 * sum(c["used"] == "rag" for c in choice.values()) / len(choice), 1),
            "evaluation": result}
