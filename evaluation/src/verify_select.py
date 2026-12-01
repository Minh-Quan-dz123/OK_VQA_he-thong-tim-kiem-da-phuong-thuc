"""
verify_select.py — Chọn đáp án bằng "SINH ỨNG VIÊN + KIỂM CHỨNG" (chặng 12).
==========================================================================

Kiến trúc cũ: VLM đọc đoạn Wikipedia rồi TỰ VIẾT đáp án -> chép thuật ngữ ("Felis catus"), viết văn,
bị đoạn văn sai chủ đề kéo đi. Kiến trúc mới: đoạn văn chỉ làm TRỌNG TÀI.

    1. Ứng viên: VLM (không context) sinh 5 đáp án bằng beam search, cộng đáp án Base 1 và đáp án
       prompt neo (chặng 11, có context). Đều là cách nói của model, không phải chữ chép từ Wikipedia.
    2. Với mỗi ứng viên c, đo hai log-xác-suất:
           noctx(c) = log P(c | ảnh, câu hỏi)                  model tự tin vào c đến đâu
           ctx(c)   = log P(c | ảnh, câu hỏi, đoạn văn top-1)    sau khi đọc đoạn văn
    3. Điểm và chọn:
           score(c) = noctx(c) + λ · [ctx(c) - noctx(c)]  =  (1 - λ) · noctx(c) + λ · ctx(c)
       Phần trong ngoặc là "đoạn văn làm c hợp lý hơn bao nhiêu". Chọn c có score cao nhất.
           λ = 0 : bỏ qua đoạn văn, gần như chọn đúng Base 1
           λ = 1 : tin hoàn toàn vào xác suất khi có đoạn văn
           λ > 1 : khuếch đại sự thay đổi do đoạn văn

Ví dụ (ảnh người cưỡi voi, "người điều khiển con vật này gọi là gì?"):
    ứng viên        noctx    ctx     ctx - noctx
    elephant trainer -0.9    -1.4     -0.5
    mahout           -3.0    -0.3     +2.7      <- đoạn văn nói về mahout làm xác suất tăng mạnh
    λ = 0.5: trainer = -1.15, mahout = -1.65 -> giữ "elephant trainer"
    λ = 1.0: trainer = -1.40, mahout = -0.30 -> đổi sang "mahout"

Chỉ có HAI thứ cần chọn trên dev100: λ và cách gộp log-xác-suất ("sum" hay "mean" theo token).
Ít tham số thì ít "học thuộc" 100 câu dev hơn so với ngưỡng gating của chặng 8.

Đầu vào: file candidates_<split>.jsonl do notebook chặng 12 ghi, mỗi dòng một câu hỏi:
    {"question_id", "base1": "...", "candidates": [
        {"answer": "mahout", "sources": ["beam3", "anchor_adv1"],
         "noctx": {"logprob_sum", "logprob_mean"}, "ctx_adv1": {...}, "ctx_adv2": {...}}, ...]}
"""
from __future__ import annotations

from gating import _norm, fallback_reason
from vqa_metric import evaluate

LAMBDAS = [round(0.1 * i, 1) for i in range(0, 21)]     # 0.0, 0.1, ..., 2.0
AGGS = ("sum", "mean")


def build_candidates(base1: str, beams: list[str], anchors: dict) -> list[dict]:
    """Gộp ứng viên từ 3 nguồn, bỏ trùng, loại ứng viên sai định dạng.

    Tham số:
        base1   : đáp án Base 1 (luôn được giữ, kể cả khi rỗng thì thay bằng "none")
        beams   : 5 đáp án beam search không context, theo thứ tự model tin nhất trước
        anchors : nguồn context -> đáp án prompt neo chặng 11, ví dụ {"adv1": "mahout", "adv2": "trainer"}

    Thứ tự: Base 1, rồi beam, rồi đáp án neo. Thứ tự này dùng để phá hòa khi chọn (select): bằng
    điểm thì ưu tiên Base 1.
    Loại: ứng viên rỗng / câu từ chối / câu văn / dài hơn 3 từ (gating.fallback_reason). KHÔNG loại
    "Border Collie" (chứa "collie"): để log-xác-suất quyết định.

    Trả về: [{"answer": "...", "sources": ["base1", "beam1", ...]}, ...]
    """
    order = [("base1", (base1 or "").strip() or "none")]
    order += [(f"beam{i}", b) for i, b in enumerate(beams, 1)]
    order += [(f"anchor_{src}", a) for src, a in sorted(anchors.items())]
    out, index = [], {}
    for source, ans in order:
        ans = (ans or "").strip()
        if source != "base1" and fallback_reason(base1, ans, ans) not in (None, "contains"):
            continue
        key = _norm(ans)
        if not key:
            continue
        if key in index:
            out[index[key]]["sources"].append(source)
        else:
            index[key] = len(out)
            out.append({"answer": ans, "sources": [source]})
    return out


def candidate_score(cand: dict, src: str, lam: float, agg: str) -> float:
    """score(c) = (1 - λ) · noctx(c) + λ · ctx(c), với log-xác-suất gộp theo agg ("sum" | "mean")."""
    key = f"logprob_{agg}"
    no, ct = cand["noctx"][key], cand[f"ctx_{src}"][key]
    return no + lam * (ct - no)


def select(row: dict, src: str, lam: float, agg: str) -> str:
    """Chọn ứng viên có điểm cao nhất cho một câu. Bằng điểm thì giữ ứng viên đứng trước (beam xếp
    theo độ tin của model). Không có ứng viên nào thì trả về đáp án Base 1."""
    cands = row.get("candidates") or []
    if not cands:
        return row["base1"]
    best = max(range(len(cands)), key=lambda i: (candidate_score(cands[i], src, lam, agg), -i))
    return cands[best]["answer"]


def accuracy(records: list[dict], preds: dict) -> float:
    """VQA Accuracy official (%) của một bộ đáp án question_id -> chuỗi."""
    return evaluate(records, preds)["summary"]["vqa_accuracy_official"]


def tune(records: list[dict], rows: list[dict], src: str) -> dict:
    """Chọn (λ, agg) tốt nhất trên MỘT tập (dev100). Không bao giờ gọi trên val.

    Bằng điểm thì chọn λ NHỎ hơn: gần Base 1 hơn, ít rủi ro hơn khi chuyển sang val (thà bỏ lỡ
    một ít lợi ích còn hơn tin nhầm đoạn văn).

    Trả về: {"lam", "agg", "dev_acc", "table": {(agg, λ): acc}}
    """
    table, best = {}, None
    for agg in AGGS:
        for lam in LAMBDAS:
            acc = accuracy(records, {r["question_id"]: select(r, src, lam, agg) for r in rows})
            table[f"{agg}@{lam}"] = acc
            if best is None or acc > best["dev_acc"] or (acc == best["dev_acc"] and lam < best["lam"]):
                best = {"lam": lam, "agg": agg, "dev_acc": acc}
    best["table"] = table
    return best


def evaluate_choice(records: list[dict], rows: list[dict], src: str, lam: float, agg: str) -> dict:
    """Chấm một lựa chọn (λ, agg) trên một tập; kèm các con số để hiểu kết quả.

    Trả về:
        acc            : điểm của hệ thống
        base1_acc      : điểm của Base 1 trên cùng tập (để so)
        candidate_oracle: điểm nếu luôn chọn được ứng viên TỐT NHẤT (trần của cách làm này;
                          thấp nghĩa là ứng viên thiếu đáp án đúng, không phải lỗi chọn)
        changed        : số câu đáp án khác Base 1, và trong đó bao nhiêu câu tốt hơn / tệ hơn
        per_question   : chi tiết từng câu (để phân tích lỗi)
    """
    preds = {r["question_id"]: select(r, src, lam, agg) for r in rows}
    ev = evaluate(records, preds)
    base_ev = evaluate(records, {r["question_id"]: r["base1"] for r in rows})
    base_acc = {x["question_id"]: x["acc_official"] for x in base_ev["per_question"]}
    sys_acc = {x["question_id"]: x["acc_official"] for x in ev["per_question"]}

    # Trần: chấm riêng từng ứng viên, lấy ứng viên tốt nhất của mỗi câu
    rec_by_id = {x["question_id"]: x for x in records}
    best_per_q = {}
    for r in rows:
        cands = [c["answer"] for c in r.get("candidates") or []] or [r["base1"]]
        best = 0.0
        for c in cands:
            acc_c = evaluate([rec_by_id[r["question_id"]]], {r["question_id"]: c})["per_question"][0]["acc_official"]
            best = max(best, acc_c)
        best_per_q[r["question_id"]] = best
    oracle = 100 * sum(best_per_q.values()) / len(best_per_q)

    changed = [r["question_id"] for r in rows
               if preds[r["question_id"]].strip().lower() != (r["base1"] or "").strip().lower()]
    return {"acc": ev["summary"]["vqa_accuracy_official"],
            "base1_acc": base_ev["summary"]["vqa_accuracy_official"],
            "candidate_oracle": round(oracle, 2),
            "changed": {"n": len(changed), "better": sum(sys_acc[q] > base_acc[q] for q in changed),
                        "worse": sum(sys_acc[q] < base_acc[q] for q in changed)},
            "per_question": [{"question_id": r["question_id"], "base1": r["base1"], "pred": preds[r["question_id"]],
                              "acc": sys_acc[r["question_id"]], "base1_acc": base_acc[r["question_id"]]}
                             for r in rows]}


# -----------------------------------------------------------------------------
# Kiểm định chéo (cross-validation) + khoảng tin cậy bootstrap (chặng 12b)
# -----------------------------------------------------------------------------
# Vì sao cần? dev100 chỉ 100 câu: quá nhỏ để chọn (λ, agg). Ở chặng 12b, dev100 chọn λ = 0 (bỏ
# đoạn văn), trong khi tín hiệu của đoạn văn có thật nhưng yếu, 100 câu không đủ để nhìn thấy.
#
# Kiểm định chéo K phần trên val: chia val thành K phần. Lần lượt mỗi phần làm "đề thi": chọn (λ, agg)
# trên K-1 phần còn lại (+ dev100), rồi áp lên phần đề thi. Mọi câu val đều được trả lời bằng tham số
# chọn KHÔNG nhìn thấy câu đó, nên điểm tổng vẫn trung thực, mà tập dùng để chọn lớn gấp ~7 lần dev100.
# Giống chia lớp thành 5 tổ: mỗi tổ được chấm bằng barem do 4 tổ kia thống nhất.
import random  # noqa: E402


def cross_validate(val_records: list[dict], val_rows: list[dict], src: str, k: int = 5, seed: int = 0,
                   extra_records: list[dict] | None = None, extra_rows: list[dict] | None = None) -> dict:
    """Điểm kiểm định chéo k phần trên val. extra_* (dev100) luôn được thêm vào tập chọn tham số.

    Trả về: {"acc", "params": [(agg, λ) của từng phần], "preds": question_id -> đáp án}
    """
    rec = {r["question_id"]: r for r in val_records + (extra_records or [])}
    ids = [r["question_id"] for r in val_rows]
    random.Random(seed).shuffle(ids)
    folds = [set(ids[i::k]) for i in range(k)]
    preds, params = {}, []
    for fold in folds:
        tune_rows = [r for r in val_rows if r["question_id"] not in fold] + (extra_rows or [])
        best = tune([rec[r["question_id"]] for r in tune_rows], tune_rows, src)
        params.append((best["agg"], best["lam"]))
        for r in val_rows:
            if r["question_id"] in fold:
                preds[r["question_id"]] = select(r, src, best["lam"], best["agg"])
    return {"acc": accuracy(val_records, preds), "params": params, "preds": preds}


def bootstrap_diff(records: list[dict], preds_a: dict, preds_b: dict, n: int = 2000, seed: int = 0) -> dict:
    """Khoảng tin cậy 95% của (điểm A - điểm B) bằng bootstrap: lấy mẫu lại các câu hỏi n lần.

    Nếu khoảng tin cậy KHÔNG chứa 0 thì chênh lệch khó là do may rủi của việc chọn câu hỏi.
    """
    a = {x["question_id"]: x["acc_official"] for x in evaluate(records, preds_a)["per_question"]}
    b = {x["question_id"]: x["acc_official"] for x in evaluate(records, preds_b)["per_question"]}
    d = [a[q] - b[q] for q in a]
    rng = random.Random(seed)
    samples = sorted(100 * sum(d[rng.randrange(len(d))] for _ in d) / len(d) for _ in range(n))
    return {"diff": round(100 * sum(d) / len(d), 2), "ci95": (round(samples[int(0.025 * n)], 2),
                                                              round(samples[int(0.975 * n)], 2))}
