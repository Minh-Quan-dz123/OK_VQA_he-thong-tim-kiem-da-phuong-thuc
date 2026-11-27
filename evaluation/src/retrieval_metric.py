"""
retrieval_metric.py — Đo chất lượng TRUY XUẤT: top-K đoạn văn có chứa đáp án không?
==================================================================================

Vì sao cần thước đo riêng cho retrieval?
    Điểm VQA (chặng 5) đo CẢ HỆ THỐNG: retrieval tốt mà VLM đọc kém vẫn ra điểm thấp.
    Muốn biết riêng phần TÌM KIẾM tốt hay dở (để chọn prompt HyDE, so BM25/Dense/Hybrid),
    cần một thước đo chỉ nhìn vào các đoạn văn tìm được.

-------------------------------------------------------------------------------
1. Answer-Containment@K (thước đo chính)
-------------------------------------------------------------------------------
Một câu hỏi được tính là "tìm thấy" nếu ÍT NHẤT MỘT trong K đoạn đầu tiên CHỨA một đáp án:

                          #{câu hỏi có ≥ 1 đoạn trong top-K chứa đáp án}
    Containment@K  =  ─────────────────────────────────────────────────
                                       #{câu hỏi}

Ví dụ câu "How long do elephants live?", đáp án {"70 years", "60 70 years", ...}:
    đoạn 1: "...calf is fully capable of grooming..."          không chứa
    đoạn 2: "...can live up to 70 years in the wild..."        CHỨA "70 years"
    -> Containment@1 = 0, Containment@2 = Containment@5 = 1 cho câu này

-------------------------------------------------------------------------------
2. MRR@K (Mean Reciprocal Rank): đoạn chứa đáp án đứng CAO tới đâu?
-------------------------------------------------------------------------------
                  1    N        1
    MRR@K   =    ─     Σ    ────────        r_i = hạng của đoạn ĐẦU TIÊN chứa đáp án (0 điểm nếu > K)
                  N   i=1     r_i

    Hạng 1 -> 1 điểm, hạng 2 -> 0,5, hạng 5 -> 0,2. Containment chỉ hỏi "CÓ hay KHÔNG",
    MRR thưởng thêm cho việc đưa đúng đoạn lên ĐẦU. Giống tìm kiếm Google: kết quả đúng
    ở dòng 1 tốt hơn nhiều so với ở cuối trang.

-------------------------------------------------------------------------------
3. Hai cách hiểu "đáp án"
-------------------------------------------------------------------------------
    any   : MỌI đáp án của người (cả answer lẫn raw_answer). Dễ dãi: đáp án do 1 người ghi
            (ví dụ "long") có thể tình cờ xuất hiện trong đoạn chẳng liên quan.
    major : chỉ đáp án được ≥ 3 người chọn, tức đáp án mà nếu VLM trả lời thì được ≥ 0,9 điểm.
            Khắt khe hơn, sát với điều thực sự giúp VQA.
    Báo cáo cả hai; "major" là con số chính.

Bỏ qua "yes"/"no": câu có/không gần như đoạn nào cũng "chứa" chữ yes/no, hoặc không chứa
mà vẫn trả lời được, nên không đo được bằng cách này. Câu hỏi KHÔNG còn đáp án nào để
so (ví dụ toàn yes/no) bị LOẠI khỏi mẫu số và được đếm riêng.

Giới hạn (cần ghi trong báo cáo): "chứa chữ" không đồng nghĩa "liên quan". Đoạn về
Zimbabwe có chữ "africa" vẫn được tính, dù không nói gì về con vật. Kế hoạch dự án cũng
ghi rõ đây là chỉ số PHỤ, không thay được Recall@K có nhãn liên quan do người gán.
"""
from __future__ import annotations

import re

ARTICLES = {"a", "an", "the"}
YES_NO = {"yes", "no"}
_NON_WORD = re.compile(r"[^a-z0-9]+")
DEFAULT_KS = (1, 3, 5, 10, 20)


def normalize_text(text: str) -> str:
    """Chuẩn hóa để SO KHỚP CHỮ: chữ thường, mọi ký tự không phải chữ/số thành khoảng trắng, bỏ mạo từ.

    Dùng CÙNG một hàm cho cả đoạn văn lẫn đáp án, nên hai bên luôn cùng quy tắc.
    Vì sao không dùng normalize_answer của vqa_metric? Hàm đó thiết kế cho câu trả lời
    1–3 từ; với đoạn văn 200 từ, quy tắc xử lý dấu phẩy của nó có thể dính các từ vào nhau.

    Ví dụ: "The African bush-elephant lives 60-70 years." -> "african bush elephant lives 60 70 years"
    """
    words = _NON_WORD.sub(" ", text.lower()).split()
    return " ".join(w for w in words if w not in ARTICLES)


def answer_sets(record: dict) -> dict[str, set[str]]:
    """Từ một dòng của bộ đánh giá, tạo 2 tập đáp án đã chuẩn hóa: "any" và "major" (bỏ yes/no).

    Đếm phiếu theo TỪNG NGƯỜI: người j "bầu" cho cả answer_j lẫn raw_answer_j (nếu khác nhau),
    giống quy tắc chấm VQA (quyết định 1, chặng 5).
    """
    votes: dict[str, int] = {}
    for a, r in zip(record["answers"], record.get("raw_answers") or record["answers"]):
        for form in {normalize_text(a), normalize_text(r)}:   # set: một người không bầu 2 lần cho cùng 1 chữ
            if form and form not in YES_NO:
                votes[form] = votes.get(form, 0) + 1
    return {"any": set(votes), "major": {f for f, v in votes.items() if v >= 3}}


def first_hit_rank(passages: list[str], answers: set[str]) -> int | None:
    """Hạng (bắt đầu từ 1) của đoạn ĐẦU TIÊN chứa trọn một đáp án; None nếu không đoạn nào chứa.

    "Chứa trọn" theo RANH GIỚI TỪ: đáp án "cat" khớp "the cat sat" nhưng KHÔNG khớp "category".
    Cách làm: thêm khoảng trắng hai đầu cả hai chuỗi rồi tìm " cat " trong " ... ".
    """
    if not answers:
        return None
    padded = [f" {a} " for a in answers]
    for rank, text in enumerate(passages, 1):
        t = f" {normalize_text(text)} "
        if any(a in t for a in padded):
            return rank
    return None


def evaluate_retrieval(records: list[dict], runs: dict[int, list[dict]], ks=DEFAULT_KS) -> dict:
    """Chấm cả bộ.

    Tham số:
        records : bộ đánh giá chuẩn (chặng 5, buổi 3)
        runs    : question_id -> danh sách đoạn đã xếp hạng, mỗi đoạn có "text" (và "title" nếu có)
        ks      : các mốc K cần đo

    Trả về: {"summary": {...}, "per_question": [...]}
    Đoạn được ghép "tiêu đề + nội dung" trước khi so (giống cách đánh chỉ mục ở chặng 3), nên
    câu hỏi "what animal is this" -> "zebra" được tính là tìm thấy nếu tiêu đề đoạn là "Zebra".
    """
    max_k = max(ks)
    per_q, skipped = [], 0
    for r in records:
        ans = answer_sets(r)
        if not ans["any"]:
            skipped += 1          # chỉ có đáp án yes/no: không đo được bằng cách chứa chữ
            continue
        passages = runs.get(r["question_id"], [])[:max_k]
        texts = [f"{p.get('title') or ''} {p['text']}" for p in passages]
        per_q.append({"question_id": r["question_id"], "question": r["question"],
                      "n_passages": len(passages),
                      "rank_any": first_hit_rank(texts, ans["any"]),
                      "rank_major": first_hit_rank(texts, ans["major"]),
                      "has_major": bool(ans["major"])})

    def block(key: str, rows: list[dict]) -> dict:
        """Containment@K (%) và MRR@max_k (%) cho một cách hiểu đáp án."""
        n = len(rows)
        if n == 0:
            return {"n": 0}
        out = {"n": n}
        for k in ks:
            out[f"containment@{k}"] = round(100 * sum(1 for x in rows if x[key] and x[key] <= k) / n, 2)
        out[f"mrr@{max_k}"] = round(100 * sum(1 / x[key] for x in rows if x[key]) / n, 2)
        return out

    summary = {
        "n_questions": len(records),
        "n_skipped_yes_no_only": skipped,
        "n_missing_runs": sum(1 for x in per_q if x["n_passages"] == 0),
        "any": block("rank_any", per_q),
        # "major" chỉ tính trên câu CÓ đáp án ≥ 3 phiếu (câu nào người cũng không đồng thuận thì bỏ)
        "major": block("rank_major", [x for x in per_q if x["has_major"]]),
    }
    return {"summary": summary, "per_question": per_q}