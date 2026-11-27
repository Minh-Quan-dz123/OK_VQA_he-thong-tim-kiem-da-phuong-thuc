"""
vqa_metric.py — Chuẩn hóa đáp án và tính VQA Accuracy (cách chấm của OK-VQA / VQA v2).
====================================================================================

Gồm 2 phần:
    1. normalize_answer()  : làm sạch một câu trả lời trước khi so sánh
    2. score_question()    : chấm điểm một câu hỏi; evaluate(): chấm cả bộ

-------------------------------------------------------------------------------
1. Chuẩn hóa (theo đúng bộ chấm chính thức của VQA, file vqaEval.py)
-------------------------------------------------------------------------------
Cả câu trả lời của model LẪN mọi đáp án của người đều đi qua cùng một bước làm sạch:

| Bước            | Ví dụ trước              | Sau          |
|-----------------|--------------------------|--------------|
| Bỏ dấu câu      | "horns."  /  "toys-r-us" | "horns" / "toys r us" |
| Chữ thường      | "Horns"                  | "horns"      |
| Số viết bằng chữ| "two"                    | "2"          |  (chỉ zero/none → ten)
| Bỏ mạo từ       | "the horns"              | "horns"      |
| Sửa viết tắt    | "dont"                   | "don't"      |

-------------------------------------------------------------------------------
2. Chấm điểm: hai công thức
-------------------------------------------------------------------------------
Gọi N là số đáp án của người (thường 10), n là số người "trùng" với model.
Theo quyết định 1 (buổi 3), người thứ j được tính là trùng nếu câu trả lời khớp
answer_j HOẶC raw_answer_j (sau chuẩn hóa).

(a) Công thức đơn giản (trong kế hoạch dự án):

        Acc_simple = min(1, n / 3)

(b) Công thức CHÍNH THỨC của VQA (các bài báo OK-VQA đều dùng):
    Lần lượt BỎ RA từng người một, tính min(1, số người trùng trong 9 người còn lại / 3),
    rồi lấy trung bình N lần:

                      1   N
        Acc_official = ─   Σ  min(1, (n − m_j) / 3)          m_j = 1 nếu người j trùng, 0 nếu không
                      N  j=1

    Vì sao phải "bỏ ra từng người"? Để công bằng với chính người gán nhãn: nếu đem một
    người ra "chấm" như một model, câu trả lời của họ không được tự trùng với chính họ.

Hai công thức khác nhau ở đâu (N = 10):
| n (số người trùng) | simple | official | Giải thích official                     |
|--------------------|--------|----------|-----------------------------------------|
| 0                  | 0      | 0        |                                         |
| 1                  | 0,333  | 0,300    | (1×0 + 9×1/3)/10                         |
| 2                  | 0,667  | 0,600    | (2×1/3 + 8×2/3)/10                       |
| 3                  | 1,000  | 0,900    | (3×2/3 + 7×1)/10  ← 3 người chưa đủ điểm tuyệt đối |
| ≥ 4                | 1,000  | 1,000    | bỏ ai ra vẫn còn ≥ 3 người trùng         |

Project báo cáo Acc_official làm con số CHÍNH (so được với các bài báo), kèm Acc_simple.
"""
from __future__ import annotations

import re

# --- Bảng tra lấy từ bộ chấm chính thức của VQA (rút gọn phần viết tắt hay gặp) ---
MANUAL_MAP = {"none": "0", "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
              "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10"}
ARTICLES = {"a", "an", "the"}
CONTRACTIONS = {
    "aint": "ain't", "arent": "aren't", "cant": "can't", "couldnt": "couldn't", "didnt": "didn't",
    "doesnt": "doesn't", "dont": "don't", "hadnt": "hadn't", "hasnt": "hasn't", "havent": "haven't",
    "isnt": "isn't", "itd": "it'd", "itll": "it'll", "lets": "let's", "shouldnt": "shouldn't",
    "thats": "that's", "theres": "there's", "theyre": "they're", "wasnt": "wasn't", "werent": "weren't",
    "whats": "what's", "wont": "won't", "wouldnt": "wouldn't", "youre": "you're",
}
PUNCT = [";", "/", "[", "]", '"', "{", "}", "(", ")", "=", "+", "\\", "_", "-", ">", "<", "@", "`", ",", "?", "!"]
# Dấu chấm KHÔNG nằm giữa các chữ số: "horns." bỏ dấu chấm, còn "2.5" giữ nguyên
PERIOD_STRIP = re.compile(r"(?!<=\d)(\.)(?!\d)")
# Dấu phẩy giữa hai chữ số kiểu "1,000"
COMMA_STRIP = re.compile(r"(\d)(,)(\d)")


def _process_punctuation(text: str) -> str:
    """Xử lý dấu câu giống bộ chấm VQA.

    Quy tắc với mỗi dấu trong PUNCT:
        - Dấu đứng sát khoảng trắng (ví dụ "horns !") hoặc chuỗi có dạng "1,000": XÓA dấu
        - Còn lại (dấu nằm giữa chữ, ví dụ "toys-r-us"): thay bằng KHOẢNG TRẮNG
          -> "toys r us", để hai từ không bị dính vào nhau
    Cuối cùng bỏ dấu chấm không nằm giữa các chữ số.
    """
    out = text
    for p in PUNCT:
        if (p + " " in text or " " + p in text) or COMMA_STRIP.search(text) is not None:
            out = out.replace(p, "")
        else:
            out = out.replace(p, " ")
    return PERIOD_STRIP.sub("", out)


def _process_digit_article(text: str) -> str:
    """Chữ thường, đổi số viết bằng chữ thành chữ số, bỏ mạo từ, sửa viết tắt thiếu dấu nháy."""
    words = []
    for w in text.lower().split():
        w = MANUAL_MAP.get(w, w)
        if w not in ARTICLES:
            words.append(CONTRACTIONS.get(w, w))
    return " ".join(words)


def normalize_answer(text: str) -> str:
    """Làm sạch một câu trả lời.

    Ví dụ:
        "The Horns."   -> "horns"
        "Two"          -> "2"
        "toys-r-us"    -> "toys r us"
        "1,000"        -> "1000"
    """
    text = text.replace("\n", " ").replace("\t", " ").strip()
    return _process_digit_article(_process_punctuation(text)).strip()


def score_question(prediction: str, answers: list[str], raw_answers: list[str] | None = None) -> dict:
    """Chấm MỘT câu hỏi.

    Tham số:
        prediction  : câu trả lời của model (chưa chuẩn hóa cũng được)
        answers     : đáp án của người, dạng đã rút gốc từ (trường "answer")
        raw_answers : đáp án nguyên văn, CÙNG THỨ TỰ với answers (None = chỉ dùng answers)

    Trả về: {"pred_norm", "n_match", "n_answers", "acc_simple", "acc_official"}

    Câu trả lời rỗng sau chuẩn hóa thì luôn được 0 điểm (không cho "trùng" với ô trống).
    """
    raw_answers = raw_answers or answers
    if len(raw_answers) != len(answers):
        raise ValueError("answers và raw_answers phải cùng độ dài (mỗi phần tử là một người)")

    pred = normalize_answer(prediction)
    # matched[j] = True nếu người j trùng: khớp dạng rút gốc HOẶC dạng nguyên văn
    matched = [bool(pred) and pred in (normalize_answer(a), normalize_answer(r))
               for a, r in zip(answers, raw_answers)]
    n, total = sum(matched), len(matched)

    acc_simple = min(1.0, n / 3)
    # Bỏ ra từng người j: số người trùng còn lại = n − (1 nếu j trùng, 0 nếu không)
    acc_official = sum(min(1.0, (n - int(m)) / 3) for m in matched) / total
    return {"pred_norm": pred, "n_match": n, "n_answers": total,
            "acc_simple": acc_simple, "acc_official": acc_official}


def evaluate(records: list[dict], predictions: dict[int, str]) -> dict:
    """Chấm cả bộ câu hỏi.

    Tham số:
        records     : các dòng của bộ đánh giá chuẩn (prepare_eval.py)
        predictions : question_id -> câu trả lời của model

    Câu hỏi KHÔNG có câu trả lời (model lỗi, bị bỏ sót) được tính 0 điểm và liệt kê
    trong "missing", để không vô tình "đẹp hóa" điểm số bằng cách chỉ chấm câu dễ.

    Trả về: {"summary": {...}, "per_question": [...]}
        summary có điểm tổng (tính theo %) và điểm riêng cho nhóm câu nghi về thực vật.
    """
    per_question = []
    for r in records:
        pred = predictions.get(r["question_id"])
        s = score_question(pred or "", r["answers"], r.get("raw_answers"))
        # Đáp án phổ biến nhất: lấy TẤT CẢ đáp án đồng hạng nhất (có thể hòa phiếu,
        # ví dụ lion 4 phiếu, tiger 4 phiếu). Trả lời đáp án nào trong số đó cũng tính là trùng.
        counts = {a: r["answers"].count(a) for a in set(r["answers"])}
        best = max(counts.values())
        top_answers = sorted(a for a, c in counts.items() if c == best)
        per_question.append({"question_id": r["question_id"], "question": r["question"],
                             "prediction": pred, **s, "plant_like": r.get("plant_like", False),
                             "top_answers": top_answers})

    def mean(rows: list[dict], key: str) -> float | None:
        return round(100 * sum(x[key] for x in rows) / len(rows), 2) if rows else None

    plant = [x for x in per_question if x["plant_like"]]
    other = [x for x in per_question if not x["plant_like"]]
    summary = {
        "n_questions": len(per_question),
        "n_missing_predictions": sum(1 for x in per_question if x["prediction"] is None),
        "vqa_accuracy_official": mean(per_question, "acc_official"),
        "vqa_accuracy_simple": mean(per_question, "acc_simple"),
        # Tỉ lệ câu mà model trả lời ĐÚNG một trong các đáp án đồng hạng nhất (chỉ số phụ)
        "exact_top_answer_rate": round(100 * sum(x["pred_norm"] in {normalize_answer(a) for a in x["top_answers"]}
                                                 for x in per_question) / len(per_question), 2),
        "questions_with_tied_top_answers": sum(len(x["top_answers"]) > 1 for x in per_question),
        "plant_like": {"n": len(plant), "vqa_accuracy_official": mean(plant, "acc_official")},
        "non_plant": {"n": len(other), "vqa_accuracy_official": mean(other, "acc_official")},
    }
    return {"summary": summary, "per_question": per_question}