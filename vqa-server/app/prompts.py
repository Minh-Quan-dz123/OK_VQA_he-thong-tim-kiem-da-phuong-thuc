"""
prompts.py — Đóng gói câu hỏi + context thành prompt, và lọc đáp án ngắn từ output của VLM.
==========================================================================================

Hai hàm, hai chiều:
    build_prompt()   : ĐẦU VÀO  — câu hỏi (+ các đoạn Wikipedia) -> chuỗi văn bản gửi VLM
    extract_answer() : ĐẦU RA   — câu VLM sinh ra -> đáp án ngắn để chấm điểm

File này KHÔNG phụ thuộc torch hay model, nên test được ngay trong vài mili-giây,
và được DÙNG CHUNG ở cả server trên laptop lẫn notebook Kaggle. Nhờ vậy prompt
ở hai nơi chắc chắn giống hệt nhau.

Prompt theo kế hoạch dự án (giai đoạn 3):
    Text Input = Q + "Context:" + P(1) + ... + P(K2)
                 + "Based on the image and context, answer the question in 1 to 3 words."

Ví dụ CÓ context (Advanced, chặng 7):
    Question: What is the closest relative of this animal?
    Context:
    [1] Okapi: The okapi is the only living relative of the giraffe...
    [2] Giraffe: Giraffes are large African hoofed mammals...
    Based on the image and context, answer the question in 1 to 3 words.

Ví dụ KHÔNG context (Base 1, hôm nay):
    Question: What is the closest relative of this animal?
    Based on the image, answer the question in 1 to 3 words.
    (bỏ chữ "and context" vì không có context, tránh làm model "đi tìm" thứ không tồn tại)
"""
from __future__ import annotations

import re

INSTRUCTION_WITH_CONTEXT = "Based on the image and context, answer the question in 1 to 3 words."
INSTRUCTION_NO_CONTEXT = "Based on the image, answer the question in 1 to 3 words."

# Hai "kiểu" câu lệnh cuối prompt, so sánh trên tập dev100 (buổi 7):
#   plan : đúng câu chữ trong kế hoạch dự án ("in 1 to 3 words")
#   qwen : câu lệnh Qwen2.5-VL được huấn luyện cho dạng bài VQA ("a single word or phrase").
#          Buổi 5 thấy model dùng đủ 3 từ ("time and love", "old english sheepdog") trong khi
#          đáp án của người trung bình chỉ 1,25 từ; kiểu này có thể giúp trả lời ngắn hơn.
# Mỗi kiểu gồm (câu lệnh khi CÓ context, câu lệnh khi KHÔNG có context).
INSTRUCTIONS = {
    "plan": (INSTRUCTION_WITH_CONTEXT, INSTRUCTION_NO_CONTEXT),
    "qwen": ("Based on the image and context, answer the question using a single word or phrase.",
             "Answer the question using a single word or phrase."),
}


def build_prompt(question: str, contexts: list[dict] | None = None, max_words_per_context: int | None = None,
                 style: str = "plan") -> str:
    """Tạo phần CHỮ của prompt. Ảnh được gắn riêng ở vlm.py.

    Tham số:
        question              : câu hỏi OK-VQA
        contexts              : các đoạn Wikipedia, mỗi đoạn {"title": ..., "text": ...}; None/[] = Base 1
        max_words_per_context : cắt mỗi đoạn còn tối đa N từ (None = giữ nguyên).
                                5 đoạn × 200 từ ≈ 1.300 token: trên CPU rất chậm, nên có tùy chọn
                                rút gọn để thử nhanh. Thí nghiệm chính thức giữ nguyên độ dài.
        style                 : "plan" (mặc định, đúng kế hoạch) hoặc "qwen" (xem INSTRUCTIONS)

    Đánh số [1], [2]... cho từng đoạn: giúp model phân biệt ranh giới các đoạn,
    và sau này phân tích được model dựa vào đoạn nào.
    """
    if style not in INSTRUCTIONS:
        raise ValueError(f"style phải là một trong {list(INSTRUCTIONS)}")
    with_ctx, no_ctx = INSTRUCTIONS[style]
    lines = [f"Question: {question.strip()}"]
    if contexts:
        lines.append("Context:")
        for i, c in enumerate(contexts, 1):
            text = " ".join(c["text"].split())       # gộp nhiều khoảng trắng/xuống dòng thành 1 khoảng trắng
            if max_words_per_context:
                text = " ".join(text.split()[:max_words_per_context])
            title = (c.get("title") or "").strip()
            lines.append(f"[{i}] {title}: {text}" if title else f"[{i}] {text}")
        lines.append(with_ctx)
    else:
        lines.append(no_ctx)
    return "\n".join(lines)


# Các "lời dẫn" model hay tự thêm vào trước đáp án, cần bỏ đi
_PREFIX = re.compile(r"^\s*(the\s+)?(final\s+)?(short\s+)?answer\s*(is)?\s*[:\-]?\s*", re.IGNORECASE)


def extract_answer(raw_output: str, max_words: int = 5) -> str:
    """Lấy đáp án ngắn từ câu VLM sinh ra.

    Model đã được dặn "1 to 3 words", nhưng đôi khi vẫn:
        "Answer: Okapi."                 -> "Okapi"
        "Okapi\\nThe okapi is related..." -> "Okapi"           (chỉ lấy dòng đầu)
        "**Okapi**"                       -> "Okapi"           (bỏ ký hiệu in đậm)
        "\\"okapi\\""                      -> "okapi"           (bỏ ngoặc kép)

    Không tự chuẩn hóa chữ hoa/thường hay mạo từ ở đây: việc đó do vqa_metric.normalize_answer
    làm lúc chấm, để mọi đáp án (của model lẫn của người) đi qua CÙNG một quy tắc.

    max_words: giới hạn an toàn. Model "nói dài" thì cắt còn 5 từ đầu, tránh một câu
    trả lời dài lê thê. Câu dài gần như chắc chắn bị chấm 0, nhưng vẫn nên giữ gọn
    để file kết quả dễ đọc.
    """
    text = raw_output.strip()
    if not text:
        return ""
    text = text.splitlines()[0]                  # chỉ dòng đầu tiên
    text = _PREFIX.sub("", text)                 # bỏ "Answer:", "The answer is"...
    text = text.replace("**", "").strip().strip("\"'`").strip()
    text = text.rstrip(".!")                     # bỏ dấu chấm/chấm than cuối câu
    return " ".join(text.split()[:max_words])
