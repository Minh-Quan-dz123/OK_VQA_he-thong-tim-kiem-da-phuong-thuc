"""
hyde_prompt.py — Prompt cho Multimodal HyDE và làm sạch đoạn văn giả định (P_hypo).
==================================================================================

Hai hàm, hai chiều (giống prompts.py của VQA Server ở chặng 5):
    build_hyde_prompt()  : ĐẦU VÀO — câu hỏi -> lời yêu cầu VLM viết đoạn văn kiểu Wikipedia
    clean_hypothetical() : ĐẦU RA  — đoạn VLM viết -> P_hypo sạch, dùng làm truy vấn

Không phụ thuộc torch hay model: test được tức thì, dùng chung cho server và Kaggle.

-------------------------------------------------------------------------------
Kiểu prompt đã chọn: B — "kiểu Wikipedia" (chặng 6, buổi 4)
-------------------------------------------------------------------------------
Lý do (từ kết quả đo mốc ở buổi 3): câu hỏi gốc THIẾU THÔNG TIN TỪ ẢNH.
    "How long do THESE ANIMALS live?"  ->  BM25 không có chữ "elephant" để so,
                                           reranker không biết đoạn nào đúng con vật.
Prompt B yêu cầu 4 thứ, mỗi thứ vá một chỗ yếu:

| Yêu cầu trong prompt               | Vá chỗ yếu nào                                         |
|------------------------------------|--------------------------------------------------------|
| "Start by naming the animal"       | BM25 và reranker có TÊN con vật để so                  |
| "encyclopedia-style ... Wikipedia" | Cùng văn phong với corpus, nên vector gần đoạn thật hơn |
| "that answers the question"        | Đoạn văn có nội dung trả lời (đúng hay sai đều giúp chỉ đường) |
| "Do not refer to the image"        | Tránh chữ thừa "the image shows..." không có trong Wikipedia |

Độ dài 3–4 câu (~60–100 từ): đủ chữ cho BM25, không quá dài làm "loãng" ý chính của vector.
"""
from __future__ import annotations

import re

HYDE_INSTRUCTION = (
    "Write a short encyclopedia-style paragraph (3 to 4 sentences), like a Wikipedia article, "
    "about the animal in the image that answers the question. Start by naming the animal. "
    "Do not refer to the image or the photo."
)


def build_hyde_prompt(question: str) -> str:
    """Tạo phần CHỮ của prompt HyDE (ảnh được gắn riêng ở vlm.py, giống chặng 5).

    Ví dụ:
        Question: How long do these animals live?
        Write a short encyclopedia-style paragraph (3 to 4 sentences), like a Wikipedia article, ...
    """
    return f"Question: {question.strip()}\n{HYDE_INSTRUCTION}"


# Câu "dạo đầu" model hay tự thêm, không mang nội dung, cần bỏ.
# ^ : chỉ xét ở ĐẦU đoạn; re.IGNORECASE: không phân biệt hoa/thường.
# [^.:!\n]* : các ký tự tới hết câu dạo đầu (trước dấu . : ! hoặc xuống dòng)
_PREAMBLE = re.compile(
    r"^\s*(sure|certainly|of course|okay|ok|here is|here's|below is)\b[^.:!\n]*[.:!]\s*",
    re.IGNORECASE,
)
# Cụm nhắc tới ảnh ở đầu câu: "In the image, ", "In this photo, " ...
_IMAGE_REF = re.compile(r"\b(in|from) (the|this) (image|photo|picture)\s*,?\s*", re.IGNORECASE)
# Ký hiệu markdown: tiêu đề "#", in đậm "**", gạch đầu dòng "- " hoặc "* " ở đầu dòng
_MARKDOWN = re.compile(r"(^|\n)\s*(#+\s*|[-*]\s+)|\*\*")


def clean_hypothetical(raw_output: str, question: str = "", max_words: int = 120) -> str:
    """Làm sạch đoạn VLM sinh ra thành P_hypo.

    Các bước:
        1. Bỏ câu dạo đầu ("Sure! Here is a paragraph:")
        2. Bỏ ký hiệu markdown (**, #, gạch đầu dòng)
        3. Bỏ cụm "In the image, ..." (Wikipedia không có cụm này)
        4. Gộp mọi xuống dòng và khoảng trắng thừa thành MỘT khoảng trắng
        5. Cắt còn tối đa max_words từ; nếu cắt giữa câu thì lùi về dấu chấm gần nhất
        6. Rỗng sau khi làm sạch thì DÙNG CÂU HỎI GỐC thay thế, để retrieval vẫn chạy được
           (giống "phao cứu sinh": thà tìm bằng câu hỏi còn hơn không tìm gì)

    Tham số:
        raw_output : nguyên văn VLM sinh ra
        question   : câu hỏi gốc (dùng khi phải thay thế ở bước 6)
        max_words  : giới hạn độ dài

    Ví dụ:
        "Sure! Here is a paragraph:\\n\\n**African elephant**\\nThe African elephant lives 60–70 years."
        -> "African elephant The African elephant lives 60–70 years."
    """
    # Bỏ câu dạo đầu LẶP LẠI tới khi hết: model hay viết liền nhiều câu, ví dụ
    # "Sure! Here is a short paragraph:" = "Sure!" + "Here is a short paragraph:"
    text = raw_output.strip()
    while True:
        stripped = _PREAMBLE.sub("", text, count=1)
        if stripped == text:
            break
        text = stripped
    text = _MARKDOWN.sub(" ", text)
    text = _IMAGE_REF.sub("", text)
    text = " ".join(text.split())                 # gộp khoảng trắng / xuống dòng

    words = text.split()
    if len(words) > max_words:
        text = " ".join(words[:max_words])
        last_period = text.rfind(".")
        # Chỉ lùi về dấu chấm nếu không mất quá nửa đoạn (tránh cắt cụt còn 1 câu ngắn)
        if last_period > len(text) // 2:
            text = text[: last_period + 1]

    # Viết hoa chữ đầu nếu bước 3 vừa cắt mất phần mở đầu câu ("in the image, the zebra..." -> "The zebra...")
    if text and text[0].islower():
        text = text[0].upper() + text[1:]
    return text if text else question.strip()
