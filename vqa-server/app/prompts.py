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


# -----------------------------------------------------------------------------
# Chặng 8: bố cục "context TRƯỚC, câu hỏi SAU" (layout="context_first")
# -----------------------------------------------------------------------------
# Phân tích chặng 7 (compare_vqa.py, 787 câu val) cho thấy context làm Qwen 3B tệ đi:
#   - 217 câu Base 1 đúng bị Adv 2 làm sai ("collie" -> "Border Collie", "horns" -> "Ossicones")
#   - 12-17% câu trả lời thành một câu văn ("The person is wearing sneakers") -> 0 điểm
# Nguyên nhân có thể là BỐ CỤC: kiểu cũ đặt "Question:" ở ĐẦU, sau đó ~1.000 token context,
# rồi mới tới câu lệnh. Câu hỏi bị đẩy ra xa, và model bắt chước định dạng "[i] Title: text".
#
# Bố cục mới:
#     Reference passages from Wikipedia (they may be irrelevant):
#     - Okapi: The okapi is ...
#     - Giraffe: Giraffes are ...
#     <câu dặn chống nhiễu, tùy chọn>
#     Question: What is the closest relative of this animal?
#     Answer the question using a single word or phrase.
#
# Hai dòng cuối GIỐNG HỆT prompt Base 1 kiểu "qwen" (63,0 trên dev100, 60,69 trên val).
# Tức là: prompt mới = prompt Base 1 + một khối tài liệu tham khảo đặt phía trên.
# Model gặp lại đúng định dạng VQA mà nó được huấn luyện ở ngay cuối, sát chỗ phải trả lời.
CONTEXT_HEADER = "Reference passages from Wikipedia (they may be irrelevant):"

# Câu dặn chống nhiễu (guard): nói thẳng với model rằng tài liệu có thể sai chủ đề,
# và đáp án nên là từ thông dụng (đáp án OK-VQA trung bình chỉ 1,26 từ, kiểu "collie", "horns").
GUARD_INSTRUCTION = ("Use the passages only if they help answer the question; otherwise rely on the image "
                     "and common knowledge. Prefer a short, common answer.")
FINAL_INSTRUCTION = "Answer the question using a single word or phrase."
LAYOUTS = ("question_first", "context_first", "anchor")

# -----------------------------------------------------------------------------
# Chặng 11: bố cục "NEO" (layout="anchor") + ví dụ mẫu (few-shot), KHÔNG cần fine-tune
# -----------------------------------------------------------------------------
# Phân tích chặng 8-9 trên val: context giúp đúng thêm 54 câu nhưng làm SAI 145 câu Base 1 vốn đúng.
# Lý do: prompt cũ để model trả lời LẠI TỪ ĐẦU sau khi đọc context, nên mặc định là "tin context".
# Bố cục neo ĐẢO mặc định: đưa đáp án Base 1 (chỉ nhìn ảnh) vào prompt, dặn model GIỮ đáp án đó,
# chỉ đổi khi đoạn văn cho thấy rõ có đáp án tốt hơn. Giống học sinh đã làm xong bài, chỉ sửa câu
# nào sách chứng minh là sai, chứ không làm lại cả bài theo sách.
#
#     <khối ví dụ mẫu, tùy chọn>
#     Reference passage from Wikipedia (it may be irrelevant):
#     - Border Collie: The Border Collie is a British breed of herding dog...
#     Question: What breed is this dog?
#     First answer (from the image alone): collie
#     <câu dặn giữ đáp án>
#     Answer the question using a single word or phrase.
#
# Qwen 7B rất nghe lời câu dặn (chặng 9: câu "they may be irrelevant" làm nó từ chối trả lời);
# bố cục neo biến tính "nghe lời" đó thành lợi thế.
ANCHOR_HEADER = "Reference passage from Wikipedia (it may be irrelevant):"
ANCHOR_RULE = ("Keep the first answer unless the passage clearly shows it is wrong or gives the specific fact "
               "the question asks for. Use a short, everyday answer, like a typical person would.")

# Ví dụ mẫu CHỈ CÓ CHỮ (không ảnh, để prompt không quá dài). Tự viết tay, KHÔNG lấy từ val hay
# dev100, để không rò rỉ đáp án tập đánh giá. Mỗi ví dụ dạy một tình huống:
#   cat, collie, milk : đoạn văn quá chi tiết (Felis catus, Border Collie, Holstein) -> giữ từ thông dụng
#   joey, fish        : đoạn văn có đúng kiến thức câu hỏi cần -> đổi theo đoạn văn
#   20 years          : đoạn văn không liên quan -> giữ nguyên đáp án đầu
FEWSHOT_EXAMPLES = [
    ("What kind of animal is this?", "cat",
     "Cat: The cat (Felis catus) is a small domesticated carnivorous mammal.", "cat"),
    ("What is a baby of this animal called?", "baby",
     "Kangaroo: A young kangaroo is called a joey.", "joey"),
    ("What breed is this dog?", "collie",
     "Border Collie: The Border Collie is a British breed of herding dog.", "collie"),
    ("How long can this animal live?", "20 years",
     "Zebra: Zebras have distinctive black-and-white striped coats.", "20 years"),
    ("What is this animal raised for?", "milk",
     "Holstein Friesian: The Holstein is a breed of dairy cattle known for high milk production.", "milk"),
    ("What do these birds eat?", "bread",
     "Pelican: Pelicans feed mainly on fish caught near the water surface.", "fish"),
]


def fewshot_block() -> list[str]:
    """Các dòng của khối ví dụ mẫu, mỗi ví dụ một dòng gọn (câu hỏi | đáp án đầu | đoạn văn | đáp án cuối).

    Câu mở đầu nói rõ đây chỉ là ví dụ, không liên quan đến ảnh hiện tại, để model không lấy
    "cat" hay "joey" làm đáp án cho câu hỏi thật.
    """
    lines = ["Examples of how to decide (they are NOT about the current image):"]
    for q, first, passage, final in FEWSHOT_EXAMPLES:
        lines.append(f'Question: {q} | First answer: {first} | Passage: "{passage}" | Final answer: {final}')
    lines.append("Now the real question:")
    return lines


def _context_lines(contexts: list[dict], max_words_per_context: int | None, numbered: bool,
                   show_titles: bool) -> list[str]:
    """Biến danh sách đoạn văn thành các dòng văn bản, mỗi đoạn một dòng.

    Tham số:
        contexts              : [{"title": ..., "text": ...}, ...] đã cắt còn K đoạn
        max_words_per_context : cắt mỗi đoạn còn tối đa N từ (None = giữ nguyên)
        numbered              : True  -> "[1] Okapi: ..." (bố cục cũ, giữ để tái lập chặng 7)
                                False -> "- Okapi: ..."   (bố cục mới, tránh model chép kiểu "[1] ...")
        show_titles           : False -> bỏ tiêu đề bài, chỉ giữ nội dung. Dùng để kiểm tra giả thuyết
                                "model chép tiêu đề bài không liên quan" ("canine" -> "Shetland Sheepdog")

    Trả về: list chuỗi, mỗi chuỗi là một đoạn đã gộp khoảng trắng.
    """
    lines = []
    for i, c in enumerate(contexts, 1):
        text = " ".join(c["text"].split())       # gộp nhiều khoảng trắng/xuống dòng thành 1 khoảng trắng
        if max_words_per_context:
            text = " ".join(text.split()[:max_words_per_context])
        title = (c.get("title") or "").strip() if show_titles else ""
        marker = f"[{i}]" if numbered else "-"
        lines.append(f"{marker} {title}: {text}" if title else f"{marker} {text}")
    return lines


def build_prompt(question: str, contexts: list[dict] | None = None, max_words_per_context: int | None = None,
                 style: str = "plan", max_contexts: int | None = None, layout: str = "question_first",
                 guard: bool = False, show_titles: bool = True, first_answer: str | None = None,
                 fewshot: bool = False) -> str:
    """Tạo phần CHỮ của prompt. Ảnh được gắn riêng ở vlm.py.

    Tham số:
        question              : câu hỏi OK-VQA
        contexts              : các đoạn Wikipedia, mỗi đoạn {"title": ..., "text": ...}; None/[] = Base 1
        max_words_per_context : cắt mỗi đoạn còn tối đa N từ (None = giữ nguyên).
                                5 đoạn × 200 từ ≈ 1.300 token: trên CPU rất chậm, nên có tùy chọn
                                rút gọn để thử nhanh. Thí nghiệm chính thức giữ nguyên độ dài.
        style                 : "plan" (mặc định, đúng kế hoạch) hoặc "qwen" (xem INSTRUCTIONS).
                                Chỉ áp dụng cho layout="question_first".
        max_contexts          : chỉ dùng K đoạn ĐẦU (đã xếp theo hạng retrieval). None = dùng hết.
                                Chặng 8 thử K = 1, 2, 3, 5: ít đoạn thì ít nhiễu nhưng dễ thiếu đáp án.
        layout                : "question_first" (mặc định, bố cục chặng 5-7) hoặc "context_first"
                                (chặng 8, xem giải thích ở trên)
        guard                 : True -> thêm GUARD_INSTRUCTION (chỉ dùng với layout="context_first")
        show_titles           : False -> bỏ tiêu đề bài khỏi mỗi đoạn
        first_answer          : (layout="anchor") đáp án Base 1 của chính câu này, BẮT BUỘC khi có context
        fewshot               : (layout="anchor") True -> thêm khối ví dụ mẫu FEWSHOT_EXAMPLES ở đầu

    Mặc định của mọi tham số mới giữ prompt Y HỆT chặng 5-7, nên kết quả cũ vẫn tái lập được.

    Đánh số [1], [2]... cho từng đoạn (bố cục cũ): giúp model phân biệt ranh giới các đoạn,
    và sau này phân tích được model dựa vào đoạn nào.
    """
    if style not in INSTRUCTIONS:
        raise ValueError(f"style phải là một trong {list(INSTRUCTIONS)}")
    if layout not in LAYOUTS:
        raise ValueError(f"layout phải là một trong {list(LAYOUTS)}")
    if max_contexts is not None:
        if max_contexts < 1:
            raise ValueError("max_contexts phải >= 1 (muốn không có context thì truyền contexts=None)")
        contexts = (contexts or [])[:max_contexts]

    if layout == "anchor" and contexts:
        if not first_answer or not first_answer.strip():
            raise ValueError("layout='anchor' cần first_answer (đáp án Base 1 của câu này)")
        lines = fewshot_block() if fewshot else []
        lines.append(ANCHOR_HEADER)
        lines.extend(_context_lines(contexts, max_words_per_context, numbered=False, show_titles=show_titles))
        lines.append(f"Question: {question.strip()}")
        lines.append(f"First answer (from the image alone): {first_answer.strip()}")
        lines.append(ANCHOR_RULE)
        lines.append(FINAL_INSTRUCTION)
        return "\n".join(lines)

    if layout in ("context_first", "anchor"):
        # Không có context thì đúng bằng prompt Base 1 kiểu "qwen" (so sánh công bằng)
        lines = []
        if contexts:
            lines.append(CONTEXT_HEADER)
            lines.extend(_context_lines(contexts, max_words_per_context, numbered=False, show_titles=show_titles))
            if guard:
                lines.append(GUARD_INSTRUCTION)
        lines.append(f"Question: {question.strip()}")
        lines.append(FINAL_INSTRUCTION)
        return "\n".join(lines)

    with_ctx, no_ctx = INSTRUCTIONS[style]
    lines = [f"Question: {question.strip()}"]
    if contexts:
        lines.append("Context:")
        lines.extend(_context_lines(contexts, max_words_per_context, numbered=True, show_titles=show_titles))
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
