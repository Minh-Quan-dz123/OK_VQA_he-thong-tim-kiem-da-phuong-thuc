"""
mock.py — Model GIẢ cho GPU backend: chạy trên laptop không GPU, để thử giao diện và để test.
==========================================================================================

Có đủ các hàm mà engine.DemoEngine gọi (generate, generate_candidates, score_candidates,
encode_one), trả về kết quả cố định theo nội dung đầu vào (chạy lại ra y hệt). Đáp án KHÔNG có
ý nghĩa: chỉ để kiểm tra đường ống (giao diện -> backend -> retrieval -> backend -> giao diện)
nối đúng với nhau trước khi tốn giờ GPU trên Kaggle.

Giống buổi tổng duyệt sân khấu với diễn viên đóng thế: kiểm tra đèn, âm thanh, lối ra vào,
chưa phải buổi diễn thật.
"""
from __future__ import annotations

import hashlib
import math

# Từ khóa trong câu hỏi -> các đáp án "giả" (để giao diện trông hợp lý khi tổng duyệt)
_ANSWERS = {
    "bird": ["sparrow", "robin", "finch", "cardinal", "pigeon"],
    "dog": ["labrador", "golden retriever", "beagle", "poodle", "husky"],
    "cat": ["tabby", "siamese", "persian", "calico", "kitten"],
    "elephant": ["trunk", "ivory", "africa", "memory", "tusk"],
    "horse": ["hay", "racing", "saddle", "pony", "stallion"],
}
_DEFAULT = ["dog", "cat", "bird", "horse", "cow"]


def _h(*parts: str) -> int:
    """Số nguyên cố định từ chuỗi đầu vào (thay cho "ngẫu nhiên" nhưng lặp lại được)."""
    return int(hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:12], 16)


def _pool(prompt: str) -> list[str]:
    """Danh sách đáp án giả hợp với câu hỏi nằm trong prompt."""
    low = prompt.lower()
    for key, answers in _ANSWERS.items():
        if key in low:
            return answers
    return _DEFAULT


class MockVLM:
    """Thay cho QwenVLM 7B (và 3B khi viết P_hypo)."""

    model_id = "mock"

    def generate(self, image, prompt: str) -> dict:
        """Trả lời giả. Prompt HyDE (có cụm "encyclopedia-style paragraph") thì trả một đoạn văn."""
        pool = _pool(prompt)
        if "encyclopedia-style paragraph" in prompt.lower():
            raw = (f"The {pool[0]} is a common animal. It is known for {pool[1]} and {pool[2]}. "
                   f"Many people keep the {pool[0]} near their homes and farms.")
        else:
            raw = pool[_h(prompt) % len(pool)]
        return {"raw_output": raw, "n_input_tokens": 300, "n_image_tokens": 240, "seconds": 0.01}

    def generate_candidates(self, image, prompt: str, n: int = 5) -> list[str]:
        """n đáp án đầu của danh sách giả."""
        return _pool(prompt)[:n]

    def score_candidates(self, image, prompt: str, candidates: list[str], case_insensitive: bool = False,
                         batch_size: int = 8) -> list[dict]:
        """Log-xác-suất giả trong khoảng (−6, 0), phụ thuộc cả prompt lẫn ứng viên."""
        out = []
        for c in candidates:
            s = -6.0 * ((_h(prompt, c.lower()) % 1000) / 1000.0)
            n_tok = max(1, len(c.split()) + 1)
            out.append({"answer": c, "logprob_sum": round(s, 5), "logprob_mean": round(s / n_tok, 5),
                        "n_tokens": n_tok, "variant": c})
        return out


class MockEncoder:
    """Thay cho BGE-M3: vector 1024 chiều đã chuẩn hóa L2, cố định theo văn bản."""

    dim = 1024

    def encode_one(self, text: str) -> list[float]:
        """Vector giả có độ dài 1 (Qdrant dùng cosine nên vẫn tìm được, chỉ là kết quả vô nghĩa)."""
        seed = _h(text)
        vec = [math.sin(seed % 9973 + i * 0.37) for i in range(self.dim)]
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]
