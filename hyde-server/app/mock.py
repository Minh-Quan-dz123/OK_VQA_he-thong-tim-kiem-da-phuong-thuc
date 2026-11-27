"""
mock.py — VLM và encoder GIẢ cho HyDE Server: trả lời tức thì, không cần nạp model nào.
=====================================================================================

Cùng ý tưởng với mock_vlm.py của VQA Server (chặng 5, buổi 6): đúng "chân cắm" với bản
thật, dùng để test API và ghép Pipeline ở chặng 7 mà không phải chờ model.

MockHydeVLM: viết một đoạn "giả Wikipedia" chứa lại câu hỏi. Nhìn P_hypo là biết câu hỏi
             có đi đúng đường từ Pipeline tới HyDE hay không.

MockEncoder: tạo vector 1024 chiều TỪ NỘI DUNG văn bản, theo cách XÁC ĐỊNH:
             cùng văn bản thì luôn cùng vector, khác văn bản thì khác vector.
             Vector đã chuẩn hóa L2, nên Retrieval Service chấp nhận như vector thật
             (đúng 1024 số, không NaN, không phải vector 0). Tất nhiên kết quả tìm kiếm
             bằng vector giả là vô nghĩa: mock chỉ để kiểm tra ĐƯỜNG ĐI của dữ liệu.
"""
from __future__ import annotations

import hashlib

import numpy as np


class MockHydeVLM:
    """Có cùng phương thức generate(image, prompt) và dạng kết quả như QwenVLM."""

    def generate(self, image, prompt: str) -> dict:
        # Dòng đầu của prompt HyDE là "Question: ...": lấy lại câu hỏi để đưa vào đoạn giả
        question = prompt.splitlines()[0].removeprefix("Question:").strip()
        text = f"The mock animal is a common species. This paragraph answers: {question}"
        return {"raw_output": text, "n_input_tokens": len(prompt.split()), "n_image_tokens": None, "seconds": 0.0}


class MockEncoder:
    """Có cùng phương thức encode_one(text) như HydeEncoder."""

    def __init__(self, dim: int = 1024):
        self.dim = dim

    def encode_one(self, text: str) -> list[float]:
        # md5 của văn bản -> số nguyên làm "hạt giống" -> bộ sinh số ngẫu nhiên RIÊNG cho văn bản đó.
        # Cùng văn bản thì cùng hạt giống, nên cùng vector (xác định, tái lập được).
        seed = int(hashlib.md5(text.encode("utf-8")).hexdigest()[:8], 16)
        v = np.random.default_rng(seed).standard_normal(self.dim).astype(np.float32)
        return (v / np.linalg.norm(v)).tolist()
