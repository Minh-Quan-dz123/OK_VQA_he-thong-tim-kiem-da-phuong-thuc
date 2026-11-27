"""
mock_vlm.py — VLM GIẢ: cùng "chân cắm" với QwenVLM nhưng trả lời tức thì, không cần model.
===========================================================================================

Kế hoạch dự án: "Phần VLM có thể thay bằng mock để những người không có GPU vẫn làm việc được."

Dùng khi nào?
    - Kiểm tra API (đúng định dạng request/response, xử lý lỗi) trong vài giây
    - Chặng 7 (Pipeline): ghép HyDE → Retrieval → VQA chạy thông suốt trước,
      rồi mới thay VLM thật vào
    - Test tự động (tests/test_api.py)

Mock trả lời gì?
    - Có context: trả về TIÊU ĐỀ của đoạn [1] (ví dụ "Okapi"). Nhờ vậy nhìn câu trả lời
      là biết context có đi đúng từ Retrieval qua Pipeline tới VQA hay không.
    - Không có context: trả về "unknown".

Giống ma-nơ-canh trong cửa hàng: không phải người thật, nhưng đúng kích cỡ để thử quần áo
(thử API). Khi cần "người thật" thì thay bằng QwenVLM.
"""
from __future__ import annotations

import re

# Tìm dòng đoạn văn ĐẦU TIÊN trong prompt, lấy phần tiêu đề:
#   bố cục cũ (chặng 5-7) : "[1] Tiêu đề: nội dung..."
#   bố cục mới (chặng 8)  : "- Tiêu đề: nội dung..."
# re.search trả về lần khớp đầu tiên, tức đúng đoạn có hạng retrieval cao nhất.
_FIRST_CONTEXT_TITLE = re.compile(r"^(?:\[1\]|-) ([^:\n]+):", re.MULTILINE)


class MockVLM:
    """Có cùng phương thức generate(image, prompt) và cùng dạng kết quả như QwenVLM."""

    model_id = "mock"
    revision = "mock"

    def generate(self, image, prompt: str) -> dict:
        m = _FIRST_CONTEXT_TITLE.search(prompt)
        return {"raw_output": m.group(1) if m else "unknown",
                "n_input_tokens": len(prompt.split()), "n_image_tokens": None, "seconds": 0.0}
