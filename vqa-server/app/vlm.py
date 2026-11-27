"""
vlm.py — Nạp Qwen2.5-VL và sinh câu trả lời cho (ảnh, prompt).
==============================================================

Quy trình MỘT câu hỏi (khớp sơ đồ 3 bộ phận ở buổi 1):

    ảnh (PIL) ─┐
               ├─► processor ──► input_ids + pixel_values ──► model.generate ──► token mới ──► decode ──► chuỗi
    prompt  ───┘   (1) chèn token ảnh vào chat template          (2) ViT + LLM       (3) bỏ phần prompt

Các bước trong processor:
    1. apply_chat_template: bọc prompt theo định dạng hội thoại Qwen đã học lúc huấn luyện
           <|im_start|>system ... <|im_end|>
           <|im_start|>user <|vision_start|><|image_pad|>...<|vision_end|>Question: ...<|im_end|>
           <|im_start|>assistant            <- model viết tiếp từ đây
       Thiếu định dạng này, model "Instruct" không nhận ra đâu là câu hỏi, đâu là chỗ cần trả lời.
    2. Thu nhỏ/phóng ảnh theo MIN/MAX_PIXELS, cắt thành ô 14×14, tính số token ảnh,
       rồi nhân bản <|image_pad|> đúng bằng số token đó.

Greedy decoding (do_sample=False): mỗi bước chọn token xác suất cao nhất, nên cùng
đầu vào thì LUÔN ra cùng đáp án, đúng yêu cầu tái lập thí nghiệm.
"""
from __future__ import annotations

import time
from pathlib import Path

from PIL import Image

from .config import VLMSettings


class QwenVLM:
    """Bọc Qwen2.5-VL: nạp một lần, trả lời nhiều lần."""

    def __init__(self, s: VLMSettings):
        """Tải (lần đầu) đúng revision, nạp processor và model.

        Các import nặng (torch, transformers) đặt trong hàm: file vẫn import được
        để đọc/test các phần khác mà không cần cài torch.
        """
        if not s.revision or s.revision == "CHANGE_ME":
            raise SystemExit("Chưa pin VLM_MODEL_REVISION: chạy python vqa-server/tools/pin_vlm.py")
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoProcessor

        try:   # tên lớp chuyên biệt của Qwen2.5-VL
            from transformers import Qwen2_5_VLForConditionalGeneration as ModelClass
        except ImportError:   # bản transformers khác: dùng lớp tổng quát cho model ảnh + chữ
            from transformers import AutoModelForImageTextToText as ModelClass

        self.s = s
        self.torch = torch
        local = snapshot_download(s.model_id, revision=s.revision)

        # Số pixel tối thiểu/tối đa quyết định số token ảnh (xem config.py).
        #
        # Dùng min_pixels/max_pixels: đã KIỂM CHỨNG thực tế trên transformers 5.24.1 (ảnh 640×427
        # ra 247 token, đúng giới hạn 256). Transformers báo FutureWarning "sắp bỏ" và gợi ý dùng
        # size={"shortest_edge", "longest_edge"}, nhưng thử cách đó thì giới hạn bị BỎ QUA (ra 345
        # token, tức ảnh giữ nguyên kích thước gốc). Vì vậy giữ cách cũ và tắt đúng cảnh báo này.
        # Khi nâng cấp transformers: chạy try_vqa.py và kiểm tra số token ảnh ≤ giới hạn.
        import warnings
        warnings.filterwarnings("ignore", message=".*min_pixels.*max_pixels.*", category=FutureWarning)
        self.processor = AutoProcessor.from_pretrained(local, min_pixels=s.min_pixels, max_pixels=s.max_pixels)
        self.max_image_tokens = s.max_pixels // (28 * 28)   # 200704 // 784 = 256
        # getattr(torch, "bfloat16") -> torch.bfloat16 (đổi chuỗi trong .env thành kiểu của torch)
        dtype = getattr(torch, s.dtype)
        if s.device == "auto":
            # device_map="auto": CHIA model ra nhiều GPU (ví dụ 2 GPU T4 trên Kaggle).
            # Chỉ cần khi model quá lớn cho một GPU, ví dụ chạy float32 (~15GB) trên T4 16GB.
            self.model = ModelClass.from_pretrained(local, dtype=dtype, device_map="auto")
        else:
            self.model = ModelClass.from_pretrained(local, dtype=dtype).to(s.device)
        # Thiết bị chứa lớp ĐẦU TIÊN của model: dữ liệu đầu vào phải được đưa tới đây
        self.input_device = self.model.device
        self.model.eval()   # chế độ suy luận: tắt dropout, kết quả ổn định
        self.image_token_id = getattr(self.model.config, "image_token_id", None)

    def generate(self, image: str | Path | Image.Image, prompt: str) -> dict:
        """Trả lời MỘT câu hỏi.

        Tham số:
            image  : đường dẫn file ảnh (try_vqa.py, Kaggle) HOẶC ảnh PIL đã mở sẵn
                     (server: ảnh upload qua HTTP nằm trong bộ nhớ, không có đường dẫn)
            prompt : chuỗi từ prompts.build_prompt()

        Trả về:
            {"raw_output": chuỗi model sinh ra,
             "n_input_tokens": tổng số token đầu vào (ảnh + chữ),
             "n_image_tokens": số token hình ảnh,
             "seconds": thời gian sinh}
        """
        torch = self.torch
        if isinstance(image, (str, Path)):
            image = Image.open(image)
        # convert("RGB"): một số ảnh COCO là ảnh xám (1 kênh), ảnh PNG có thể có kênh trong suốt
        # (4 kênh). Model cần đúng 3 kênh màu.
        image = image.convert("RGB")
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=[image], return_tensors="pt").to(self.input_device)

        # CHỐT CHẶN: số token ảnh phải ≤ giới hạn cấu hình. Nếu processor âm thầm bỏ qua
        # max_pixels (như lần thử size=... trước đây), báo lỗi NGAY thay vì chạy sai mà không ai biết.
        n_img = int((inputs["input_ids"] == self.image_token_id).sum()) if self.image_token_id is not None else None
        if n_img is not None and n_img > self.max_image_tokens:
            raise RuntimeError(f"Ảnh tạo {n_img} token, vượt giới hạn {self.max_image_tokens}: "
                               "processor không áp dụng VLM_MAX_PIXELS, kiểm tra lại cách khai báo trong vlm.py")

        t0 = time.perf_counter()
        # inference_mode: không lưu thông tin để tính đạo hàm (chỉ cần khi huấn luyện),
        # nên tiết kiệm RAM và chạy nhanh hơn
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=self.s.max_new_tokens, do_sample=False)
        seconds = time.perf_counter() - t0

        # out chứa CẢ prompt lẫn phần mới sinh; cắt bỏ phần prompt, chỉ giữ token mới
        n_in = inputs["input_ids"].shape[1]
        new_tokens = out[0, n_in:]
        raw = self.processor.decode(new_tokens, skip_special_tokens=True)
        return {"raw_output": raw, "n_input_tokens": int(n_in), "n_image_tokens": n_img,
                "seconds": round(seconds, 2)}
