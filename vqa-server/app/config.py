"""
config.py — Cấu hình VQA Server, đọc từ vqa-server/.env (cùng cách làm với chặng 4).
==================================================================================

Mọi tham số của VLM gom vào một chỗ. Giải thích từng tham số:

| Biến               | Mặc định                      | Ý nghĩa |
|--------------------|-------------------------------|---------|
| VLM_MODEL_ID       | Qwen/Qwen2.5-VL-3B-Instruct   | Model trên HuggingFace |
| VLM_MODEL_REVISION | (bắt buộc pin)                | Commit hash, giống BGE-M3 và reranker |
| VLM_DTYPE          | bfloat16                      | Kiểu số: bf16 tốn 2 byte/tham số (~7,6GB), fp32 tốn 4 byte (~15GB) |
| VLM_DEVICE         | cpu                           | cpu trên laptop, cuda trên Kaggle |
| VLM_MIN_PIXELS     | 50176  (= 64 × 28 × 28)       | Ảnh nhỏ hơn thì phóng lên, ít nhất 64 token hình ảnh |
| VLM_MAX_PIXELS     | 200704 (= 256 × 28 × 28)      | Ảnh lớn hơn thì thu nhỏ, tối đa 256 token hình ảnh |
| VLM_MAX_NEW_TOKENS | 10                            | Sinh tối đa 10 token (đáp án chỉ 1–3 từ) |

Vì sao MIN/MAX_PIXELS là bội số của 28 × 28?
    Mỗi token hình ảnh của Qwen2.5-VL "phủ" một vùng 28×28 pixel (ô 14×14, gộp 2×2).
    Số token = số pixel / (28×28). Đặt MAX_PIXELS = 256 × 784 nghĩa là ảnh được
    thu nhỏ sao cho KHÔNG QUÁ 256 token, tương đương ảnh vuông 448×448.
    Ít token thì nhanh hơn, quan trọng khi chạy CPU.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

SERVICE_DIR = Path(__file__).resolve().parents[1]   # vqa-server/
ROOT = SERVICE_DIR.parent                            # gốc repo
load_dotenv(SERVICE_DIR / ".env")


@dataclass(frozen=True)
class VLMSettings:
    """Cấu hình VLM; frozen=True: tạo xong không sửa được (giống chặng 4)."""

    model_id: str
    revision: str
    dtype: str
    device: str
    min_pixels: int
    max_pixels: int
    max_new_tokens: int


def load_vlm_settings() -> VLMSettings:
    """Đọc .env, điền mặc định cho các biến không bắt buộc."""
    return VLMSettings(
        model_id=os.getenv("VLM_MODEL_ID", "Qwen/Qwen2.5-VL-3B-Instruct"),
        revision=os.getenv("VLM_MODEL_REVISION", "CHANGE_ME"),
        dtype=os.getenv("VLM_DTYPE", "bfloat16"),
        device=os.getenv("VLM_DEVICE", "cpu"),
        min_pixels=int(os.getenv("VLM_MIN_PIXELS", str(64 * 28 * 28))),
        max_pixels=int(os.getenv("VLM_MAX_PIXELS", str(256 * 28 * 28))),
        max_new_tokens=int(os.getenv("VLM_MAX_NEW_TOKENS", "10")),
    )
