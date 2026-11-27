"""
config.py — Cấu hình HyDE Server, đọc từ hyde-server/.env và file meta của chặng 3.
==================================================================================

HyDE dùng HAI model, mỗi model lấy cấu hình từ một nguồn:

| Model     | Vai trò                    | Cấu hình lấy từ                                         |
|-----------|----------------------------|---------------------------------------------------------|
| BGE-M3    | P_hypo -> V_query          | data/indexes/wikipedia_chunks_v1.meta.json (CHẶNG 3)    |
| Qwen2.5-VL| ảnh + câu hỏi -> P_hypo     | hyde-server/.env (cùng model, cùng revision với VQA Server) |

VLMSettings ở đây có ĐÚNG các trường như VLMSettings của vqa-server/app/config.py, vì
app/vlm.py là BẢN SAO của vqa-server/app/vlm.py và cần đúng các trường này.
Khác biệt duy nhất là max_new_tokens: VQA trả lời 1–3 từ (10 token), HyDE viết một đoạn
3–4 câu (160 token).

Vì sao BGE-M3 KHÔNG cấu hình trong .env mà đọc file meta?
    V_query phải nằm CÙNG KHÔNG GIAN với 26.948 vector Wikipedia trong Qdrant. Mọi thông số
    (model, revision, max_length, chuẩn hóa) phải TRÙNG chặng 3. File meta do chính chặng 3
    ghi ra khi build index, nên đọc từ đó là "một nguồn sự thật duy nhất" (giống cách
    Retrieval Service đọc k1, b của BM25 ở chặng 4). Gõ tay vào .env thì sớm muộn sẽ lệch.

.env chỉ quyết định model chạy Ở ĐÂU (cpu / cuda), không quyết định model LÀ GÌ.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

SERVICE_DIR = Path(__file__).resolve().parents[1]   # hyde-server/
ROOT = SERVICE_DIR.parent                            # gốc repo
load_dotenv(SERVICE_DIR / ".env")

DENSE_META = ROOT / "data" / "indexes" / "wikipedia_chunks_v1.meta.json"


@dataclass(frozen=True)
class EmbedSettings:
    """Cấu hình encoder BGE-M3. frozen=True: tạo xong không sửa được."""

    model_id: str
    revision: str
    max_length: int
    dim: int
    device: str        # "cpu" trên laptop, "cuda:1" trên Kaggle (GPU thứ 2, nhường GPU 1 cho VLM)
    batch_size: int


@dataclass(frozen=True)
class VLMSettings:
    """Cấu hình Qwen2.5-VL, cùng các trường với vqa-server/app/config.py (xem chú thích đầu file)."""

    model_id: str
    revision: str
    dtype: str
    device: str
    min_pixels: int
    max_pixels: int
    max_new_tokens: int


def load_vlm_settings() -> VLMSettings:
    """Đọc cấu hình VLM từ hyde-server/.env.

    VLM_MODEL_REVISION phải TRÙNG với vqa-server/.env: cùng một model cho cả HyDE và VQA.
    Số token ảnh giữ như VQA (64–256), để VLM "nhìn" ảnh giống nhau ở cả hai bước.
    """
    return VLMSettings(
        model_id=os.getenv("VLM_MODEL_ID", "Qwen/Qwen2.5-VL-3B-Instruct"),
        revision=os.getenv("VLM_MODEL_REVISION", "CHANGE_ME"),
        dtype=os.getenv("VLM_DTYPE", "bfloat16"),
        device=os.getenv("VLM_DEVICE", "cpu"),
        min_pixels=int(os.getenv("VLM_MIN_PIXELS", str(64 * 28 * 28))),
        max_pixels=int(os.getenv("VLM_MAX_PIXELS", str(256 * 28 * 28))),
        max_new_tokens=int(os.getenv("HYDE_MAX_NEW_TOKENS", "160")),
    )


def load_embed_settings(meta_path: Path | None = None) -> EmbedSettings:
    """Đọc model_id, revision, max_length, dim từ file meta của chặng 3; device từ .env.

    meta_path: để test truyền file meta giả; mặc định là file thật của chặng 3.
    """
    meta_path = meta_path or DENSE_META
    if not meta_path.exists():
        raise SystemExit(f"Không thấy {meta_path}: cần hoàn thành chặng 3 (dense index) trước")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    for key in ("model_id", "revision", "max_length", "dim"):
        if key not in meta:
            raise SystemExit(f"File meta thiếu trường '{key}'")
    return EmbedSettings(
        model_id=meta["model_id"], revision=meta["revision"],
        max_length=int(meta["max_length"]), dim=int(meta["dim"]),
        device=os.getenv("EMBED_DEVICE", "cpu"),
        batch_size=int(os.getenv("EMBED_BATCH_SIZE", "8")),
    )
