"""
config.py — Đọc cấu hình của Retrieval Service từ retrieval-service/.env.
=========================================================================

Gom MỌI cấu hình vào một chỗ (một "bảng điều khiển"). Các module khác chỉ nhận
một đối tượng Settings, không tự đọc biến môi trường lung tung. Nhờ vậy:
    - Muốn biết service dùng tham số gì thì chỉ cần đọc file này.
    - Khi test có thể tạo Settings giả, không cần file .env.

Có 2 nguồn cấu hình:
    1. retrieval-service/.env                    : địa chỉ DB, Qdrant, model reranker...
    2. data/indexes/lucene_wikipedia_chunks_v1.meta.json
                                                 : k1, b của BM25, do chặng 3 ghi ra.
       Đọc từ file meta (không gõ lại tay) để BM25 lúc TÌM dùng ĐÚNG tham số
       như lúc BUILD. Giống chìa khóa: dùng đúng chìa đi kèm ổ khóa.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# retrieval-service/app/config.py -> parents[1] = retrieval-service/, .parent nữa = gốc repo
SERVICE_DIR = Path(__file__).resolve().parents[1]
ROOT = SERVICE_DIR.parent
load_dotenv(SERVICE_DIR / ".env")

# Cùng lỗi đã gặp ở chặng 3: import pyserini.search.lucene sẽ kéo theo module OpenAI,
# mà module này đòi API key ngay lúc import. Project không dùng OpenAI nên đặt key giả.
os.environ.setdefault("OPENAI_API_KEY", "not-used-by-this-project")


def _env(name: str, default: str | None = None) -> str:
    """Lấy biến môi trường; thiếu (và không có mặc định) thì dừng với thông báo rõ ràng."""
    value = os.getenv(name, default)
    if value is None or value == "":
        raise SystemExit(f"Thiếu biến môi trường {name} (xem retrieval-service/.env.example)")
    return value


def _path(name: str, default: str) -> Path:
    """Đường dẫn tương đối được tính từ GỐC REPO (giống chặng 3), không tính từ chỗ đang đứng."""
    p = Path(_env(name, default))
    return p if p.is_absolute() else ROOT / p


@dataclass(frozen=True)
class Settings:
    """Toàn bộ cấu hình của service.

    frozen=True: tạo xong thì KHÔNG sửa được nữa (gán lại sẽ báo lỗi).
    Tránh trường hợp module nào đó lỡ tay đổi tham số giữa chừng.
    """

    # --- Kết nối 3 hệ thống lưu trữ của chặng 3 ---
    database_url: str
    qdrant_url: str
    qdrant_api_key: str | None
    qdrant_collection: str
    lucene_index_path: Path

    # --- BM25: đọc từ file meta của chặng 3 ---
    bm25_k1: float
    bm25_b: float

    # --- Reranker (Cross-Encoder) ---
    reranker_model_id: str
    reranker_revision: str
    rerank_max_length: int
    rerank_batch_size: int

    # --- Tham số truy xuất mặc định (request có thể ghi đè) ---
    dim: int = 1024             # số chiều vector BGE-M3
    top_k_retrieval: int = 50   # K1: số kết quả lấy từ MỖI nhánh BM25 / Dense
    top_k_fusion: int = 20      # số ứng viên giữ lại sau RRF để đưa vào reranker
    top_k_rerank: int = 5       # K2: số đoạn trả về cuối cùng
    rrf_k: int = 60             # hằng số k trong công thức RRF


def load_settings() -> Settings:
    """Đọc .env và file meta BM25, trả về một Settings.

    Dừng ngay nếu thiếu file meta: không có thì không biết k1, b, và rất có thể
    chặng 3 chưa build xong BM25.
    """
    lucene_path = _path("LUCENE_INDEX_PATH", "data/indexes/lucene_wikipedia_chunks_v1")
    meta_path = lucene_path.parent / f"{lucene_path.name}.meta.json"
    if not meta_path.exists():
        raise SystemExit(f"Không thấy {meta_path}: hãy build BM25 ở chặng 3 trước (build_sparse_index.py)")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    return Settings(
        database_url=_env("DATABASE_URL"),
        qdrant_url=_env("QDRANT_URL", "http://localhost:6333"),
        qdrant_api_key=os.getenv("QDRANT_API_KEY") or None,
        qdrant_collection=_env("QDRANT_COLLECTION", "wikipedia_chunks_v1"),
        lucene_index_path=lucene_path,
        bm25_k1=float(meta["bm25_k1"]),
        bm25_b=float(meta["bm25_b"]),
        reranker_model_id=_env("RERANKER_MODEL_ID", "BAAI/bge-reranker-base"),
        reranker_revision=_env("RERANKER_MODEL_REVISION"),
        rerank_max_length=int(_env("RERANK_MAX_LENGTH", "512")),
        rerank_batch_size=int(_env("RERANK_BATCH_SIZE", "8")),
    )
