"""
dense.py — Nhánh Dense: tìm vector gần nhất trong Qdrant.
========================================================

Đầu vào : V_query, vector 1024 chiều do HyDE tạo từ P_hypo bằng BGE-M3
          (cùng model, cùng revision với lúc encode Wikipedia ở chặng 3)
Đầu ra  : danh sách [(chunk_id, cosine), ...] xếp theo cosine giảm dần

    cos(q, d) = (q · d) / (‖q‖ · ‖d‖)      ∈ [-1, 1], càng gần 1 càng giống nghĩa

Qdrant không so V_query với cả 26.948 vector một. Nó dùng đồ thị HNSW
(Hierarchical Navigable Small World), giống tìm đường bằng các "đường cao tốc"
trước rồi mới rẽ vào "đường nhỏ", nên tìm rất nhanh mà vẫn gần như chính xác.
"""
from __future__ import annotations

import math

from qdrant_client import QdrantClient


class DenseRetriever:
    """Bọc QdrantClient, kiểm tra collection ngay lúc khởi động."""

    def __init__(self, url: str, api_key: str | None, collection: str, dim: int):
        """Kết nối Qdrant và kiểm tra collection có đúng số chiều không.

        Kiểm tra ngay lúc khởi động (không đợi tới request đầu tiên) để phát hiện
        cấu hình sai sớm. Ví dụ quên chạy chặng 3, hoặc collection có số chiều khác.
        """
        self.client = QdrantClient(url=url, api_key=api_key, timeout=30)
        self.collection = collection
        self.dim = dim
        if not self.client.collection_exists(collection):
            raise SystemExit(f"Qdrant chưa có collection {collection}: hãy chạy chặng 3 trước")
        size = self.client.get_collection(collection).config.params.vectors.size
        if size != dim:
            raise SystemExit(f"Collection {collection} có {size} chiều, service cần {dim}")
        self.num_points = self.client.count(collection, exact=True).count

    def check_vector(self, vector: list[float]) -> None:
        """Kiểm tra V_query hợp lệ: đúng 1024 số, không NaN/vô cùng, không phải vector 0.

        Vector 0 không có "hướng", nên cosine không xác định (chia cho 0).
        Báo lỗi sớm với thông báo dễ hiểu, thay vì để Qdrant báo lỗi khó đọc.
        """
        if len(vector) != self.dim:
            raise ValueError(f"query_vector phải có {self.dim} phần tử, nhận được {len(vector)}")
        if not all(math.isfinite(x) for x in vector):
            raise ValueError("query_vector chứa NaN hoặc vô cùng")
        if not any(vector):
            raise ValueError("query_vector toàn số 0")

    def search(self, vector: list[float], k: int) -> list[tuple[str, float]]:
        """Trả về Top-k (chunk_id, cosine).

        with_payload=["chunk_id"]: chỉ lấy trường chunk_id trong payload, đủ để
        tra PostgreSQL, đỡ tốn băng thông. point.score chính là cosine vì
        collection được tạo với distance=Cosine.
        """
        self.check_vector(vector)
        points = self.client.query_points(
            self.collection, query=list(vector), limit=k, with_payload=["chunk_id"]
        ).points
        return [(p.payload["chunk_id"], float(p.score)) for p in points]
