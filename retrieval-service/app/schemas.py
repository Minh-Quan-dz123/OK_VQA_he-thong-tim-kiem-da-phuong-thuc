"""
schemas.py — Định nghĩa "hình dạng" dữ liệu vào/ra của API (theo docs/project-plan.md).
=====================================================================================

Dùng Pydantic: mỗi lớp mô tả một JSON. FastAPI dựa vào các lớp này để:
    1. TỰ KIỂM TRA request: sai kiểu, thiếu trường, giá trị ngoài khoảng thì trả lỗi 422
       kèm thông báo chỉ rõ trường nào sai, code xử lý không phải tự kiểm tra.
    2. TỰ SINH tài liệu API ở trang /docs.

Giống MẪU ĐƠN có ô bắt buộc và quy định định dạng: điền sai thì quầy trả lại
ngay, không chuyển vào trong xử lý.

Request tối thiểu theo kế hoạch dự án:
    {"hypothetical_document": "...", "query_vector": [...1024 số...],
     "top_k_retrieval": 50, "top_k_rerank": 5}
Các trường thêm (top_k_fusion, mode, rerank, debug) đều có giá trị mặc định,
nên client gửi đúng format cũ vẫn chạy bình thường (tương thích ngược).
"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


class RetrieveRequest(BaseModel):
    """Body của POST /api/v1/retrieve."""

    hypothetical_document: Optional[str] = Field(
        None, description="P_hypo do HyDE sinh (hoặc câu hỏi Q ở thí nghiệm Base). Dùng cho BM25 và reranker.")
    query_vector: Optional[list[float]] = Field(
        None, description="V_query 1024 chiều (BGE-M3, chuẩn hóa L2). Dùng cho Dense search.")
    # ge = greater or equal (≥), le = less or equal (≤): FastAPI tự chặn giá trị ngoài khoảng
    top_k_retrieval: int = Field(50, ge=1, le=1000, description="K1: số kết quả lấy từ mỗi nhánh")
    top_k_fusion: int = Field(20, ge=1, le=1000, description="Số ứng viên giữ lại sau RRF")
    top_k_rerank: int = Field(5, ge=1, le=100, description="K2: số đoạn trả về")
    # Literal: chỉ chấp nhận đúng 3 giá trị này, gửi "abc" sẽ bị trả lỗi 422 ngay
    mode: Literal["hybrid", "sparse", "dense"] = "hybrid"
    rerank: bool = True
    debug: bool = Field(False, description="True thì trả thêm kết quả từng nhánh để phân tích")


class Passage(BaseModel):
    """Một đoạn Wikipedia trong kết quả. 4 trường đầu đúng như kế hoạch, các trường sau để phân tích."""

    chunk_id: str
    title: str
    text: str
    score: float
    url: Optional[str] = None
    rank: int
    rrf_score: float
    rerank_score: Optional[float] = None
    sparse_rank: Optional[int] = None
    dense_rank: Optional[int] = None


class RetrieveResponse(BaseModel):
    """Body trả về của POST /api/v1/retrieve."""

    passages: list[Passage]
    timings_ms: dict[str, float]
    debug: Optional[dict] = None
