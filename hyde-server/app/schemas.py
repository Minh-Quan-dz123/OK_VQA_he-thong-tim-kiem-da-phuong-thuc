"""
schemas.py — Định dạng dữ liệu của HyDE API (theo docs/project-plan.md, giai đoạn 1).
====================================================================================

REQUEST: multipart/form-data (giống VQA Server, vì có ảnh):
    image     : file ảnh
    question  : chuỗi câu hỏi

RESPONSE: JSON. Hai trường đầu ĐÚNG TÊN với request của Retrieval Service, nên Pipeline
(chặng 7) chỉ cần chuyển thẳng sang, không phải đổi tên:

    HyDE trả về                    Retrieval Service nhận
    ───────────────                ──────────────────────
    hypothetical_document   ──►   hypothetical_document
    query_vector            ──►   query_vector

Các trường còn lại để kiểm tra và gỡ lỗi (nguyên văn VLM, có phải dùng "phao cứu sinh"
không, thời gian từng bước...).
"""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class HydeResponse(BaseModel):
    hypothetical_document: str = Field(description="P_hypo đã làm sạch: dùng cho BM25 và reranker")
    query_vector: list[float] = Field(description="V_query 1024 chiều (BGE-M3, chuẩn hóa L2): dùng cho Dense")
    raw_output: str = Field(description="Nguyên văn VLM sinh ra, trước khi làm sạch")
    used_fallback: bool = Field(description="True nếu VLM không viết được gì dùng được, P_hypo = câu hỏi gốc")
    n_words: int
    n_image_tokens: Optional[int] = None
    gen_seconds: float = Field(description="Thời gian VLM viết P_hypo")
    embed_seconds: float = Field(description="Thời gian BGE-M3 encode")
    vlm_model: str
    embed_model: str
    mock: bool
