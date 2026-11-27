"""
schemas.py — Định dạng dữ liệu của VQA API (theo docs/project-plan.md).
======================================================================

REQUEST: multipart/form-data (KHÔNG phải JSON như Retrieval Service), gồm 3 phần:
    image          : file ảnh (jpg/png...)
    question       : chuỗi câu hỏi
    contexts_json  : (tùy chọn) CHUỖI JSON chứa danh sách đoạn văn, ví dụ
                     '[{"chunk_id": "wiki_en_22709_v1_chunk_0000", "title": "Okapi", "text": "The okapi is..."}]'

Vì sao contexts lại là "chuỗi JSON" nằm trong form?
    Một request multipart giống một PHONG BÌ có nhiều ngăn: ngăn đựng file ảnh, ngăn đựng
    các ô chữ. Mỗi ngăn chữ chỉ chứa được MỘT CHUỖI. Danh sách nhiều đoạn văn có cấu trúc
    nên phải "gói" thành chuỗi JSON để bỏ vừa một ngăn, rồi server "mở gói" ra.

Lớp Context ở đây dùng để KIỂM TRA nội dung sau khi mở gói: mỗi phần tử phải có "text".
Các trường thừa (score, rank... do Retrieval trả về) được BỎ QUA, nên Pipeline có thể
gửi thẳng passages của Retrieval sang mà không phải lọc trường.

RESPONSE: JSON. Trường "answer" đúng kế hoạch; các trường sau để phân tích và gỡ lỗi.
"""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class Context(BaseModel):
    """Một đoạn văn trong contexts_json."""

    model_config = ConfigDict(extra="ignore")   # bỏ qua trường thừa như score, rank, url...
    chunk_id: Optional[str] = None
    title: Optional[str] = None
    text: str = Field(min_length=1)


class VQAResponse(BaseModel):
    answer: str = Field(description="Đáp án ngắn đã lọc (extract_answer), dùng để chấm điểm")
    raw_output: str = Field(description="Nguyên văn VLM sinh ra")
    prompt: str = Field(description="Prompt đã gửi VLM (ghi lại để kiểm tra)")
    n_contexts: int
    n_input_tokens: int
    n_image_tokens: Optional[int] = None
    seconds: float
    model: str
    mock: bool
