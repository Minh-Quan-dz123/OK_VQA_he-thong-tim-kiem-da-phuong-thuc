"""
main.py — FastAPI server của Retrieval Service.
==============================================

Vì sao cần server, trong khi try_retrieve.py đã chạy được?
    try_retrieve.py mỗi lần chạy phải NẠP LẠI mọi thứ (BGE-M3, reranker, Java):
    mất 1–2 phút chỉ để hỏi 1 câu. Server nạp MỘT lần lúc khởi động rồi phục
    vụ hàng nghìn câu hỏi, mỗi câu chỉ tốn thời gian tìm kiếm thật sự.
    Giống quán phở: nấu nồi nước dùng một lần buổi sáng, khách đến chỉ việc chần
    bánh; không ai ninh xương lại cho từng bát.

Các module khác (Pipeline, Evaluation) gọi service qua HTTP, đúng kiến trúc
"mỗi thành phần là một server độc lập" trong kế hoạch dự án.

Endpoint:
    GET  /health            : kiểm tra service sống, xem số chunk ở 2 index, reranker đã nạp chưa
    POST /api/v1/retrieve   : truy xuất Top-K đoạn văn
    GET  /docs              : trang thử API ngay trên trình duyệt (FastAPI tự sinh)

Chạy (ở thư mục gốc repo, venv retrieval-service đang bật, Docker đang chạy):
    uvicorn app.main:app --app-dir retrieval-service --port 8002
Không có reranker (khởi động nhanh, ít RAM):
    $env:LOAD_RERANKER="false"; uvicorn app.main:app --app-dir retrieval-service --port 8002
"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from .config import load_settings
from .schemas import RetrieveRequest, RetrieveResponse
from .service import build_service

# Biến "toàn cục" giữ service đã nạp, dùng chung cho mọi request
STATE: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Chạy MỘT lần khi server bật (phần trước yield) và khi tắt (phần sau yield).

    Đây là nơi nạp những thứ nặng: mở Lucene (khởi động Java), kết nối Qdrant,
    nạp reranker (~1GB). Nếu có gì sai (thiếu index, sai cấu hình) thì server
    báo lỗi và KHÔNG bật, thay vì bật lên rồi request nào cũng lỗi.
    """
    settings = load_settings()
    load_reranker = os.getenv("LOAD_RERANKER", "true").lower() != "false"
    STATE["settings"] = settings
    STATE["service"] = build_service(settings, load_reranker=load_reranker)
    print(f"Retrieval Service sẵn sàng | reranker: {'có' if load_reranker else 'KHÔNG'}")
    yield
    STATE.clear()


app = FastAPI(title="OK-VQA Retrieval Service", version="1.0", lifespan=lifespan)


@app.get("/health")
async def health() -> dict:
    """Báo trạng thái service: số tài liệu ở Lucene và Qdrant, reranker đã nạp chưa.

    Pipeline (chặng 7) có thể gọi endpoint này trước để chắc service đã sẵn sàng.
    """
    svc, s = STATE["service"], STATE["settings"]
    return {
        "status": "ok",
        "lucene_docs": svc.sparse.num_docs,
        "qdrant_points": svc.dense.num_points,
        "reranker": None if svc.reranker is None else {"model": s.reranker_model_id, "revision": s.reranker_revision},
        "bm25": {"k1": s.bm25_k1, "b": s.bm25_b},
        "rrf_k": s.rrf_k,
    }


# "async def" (không phải "def") là CỐ Ý:
#   - "def"       : FastAPI chạy hàm trong một luồng phụ (thread pool), mỗi request có thể
#                   là một luồng KHÁC nhau.
#   - "async def" : hàm chạy trên MỘT luồng chính duy nhất.
#   Lucene chạy trong máy ảo Java qua thư viện pyjnius. Gọi Java từ nhiều luồng Python
#   khác nhau dễ gây lỗi khó đoán. Giữ mọi lời gọi trên một luồng là an toàn nhất.
#   Đổi lại, các request được xử lý LẦN LƯỢT, không song song. Với một người dùng
#   (chạy thí nghiệm tuần tự) thì không vấn đề gì.
@app.post("/api/v1/retrieve", response_model=RetrieveResponse)
async def retrieve(req: RetrieveRequest) -> dict:
    """Nhận P_hypo + V_query, trả về Top-K đoạn Wikipedia.

    Pydantic đã kiểm tra kiểu và khoảng giá trị trước khi vào hàm này. Lỗi logic
    còn lại (thiếu vector khi mode=dense...) do service báo bằng ValueError,
    đổi thành HTTP 422 kèm thông báo tiếng Việt cho client.
    """
    try:
        return STATE["service"].retrieve(
            req.hypothetical_document, req.query_vector,
            req.top_k_retrieval, req.top_k_fusion, req.top_k_rerank,
            mode=req.mode, rerank=req.rerank, debug=req.debug,
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
