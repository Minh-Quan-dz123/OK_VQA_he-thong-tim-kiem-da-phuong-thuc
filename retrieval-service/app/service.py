"""
service.py — Điều phối toàn bộ quy trình truy xuất (giai đoạn 2 của kế hoạch).
=============================================================================

    P_hypo ──► BM25 (Lucene) ──► Top-K1 ─┐
                                          ├──► RRF ──► Top-20 ──► PostgreSQL ──► Reranker ──► Top-K2
    V_query ─► Dense (Qdrant) ─► Top-K1 ─┘                       (lấy text)    (Cross-Encoder)

Hai "công tắc" giúp chạy được cả 6 thí nghiệm của chặng 7 mà KHÔNG phải viết
code mới:

| Thí nghiệm             | mode     | rerank | Văn bản / vector gửi vào     |
|------------------------|----------|--------|------------------------------|
| Base 2: BM25           | sparse   | False  | câu hỏi Q                    |
| Base 3: Dense          | dense    | False  | vector của Q                 |
| Base 4: Hybrid + RRF   | hybrid   | False  | Q và vector của Q            |
| Advanced 1: HyDE+Hybrid| hybrid   | False  | P_hypo và V_query            |
| Advanced 2: + Reranker | hybrid   | True   | P_hypo và V_query            |
(Base 1 là VLM không dùng truy xuất, không đi qua service này.)

Các thành phần (sparse, dense, reranker, hàm lấy chunk) được TRUYỀN VÀO từ
bên ngoài (dependency injection), không tự tạo bên trong. Nhờ vậy, khi test có
thể thay bằng bản giả mà không cần Docker hay model thật. Giống ổ cắm điện:
thiết bị nào cắm vào cũng chạy, miễn đúng chuẩn chân cắm.
"""
from __future__ import annotations

import time
from typing import Callable

from .fusion import rrf

MODES = ("hybrid", "sparse", "dense")


def passage_text(row: dict) -> str:
    """Văn bản đưa cho reranker: "tiêu đề\\nnội dung", giống common.index_text() ở chặng 3.

    Giữ cùng định dạng với lúc đánh chỉ mục, để reranker cũng biết đoạn văn
    nói về con vật nào, kể cả khi trong nội dung không nhắc tên.
    """
    title = (row.get("title") or "").strip()
    return f"{title}\n{row['text'].strip()}" if title else row["text"].strip()


class RetrievalService:
    """Bộ điều phối. Tạo một lần lúc khởi động, gọi retrieve() cho mỗi câu hỏi."""

    def __init__(self, sparse, dense, reranker, fetch: Callable[[list[str]], dict], rrf_k: int = 60):
        """
        Tham số:
            sparse   : đối tượng có .search(text, k), thường là SparseRetriever
            dense    : đối tượng có .search(vector, k), thường là DenseRetriever
            reranker : đối tượng có .score(query, passages), hoặc None nếu không nạp reranker
            fetch    : hàm nhận list chunk_id, trả về dict chunk_id -> dòng PostgreSQL
            rrf_k    : hằng số k của RRF
        """
        self.sparse, self.dense, self.reranker, self.fetch, self.rrf_k = sparse, dense, reranker, fetch, rrf_k

    def retrieve(
        self,
        text: str | None,
        vector: list[float] | None,
        top_k_retrieval: int = 50,
        top_k_fusion: int = 20,
        top_k_rerank: int = 5,
        mode: str = "hybrid",
        rerank: bool = True,
        debug: bool = False,
    ) -> dict:
        """Chạy cả quy trình cho MỘT truy vấn.

        Tham số:
            text            : P_hypo (hoặc câu hỏi Q); dùng cho BM25 và reranker
            vector          : V_query 1024 chiều; dùng cho Dense
            top_k_retrieval : K1, số kết quả lấy từ mỗi nhánh
            top_k_fusion    : số ứng viên giữ lại sau RRF
            top_k_rerank    : K2, số đoạn trả về
            mode            : "hybrid" | "sparse" | "dense"
            rerank          : True thì chấm lại bằng Cross-Encoder; False thì xếp theo RRF
            debug           : True thì trả thêm kết quả từng nhánh (để phân tích)

        Trả về:
            {"passages": [...], "timings_ms": {...}, "debug": {...} (nếu debug)}

        Lỗi đầu vào (thiếu text/vector, mode sai...) báo bằng ValueError.
        Server sẽ đổi lỗi này thành mã HTTP 422 kèm thông báo.
        """
        # ------------------------------------------------------------------
        # 0. Kiểm tra đầu vào
        # ------------------------------------------------------------------
        if mode not in MODES:
            raise ValueError(f"mode phải là một trong {MODES}")
        use_sparse = mode in ("hybrid", "sparse")
        use_dense = mode in ("hybrid", "dense")
        if (use_sparse or rerank) and not (text and text.strip()):
            raise ValueError("Cần hypothetical_document (văn bản) cho BM25 hoặc reranker")
        if use_dense and vector is None:
            raise ValueError("Cần query_vector cho Dense search")
        if rerank and self.reranker is None:
            raise ValueError("Service đang chạy không có reranker; gửi rerank=false")
        if not (1 <= top_k_rerank <= top_k_fusion <= top_k_retrieval <= 1000):
            raise ValueError("Cần 1 ≤ top_k_rerank ≤ top_k_fusion ≤ top_k_retrieval ≤ 1000")

        timings: dict[str, float] = {}

        def tick(name: str, t0: float) -> None:
            """Ghi thời gian (mili-giây) của một bước, để biết bước nào chậm."""
            timings[name] = round((time.perf_counter() - t0) * 1000, 1)

        # ------------------------------------------------------------------
        # 1. Truy xuất song song hai nhánh (chạy lần lượt, mỗi nhánh rất nhanh)
        # ------------------------------------------------------------------
        sparse_hits: list[tuple[str, float]] = []
        dense_hits: list[tuple[str, float]] = []
        if use_sparse:
            t0 = time.perf_counter()
            sparse_hits = self.sparse.search(text, top_k_retrieval)
            tick("sparse", t0)
        if use_dense:
            t0 = time.perf_counter()
            dense_hits = self.dense.search(vector, top_k_retrieval)
            tick("dense", t0)

        # ------------------------------------------------------------------
        # 2. Hợp nhất bằng RRF và giữ Top-N ứng viên.
        #    Ở chế độ một nhánh, RRF giữ nguyên thứ tự của nhánh đó
        #    (vì 1/(k+r) giảm dần theo r), nên dùng chung một đường code.
        # ------------------------------------------------------------------
        t0 = time.perf_counter()
        fused = rrf(
            {"sparse": [c for c, _ in sparse_hits], "dense": [c for c, _ in dense_hits]},
            k=self.rrf_k,
            top_n=top_k_fusion,
        )
        tick("fusion", t0)

        # ------------------------------------------------------------------
        # 3. Lấy nội dung các ứng viên từ PostgreSQL
        # ------------------------------------------------------------------
        t0 = time.perf_counter()
        rows = self.fetch([f["chunk_id"] for f in fused])
        tick("postgres", t0)
        # Chunk có trong index mà không có trong DB (chỉ xảy ra nếu 3 hệ thống lệch nhau):
        # bỏ qua và ghi lại, không làm sập cả request.
        missing = [f["chunk_id"] for f in fused if f["chunk_id"] not in rows]
        candidates = [f for f in fused if f["chunk_id"] in rows]

        # ------------------------------------------------------------------
        # 4. Reranking (hoặc giữ thứ tự RRF)
        # ------------------------------------------------------------------
        if rerank and candidates:
            t0 = time.perf_counter()
            scores = self.reranker.score(text, [passage_text(rows[f["chunk_id"]]) for f in candidates])
            tick("rerank", t0)
            for f, s in zip(candidates, scores):
                f["rerank_score"] = s
            # Bằng điểm rerank thì ưu tiên đoạn có điểm RRF cao hơn
            candidates.sort(key=lambda f: (-f["rerank_score"], -f["rrf_score"]))

        # ------------------------------------------------------------------
        # 5. Đóng gói Top-K2 theo đúng định dạng API trong kế hoạch,
        #    thêm vài trường (rank, url, chi tiết điểm) để phân tích.
        # ------------------------------------------------------------------
        passages = []
        for rank, f in enumerate(candidates[:top_k_rerank], 1):
            row = rows[f["chunk_id"]]
            passages.append({
                "chunk_id": f["chunk_id"],
                "title": row["title"],
                "text": row["text"],
                "url": row.get("url"),
                "rank": rank,
                # "score" là điểm dùng để XẾP HẠNG cuối cùng: điểm reranker nếu có, không thì điểm RRF
                "score": f.get("rerank_score", f["rrf_score"]),
                "rrf_score": f["rrf_score"],
                "rerank_score": f.get("rerank_score"),
                "sparse_rank": f["ranks"].get("sparse"),
                "dense_rank": f["ranks"].get("dense"),
            })

        result = {"passages": passages, "timings_ms": timings}
        if debug:
            result["debug"] = {
                "mode": mode, "rerank": rerank,
                "sparse": [{"chunk_id": c, "score": s} for c, s in sparse_hits],
                "dense": [{"chunk_id": c, "score": s} for c, s in dense_hits],
                "fused": fused,
                "missing_in_postgres": missing,
            }
        return result


def build_service(settings, load_reranker: bool = True) -> RetrievalService:
    """Tạo service THẬT từ cấu hình: mở Lucene, kết nối Qdrant, nạp reranker.

    load_reranker=False: bỏ qua việc nạp reranker (~1GB RAM), dùng khi chỉ muốn
    thử BM25/Dense/RRF cho nhanh.
    """
    from .database import fetch_chunks
    from .dense import DenseRetriever
    from .sparse import SparseRetriever

    sparse = SparseRetriever(settings.lucene_index_path, settings.bm25_k1, settings.bm25_b)
    dense = DenseRetriever(settings.qdrant_url, settings.qdrant_api_key, settings.qdrant_collection, settings.dim)
    reranker = None
    if load_reranker:
        from .reranker import Reranker

        reranker = Reranker(settings.reranker_model_id, settings.reranker_revision,
                            settings.rerank_max_length, settings.rerank_batch_size)
    # lambda: "đóng gói" database_url vào hàm, để service chỉ cần gọi fetch(ids)
    return RetrievalService(sparse, dense, reranker,
                            fetch=lambda ids: fetch_chunks(settings.database_url, ids),
                            rrf_k=settings.rrf_k)
