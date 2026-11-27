"""
sparse.py — Nhánh Sparse: tìm BM25 trên chỉ mục Lucene của chặng 3.
===================================================================

Đầu vào : một đoạn văn bản (P_hypo do HyDE sinh ra, hoặc câu hỏi gốc ở thí nghiệm Base)
Đầu ra  : danh sách [(chunk_id, điểm BM25), ...] xếp theo điểm giảm dần

Nhắc lại công thức đã học ở chặng 3:

    BM25(d, q) = Σ  IDF(t) · f(t,d)·(k1+1) / ( f(t,d) + k1·(1 − b + b·|d|/avgdl) )
                t∈q

Câu truy vấn được đưa qua CÙNG analyzer như lúc build (chữ thường, bỏ stopword,
Porter stemming), nên "Giraffes" và "giraffe" khớp được với nhau.
"""
from __future__ import annotations

from pathlib import Path

# Lucene giới hạn mỗi truy vấn tối đa 1024 "mệnh đề" (mỗi từ khác nhau là 1 mệnh đề).
# P_hypo thường chỉ 50–200 từ nên không chạm giới hạn. Cắt bớt ở 512 từ để chắc chắn
# không bao giờ lỗi "TooManyClauses" nếu VLM lỡ sinh ra một đoạn rất dài.
MAX_QUERY_WORDS = 512


class SparseRetriever:
    """Bọc LuceneSearcher của Pyserini.

    Tạo MỘT lần khi service khởi động rồi dùng lại cho mọi request, vì mở index
    và khởi động máy ảo Java mất vài giây.
    """

    def __init__(self, index_path: Path, k1: float, b: float):
        """Mở chỉ mục Lucene và đặt tham số BM25.

        k1, b phải TRÙNG với lúc build (đọc từ file meta, xem config.py).
        import pyserini đặt trong hàm vì nó khởi động JVM khá lâu, chỉ chạy khi cần.
        """
        if not Path(index_path).exists():
            raise SystemExit(f"Không thấy chỉ mục Lucene: {index_path}")
        from pyserini.search.lucene import LuceneSearcher

        self.searcher = LuceneSearcher(str(index_path))
        self.searcher.set_bm25(k1, b)
        self.num_docs = self.searcher.num_docs

    def search(self, text: str, k: int) -> list[tuple[str, float]]:
        """Trả về Top-k (chunk_id, điểm BM25).

        Văn bản rỗng thì trả về danh sách rỗng, không gọi Lucene.
        Điểm BM25 KHÔNG có giới hạn trên, chỉ có ý nghĩa khi so trong cùng một
        truy vấn. Vì thế bước RRF chỉ dùng THỨ HẠNG, không dùng điểm này.
        """
        words = text.split()
        if not words:
            return []
        query = " ".join(words[:MAX_QUERY_WORDS])
        hits = self.searcher.search(query, k=k)
        return [(h.docid, float(h.score)) for h in hits]
