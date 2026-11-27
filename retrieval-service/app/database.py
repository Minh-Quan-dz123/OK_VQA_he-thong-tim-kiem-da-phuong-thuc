"""
database.py — Lấy nội dung chunk từ PostgreSQL theo danh sách chunk_id.
======================================================================

BM25 và Qdrant chỉ trả về SỐ HIỆU (chunk_id). Nội dung thật (text, title, url)
luôn lấy từ PostgreSQL, vì đây là "kho bản gốc" theo hợp đồng chặng 3.

Giống ở thư viện: tra mục lục ra số trang, rồi mới lật tới đúng trang để đọc.
"""
from __future__ import annotations

import psycopg
from psycopg.rows import dict_row

# "= ANY(%s)": so khớp với MỘT TRONG các phần tử của mảng.
# psycopg tự đổi list Python thành mảng PostgreSQL, nên chỉ cần MỘT câu truy vấn
# cho cả 20 chunk, thay vì 20 câu truy vấn riêng lẻ (nhanh hơn nhiều).
FETCH_SQL = """
SELECT c.chunk_id, c.document_id, c.chunk_index, c.text, d.title, d.url
FROM chunks c JOIN documents d USING (document_id)
WHERE c.chunk_id = ANY(%s)
"""


def fetch_chunks(database_url: str, chunk_ids: list[str]) -> dict[str, dict]:
    """Lấy nhiều chunk cùng lúc.

    Tham số:
        database_url : chuỗi kết nối, ví dụ postgresql://okvqa:okvqa_dev@localhost:5433/okvqa
        chunk_ids    : danh sách chunk_id cần lấy

    Trả về: dict chunk_id -> {"chunk_id", "document_id", "chunk_index", "text", "title", "url"}
        Dùng dict (không dùng list) vì PostgreSQL KHÔNG đảm bảo trả về đúng thứ tự
        đã hỏi. Phía gọi tự sắp lại theo thứ hạng của mình.

    Mỗi lần gọi mở một kết nối mới. Kết nối tới PostgreSQL chạy trên cùng máy chỉ
    mất vài mili-giây, nên cách đơn giản này đủ dùng cho service một người dùng.
    """
    if not chunk_ids:
        return {}
    # row_factory=dict_row: mỗi dòng trả về là dict {tên cột: giá trị} thay vì tuple
    with psycopg.connect(database_url, row_factory=dict_row) as conn, conn.cursor() as cur:
        cur.execute(FETCH_SQL, (list(chunk_ids),))
        return {row["chunk_id"]: row for row in cur.fetchall()}
