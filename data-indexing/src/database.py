"""
database.py — BƯỚC 06: Nạp documents và chunks vào PostgreSQL.
==============================================================

PostgreSQL là KHO LƯU BẢN GỐC. Lucene và Qdrant chỉ trả về chunk_id,
còn nội dung đầy đủ (text, title, url) luôn được lấy từ đây.

Hai bảng:
    documents : 1 dòng = 1 bài Wikipedia   (document_id, title, url, ...)
    chunks    : 1 dòng = 1 đoạn ~200 từ    (chunk_id, document_id, text, ...)
    Quan hệ   : 1 document có nhiều chunks (một-nhiều)

    documents                         chunks
    ┌──────────────────┐              ┌──────────────────────────────────┐
    │ wiki_en_83244843 │◄─────────────│ wiki_en_83244843_v1_chunk_0000   │
    │ "1978 Algonquin" │◄─────────────│ wiki_en_83244843_v1_chunk_0001   │
    └──────────────────┘              └──────────────────────────────────┘

Cách chạy (ở thư mục gốc repo, đã bật Docker):
    python data-indexing/src/database.py
        -> tạo bảng (nếu chưa có) và nạp dữ liệu; chạy lại nhiều lần KHÔNG bị nhân đôi
    python data-indexing/src/database.py --lookup wiki_en_83244843_v1_chunk_0000
        -> in nội dung 1 chunk để kiểm tra
"""
from __future__ import annotations

import argparse   # đọc tham số dòng lệnh như --lookup

import psycopg    # thư viện kết nối PostgreSQL (psycopg phiên bản 3)

from common import CORPUS_VERSION, check_ids, env, iter_chunks

# ---------------------------------------------------------------------------
# SQL tạo bảng
# ---------------------------------------------------------------------------
# "IF NOT EXISTS": bảng có rồi thì bỏ qua, không báo lỗi -> chạy lại thoải mái.
#
# Giải thích các ràng buộc (constraint), coi như "luật của kho":
#   PRIMARY KEY            : khóa chính, không được trùng, không được rỗng
#   NOT NULL               : bắt buộc phải có giá trị
#   REFERENCES documents   : khóa ngoại; chunk phải thuộc một document CÓ THẬT
#   ON DELETE CASCADE      : xóa document thì tự xóa luôn các chunk của nó
#   CHECK (chunk_index>=0) : chặn số âm
#   CHECK (length(text)>0) : chặn chunk rỗng
#   UNIQUE (document_id, chunk_index, corpus_version)
#                          : trong cùng một bài và cùng phiên bản, không có
#                            2 chunk cùng số thứ tự
#   INDEX idx_chunks_document : giống mục lục, giúp lấy "mọi chunk của bài X" nhanh hơn
SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    document_id  TEXT PRIMARY KEY,
    title        TEXT NOT NULL,
    source       TEXT NOT NULL DEFAULT 'wikipedia',
    url          TEXT,
    domain       TEXT NOT NULL DEFAULT 'animals',
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id        TEXT PRIMARY KEY,
    document_id     TEXT NOT NULL REFERENCES documents(document_id) ON DELETE CASCADE,
    chunk_index     INTEGER NOT NULL CHECK (chunk_index >= 0),
    text            TEXT NOT NULL CHECK (length(text) > 0),
    n_words         INTEGER,
    corpus_version  TEXT NOT NULL DEFAULT 'v1',
    UNIQUE (document_id, chunk_index, corpus_version)
);
CREATE INDEX IF NOT EXISTS idx_chunks_document ON chunks(document_id);
"""

# ---------------------------------------------------------------------------
# SQL "UPSERT" = UPDATE + INSERT
# ---------------------------------------------------------------------------
# INSERT ... ON CONFLICT (khóa) DO UPDATE:
#   - Chưa có dòng mang khóa này -> thêm mới
#   - Có rồi -> cập nhật lại các cột (EXCLUDED = dòng mới định chèn vào)
# Đây là lý do chạy lại script KHÔNG sinh dòng trùng.
#
# %s là chỗ trống để psycopg điền giá trị vào. KHÔNG tự ghép chuỗi bằng f-string,
# vì title chứa dấu ' (ví dụ "Darwin's finches") sẽ làm hỏng câu SQL.
# Đó cũng chính là lỗ hổng SQL injection.
UPSERT_DOC = """
INSERT INTO documents (document_id, title, source, url, domain)
VALUES (%s, %s, %s, %s, %s)
ON CONFLICT (document_id) DO UPDATE
SET title = EXCLUDED.title, source = EXCLUDED.source, url = EXCLUDED.url, domain = EXCLUDED.domain
"""

UPSERT_CHUNK = """
INSERT INTO chunks (chunk_id, document_id, chunk_index, text, n_words, corpus_version)
VALUES (%s, %s, %s, %s, %s, %s)
ON CONFLICT (chunk_id) DO UPDATE
SET text = EXCLUDED.text, n_words = EXCLUDED.n_words
"""


def connect() -> psycopg.Connection:
    """Mở kết nối tới PostgreSQL bằng DATABASE_URL trong .env.

    DATABASE_URL có dạng:
        postgresql://okvqa:okvqa_dev@localhost:5432/okvqa
                     user  password   máy      cổng  tên database

    Dùng với "with":  with connect() as conn: ...
        - Ra khỏi khối with mà không lỗi -> tự COMMIT (lưu thay đổi)
        - Có lỗi giữa chừng              -> tự ROLLBACK (hủy hết, DB không bị dở dang)
    Giống chuyển khoản ngân hàng: hoặc thành công trọn vẹn, hoặc như chưa từng làm.
    """
    return psycopg.connect(env("DATABASE_URL"))


def load() -> None:
    """Đọc chunks.jsonl, kiểm tra dữ liệu, rồi nạp vào 2 bảng.

    Gồm 2 pha:

    PHA 1 — Đọc và kiểm tra (chưa đụng tới database):
        - check_ids: ID đúng quy ước, khớp nhau
        - Không có chunk_id trùng trong file
        - Không có chunk rỗng
        - Gom documents: mỗi document_id chỉ lấy 1 lần (từ chunk đầu tiên gặp)
        Có lỗi thì dừng NGAY, chưa ghi gì vào DB. Dữ liệu bẩn không lọt vào kho.

    PHA 2 — Ghi vào DB trong MỘT giao dịch (transaction):
        - Tạo bảng (nếu chưa có)
        - Upsert documents TRƯỚC, chunks SAU. Thứ tự này bắt buộc, vì chunk
          tham chiếu document (khóa ngoại); chèn chunk trước sẽ bị từ chối.
        - Đếm lại số dòng để so với file

    Vì sao gom hết vào RAM rồi mới ghi?
        50.000 chunks × ~1,5KB ≈ 75MB RAM, laptop dư sức. Đổi lại được
        kiểm tra TOÀN BỘ file trước khi ghi.
    """
    docs: dict[str, tuple] = {}    # document_id -> bộ giá trị để chèn bảng documents
    rows: list[tuple] = []         # danh sách bộ giá trị để chèn bảng chunks
    seen: set[str] = set()         # các chunk_id đã gặp, để phát hiện trùng

    # ---------- PHA 1 ----------
    for rec in iter_chunks():
        check_ids(rec)
        cid, did = rec["chunk_id"], rec["document_id"]
        if cid in seen:
            raise ValueError(f"chunk_id trùng trong file: {cid}")
        seen.add(cid)
        if not rec["text"].strip():
            raise ValueError(f"chunk rỗng: {cid}")

        # setdefault: document_id đã có trong dict thì bỏ qua, chưa có thì thêm.
        # Thứ tự trong tuple phải khớp thứ tự cột trong UPSERT_DOC.
        docs.setdefault(did, (did, rec["title"], rec["source"], rec["url"], rec["domain"]))
        # n_words: số từ (đếm theo dấu cách), lưu để thống kê độ dài chunk sau này
        rows.append((cid, did, int(rec["chunk_index"]), rec["text"], len(rec["text"].split()), CORPUS_VERSION))

    print(f"Đọc từ file: {len(docs)} documents, {len(rows)} chunks")

    # ---------- PHA 2 ----------
    # conn.cursor(): "con trỏ" dùng để gửi lệnh SQL và đọc kết quả
    with connect() as conn, conn.cursor() as cur:
        cur.execute(SCHEMA)
        # executemany: chạy cùng một câu SQL cho nhiều bộ giá trị.
        # psycopg 3 gửi theo kiểu "pipeline" nên nhanh hơn nhiều so với lặp execute.
        cur.executemany(UPSERT_DOC, list(docs.values()))
        cur.executemany(UPSERT_CHUNK, rows)

        cur.execute("SELECT count(*) FROM documents")
        n_docs = cur.fetchone()[0]            # fetchone() trả về 1 dòng dạng tuple, lấy cột đầu
        cur.execute("SELECT count(*) FROM chunks WHERE corpus_version = %s", (CORPUS_VERSION,))
        n_chunks = cur.fetchone()[0]

    print(f"Trong PostgreSQL: {n_docs} documents, {n_chunks} chunks ({CORPUS_VERSION})")
    # DB nhiều hơn file: lần trước nạp một file khác/lớn hơn, nên còn chunk cũ.
    # Không tự xóa (tránh mất dữ liệu ngoài ý muốn), chỉ cảnh báo.
    if n_chunks != len(rows):
        print("CẢNH BÁO: DB có chunk không còn trong file (dữ liệu cũ). Xem validate_indexes.py.")


def lookup(chunk_id: str) -> None:
    """In nội dung một chunk theo chunk_id, để kiểm tra bằng mắt.

    Đây chính là việc Retrieval Service sẽ làm ở chặng 4:
    nhận chunk_id từ BM25/Qdrant, sang PostgreSQL lấy text, title, url.

    JOIN ... USING (document_id): ghép dòng ở bảng chunks với dòng ở bảng
    documents có cùng document_id, để lấy được title và url.
    """
    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            """SELECT c.chunk_id, d.title, d.url, c.chunk_index, c.text
               FROM chunks c JOIN documents d USING (document_id) WHERE c.chunk_id = %s""",
            (chunk_id,),   # dấu phẩy để Python hiểu đây là tuple 1 phần tử
        )
        row = cur.fetchone()   # không tìm thấy thì trả về None
    if row is None:
        print("Không tìm thấy", chunk_id)
        return
    cid, title, url, idx, text = row
    print(f"{cid} | {title} | chunk {idx}\n{url}\n---\n{text[:600]}")


# Khối này chỉ chạy khi gọi TRỰC TIẾP "python database.py",
# không chạy khi file khác import database (validate_indexes.py có import connect).
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Nạp chunks vào PostgreSQL")
    ap.add_argument("--lookup", help="in nội dung 1 chunk theo chunk_id")
    args = ap.parse_args()
    if args.lookup:
        lookup(args.lookup)
    else:
        load()