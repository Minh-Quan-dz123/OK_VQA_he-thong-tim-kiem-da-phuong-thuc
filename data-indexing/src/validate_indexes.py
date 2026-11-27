"""
validate_indexes.py — BƯỚC 09: Kiểm kê, đối chiếu PostgreSQL ↔ Lucene ↔ Qdrant.
================================================================================

Giống KIỂM KÊ KHO cuối ngày: sổ sách (PostgreSQL), mục lục (Lucene) và thủ thư
(Qdrant) có cùng nói về một bộ trang sách không?

Gọi P, L, Q là tập chunk_id trong PostgreSQL, Lucene, Qdrant. Điều kiện đạt:

    P = L = Q      (không thiếu, không thừa ở nơi nào)

Các lỗi có thể gặp và hậu quả:

| Lỗi                         | Hậu quả ở chặng 4                                  |
|-----------------------------|----------------------------------------------------|
| Có trong Q nhưng không có P | Dense tìm ra chunk nhưng lấy text bị lỗi/rỗng      |
| Có trong P nhưng không có Q | Chunk đó KHÔNG BAO GIỜ được Dense tìm thấy         |
| UUID không khớp chunk_id    | Tính lại UUID từ chunk_id sẽ trỏ nhầm điểm         |
| Vector sai chiều / chứa NaN | Cosine vô nghĩa, kết quả Dense rác                 |

Cách chạy (ở thư mục gốc repo):
    python data-indexing/src/validate_indexes.py
Kết quả: in ra màn hình và ghi vào data/indexes/validation_report_v1.json
Mã thoát 0 = đạt, 1 = có lỗi (sau này dùng được trong script tự động / CI).
"""
from __future__ import annotations

import json
import random
import sys
import time

import numpy as np

from build_dense_index import client
from common import CORPUS_VERSION, DENSE_DIM, ROOT, chunk_uuid, env, path_env
from database import connect


def main() -> int:
    """Chạy toàn bộ kiểm tra. Trả về 0 nếu đạt, 1 nếu có lỗi.

    errors : danh sách mô tả lỗi (rỗng = đạt)
    report : dict chứa mọi con số, ghi ra file JSON làm minh chứng BƯỚC 09
    """
    errors, report = [], {"checked_at": time.strftime("%Y-%m-%d %H:%M:%S")}

    # =====================================================================
    # 1. PostgreSQL — "sổ sách gốc"
    # =====================================================================
    with connect() as conn, conn.cursor() as cur:
        # Tập P: mọi chunk_id thuộc corpus v1
        cur.execute("SELECT chunk_id FROM chunks WHERE corpus_version = %s", (CORPUS_VERSION,))
        pg_ids = {r[0] for r in cur.fetchall()}      # set comprehension: lấy cột đầu mỗi dòng

        # Chunk chỉ toàn dấu cách (CHECK length>0 không chặn được "   ")
        cur.execute("SELECT count(*) FROM chunks WHERE length(trim(text)) = 0")
        empty = cur.fetchone()[0]

        # Document "mồ côi": có bài nhưng không có chunk nào.
        # NOT EXISTS (...) = "không tồn tại dòng nào thỏa điều kiện trong ngoặc"
        cur.execute("""SELECT count(*) FROM documents d
                       WHERE NOT EXISTS (SELECT 1 FROM chunks c WHERE c.document_id = d.document_id)""")
        docs_no_chunk = cur.fetchone()[0]

        cur.execute("SELECT count(*) FROM documents WHERE title IS NULL OR title = ''")
        no_title = cur.fetchone()[0]

    report["postgres"] = {"chunks": len(pg_ids), "empty_chunks": empty,
                          "documents_without_chunks": docs_no_chunk, "documents_without_title": no_title}
    if empty or no_title:
        errors.append("PostgreSQL có chunk rỗng hoặc document thiếu title")
    # Document mồ côi chỉ ghi vào báo cáo, không tính là lỗi (không làm hỏng việc tìm kiếm)

    # =====================================================================
    # 2. Lucene — "mục lục từ khóa"
    # =====================================================================
    from pyserini.search.lucene import LuceneSearcher

    s = LuceneSearcher(str(path_env("LUCENE_INDEX_PATH", "data/indexes/lucene_wikipedia_chunks_v1")))
    # s.doc(id) trả về None nếu Lucene không có document mang id này.
    # Kiểm tra TOÀN BỘ chunk_id của PostgreSQL (50.000 lần tra mất vài giây).
    missing_lucene = [cid for cid in pg_ids if s.doc(cid) is None]
    report["lucene"] = {"num_docs": s.num_docs, "pg_ids_missing_in_lucene": len(missing_lucene)}
    # Không thiếu chunk nào VÀ tổng số bằng nhau => L = P
    if s.num_docs != len(pg_ids) or missing_lucene:
        errors.append(f"Lucene lệch PostgreSQL: {s.num_docs} vs {len(pg_ids)}, thiếu {len(missing_lucene)}")

    # =====================================================================
    # 3. Qdrant — "thủ thư hiểu ý"
    # =====================================================================
    qc, name = client(), env("QDRANT_COLLECTION", "wikipedia_chunks_v1")

    # 3a. Lật hết các điểm, lấy chunk_id trong payload, đồng thời kiểm tra
    #     point ID có đúng bằng UUIDv5 tính lại từ chunk_id không
    q_ids, bad_uuid, offset = set(), 0, None
    while True:
        pts, offset = qc.scroll(name, limit=2000, offset=offset, with_payload=["chunk_id"], with_vectors=False)
        for p in pts:
            cid = p.payload.get("chunk_id")
            q_ids.add(cid)
            bad_uuid += str(p.id) != chunk_uuid(cid)   # True cộng vào int = +1
        if offset is None:
            break

    # 3b. Lấy NGẪU NHIÊN 20 điểm kèm vector để kiểm tra chất lượng.
    #     Không kiểm tra hết vì kéo 50.000 × 4KB = 200MB vector về là thừa;
    #     lỗi encode (nếu có) thường lặp lại có hệ thống nên mẫu 20 là đủ phát hiện.
    sample = random.sample(sorted(q_ids), min(20, len(q_ids)))
    vecs = qc.retrieve(name, ids=[chunk_uuid(c) for c in sample], with_vectors=True)
    # Vector hỏng nếu: sai số chiều, HOẶC chứa NaN/vô cùng, HOẶC độ dài lệch khỏi 1
    bad_vec = sum(1 for p in vecs if len(p.vector) != DENSE_DIM
                  or not np.isfinite(p.vector).all() or abs(np.linalg.norm(p.vector) - 1) > 1e-3)

    report["qdrant"] = {"points": len(q_ids),
                        "in_pg_not_qdrant": len(pg_ids - q_ids),   # phép trừ tập hợp: P \ Q
                        "in_qdrant_not_pg": len(q_ids - pg_ids),   # Q \ P
                        "wrong_point_uuid": bad_uuid,
                        "bad_vectors_in_sample": bad_vec, "sample_size": len(sample)}
    if pg_ids != q_ids or bad_uuid or bad_vec:
        errors.append("Qdrant lệch PostgreSQL hoặc có vector/UUID sai")

    # =====================================================================
    # 4. Ghi báo cáo
    # =====================================================================
    report["errors"] = errors
    out = ROOT / "data" / "indexes" / "validation_report_v1.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print("\nOK — 3 hệ thống khớp nhau" if not errors else "\nCÓ LỖI, xem ở trên")
    return 1 if errors else 0


if __name__ == "__main__":
    # sys.exit(mã): kết thúc chương trình với mã thoát 0 (đạt) hoặc 1 (lỗi)
    sys.exit(main())