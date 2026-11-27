"""
build_sparse_index.py — BƯỚC 07: Build chỉ mục BM25 bằng Pyserini/Lucene.
=========================================================================

Chỉ mục đảo (inverted index) giống MỤC LỤC TỪ KHÓA ở cuối sách giáo khoa:
    "giraffe" -> chunk_0012, chunk_0451, chunk_0890
    "okapi"   -> chunk_0451, chunk_2203
Tìm "giraffe okapi" thì tra mục lục là thấy ngay chunk_0451 chứa cả hai,
không phải đọc lại toàn bộ corpus.

BM25 chấm điểm chunk d với câu truy vấn q:

    score(d, q) = Σ  IDF(t) · f(t,d)·(k1+1) / ( f(t,d) + k1·(1 − b + b·|d|/avgdl) )
                 t∈q

    f(t,d) : số lần từ t xuất hiện trong chunk d
    IDF(t) : từ càng HIẾM trong corpus thì càng quan trọng ("okapi" > "animal")
    k1     : mức "bão hòa"; từ lặp 10 lần không được điểm gấp 10 lần lặp 1 lần
    b      : phạt chunk DÀI hơn độ dài trung bình avgdl

Các bước script làm:
    1. Xuất chunks sang định dạng Pyserini hiểu: {"id": ..., "contents": ...}
    2. Gọi Pyserini (chạy Java/Lucene bên dưới) để build index
    3. Ghi cấu hình ra file .meta.json
    4. Chạy thử vài truy vấn và in kết quả

Cách chạy (ở thư mục gốc repo):
    python data-indexing/src/build_sparse_index.py
    python data-indexing/src/build_sparse_index.py --search-only --query "what do pandas eat"
"""
from __future__ import annotations

import argparse
import json
import shutil        # xóa cả thư mục (index cũ)
import subprocess    # chạy một chương trình con (Pyserini indexer)
import sys           # sys.executable = đường dẫn python của .venv hiện tại
import time

from common import ROOT, check_ids, index_text, iter_chunks, path_env

# Tham số BM25. 0.9 và 0.4 là giá trị mặc định của Pyserini (đã được tinh chỉnh
# trên bộ MS MARCO). Retrieval Service ở chặng 4 PHẢI dùng y hệt hai số này,
# nên chúng được ghi ra file meta.
BM25_K1, BM25_B = 0.9, 0.4

# Truy vấn mẫu để kiểm tra nhanh sau khi build xong
DEFAULT_QUERIES = [
    "closest living relative of the giraffe",
    "how long do elephants live",
    "what do pandas eat",
]


def export_jsonl(input_dir) -> int:
    """Chuyển chunks.jsonl sang định dạng đầu vào của Pyserini.

    Pyserini (JsonCollection) yêu cầu mỗi dòng có ĐÚNG 2 trường:
        {"id": "<docid>", "contents": "<văn bản cần đánh chỉ mục>"}

    Ở đây:
        id       = chunk_id (hợp đồng 00.3: Lucene docid = chunk_id)
        contents = tiêu đề + nội dung (xem common.index_text)

    ensure_ascii=False: giữ nguyên ký tự Unicode (é, ö...) thay vì đổi thành \\u00e9.

    Tham số : input_dir — thư mục chứa file xuất ra (Pyserini đọc cả thư mục)
    Trả về  : số chunk đã xuất
    """
    # parents=True: tạo cả thư mục cha nếu chưa có; exist_ok=True: có rồi thì thôi
    input_dir.mkdir(parents=True, exist_ok=True)
    out = input_dir / "chunks.jsonl"
    n = 0
    with out.open("w", encoding="utf-8") as f:
        for rec in iter_chunks():
            check_ids(rec)
            f.write(json.dumps({"id": rec["chunk_id"], "contents": index_text(rec)}, ensure_ascii=False) + "\n")
            n += 1
    print(f"Đã xuất {n} chunks -> {out}")
    return n


def build(input_dir, index_dir, threads: int) -> None:
    """Gọi Pyserini để build Lucene index.

    Xóa index cũ trước rồi build lại từ đầu. Nhờ vậy index LUÔN khớp đúng
    với file chunks hiện tại, không bao giờ có document trùng.
    Với vài chục nghìn chunk, build lại chỉ mất vài phút nên cách này đáng giá.

    Giải thích các tham số truyền cho Pyserini:
        --collection JsonCollection   : đầu vào là các file JSON {"id","contents"}
        --generator DefaultLucene...  : cách biến mỗi dòng JSON thành 1 Lucene document
        --threads                     : số luồng CPU dùng song song
        --storePositions              : lưu VỊ TRÍ từ trong chunk (cần cho tìm theo cụm từ)
        --storeDocvectors             : lưu vector từ của từng doc (cần cho mở rộng truy vấn RM3)
        --storeRaw                    : lưu nguyên văn JSON (để in kết quả, debug)

    Vì sao gọi qua subprocess mà không import thẳng?
        Đây là cách chạy chính thức của Pyserini: "python -m pyserini.index.lucene".
        sys.executable đảm bảo dùng đúng python của .venv, không lạc sang python hệ thống.
        Truyền dạng LIST (không ghép thành 1 chuỗi) nên đường dẫn có dấu cách
        hay tiếng Việt ("Truy vấn dữ liệu") vẫn chạy đúng.
    """
    if index_dir.exists():
        shutil.rmtree(index_dir)
    cmd = [
        sys.executable, "-m", "pyserini.index.lucene",
        "--collection", "JsonCollection",
        "--input", str(input_dir),
        "--index", str(index_dir),
        "--generator", "DefaultLuceneDocumentGenerator",
        "--threads", str(threads),
        "--storePositions", "--storeDocvectors", "--storeRaw",
    ]
    print(" ".join(cmd))
    # check=True: nếu Pyserini thất bại (mã thoát khác 0) thì Python báo lỗi ngay
    subprocess.run(cmd, check=True)


def search(index_dir, queries, k: int = 5) -> None:
    """Chạy thử truy vấn BM25 và in Top-k kết quả để kiểm tra bằng mắt.

    Đây là bản thu nhỏ của "Sparse Retrieval" mà Retrieval Service làm ở chặng 4.

    Mỗi kết quả (hit) có:
        h.docid : chunk_id
        h.score : điểm BM25 (không có giới hạn trên; chỉ dùng để so sánh trong cùng 1 truy vấn)

    import pyserini đặt BÊN TRONG hàm (không đặt đầu file): pyserini khởi động
    máy ảo Java khá lâu, chỉ nạp khi thực sự cần.
    """
    from pyserini.search.lucene import LuceneSearcher

    s = LuceneSearcher(str(index_dir))
    s.set_bm25(BM25_K1, BM25_B)
    print(f"\nIndex có {s.num_docs} documents")
    for q in queries:
        print(f"\nQ: {q}")
        # enumerate(..., 1): đánh số thứ hạng bắt đầu từ 1
        for rank, h in enumerate(s.search(q, k=k), 1):
            # .raw() trả về JSON gốc đã lưu nhờ --storeRaw
            raw = s.doc(h.docid).raw()
            try:
                contents = json.loads(raw)["contents"]
            except (ValueError, KeyError, TypeError):
                contents = raw or ""
            # chr(10) là ký tự xuống dòng; thay bằng " / " để in gọn trên 1 dòng
            print(f"  {rank}. {h.docid}  score={h.score:.2f}  | {contents[:90].replace(chr(10), ' / ')}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Build BM25 index bằng Pyserini")
    ap.add_argument("--threads", type=int, default=2, help="số luồng CPU khi build (mặc định 2)")
    ap.add_argument("--search-only", action="store_true", help="bỏ qua build, chỉ chạy truy vấn thử")
    ap.add_argument("--query", action="append", help="truy vấn thử; có thể ghi nhiều lần --query")
    args = ap.parse_args()

    index_dir = path_env("LUCENE_INDEX_PATH", "data/indexes/lucene_wikipedia_chunks_v1")

    if not args.search_only:
        # Thư mục tạm chứa file đầu vào cho Pyserini (dấu _ ở đầu: file trung gian)
        input_dir = ROOT / "data" / "indexes" / "_bm25_input_v1"
        n = export_jsonl(input_dir)
        build(input_dir, index_dir, args.threads)

        # Ghi lại cấu hình index. Giống tem bảo hành dán lên máy: sau này nhìn
        # vào là biết index được build thế nào, Retrieval Service phải dùng tham số gì.
        meta = {
            "index_path": str(index_dir.relative_to(ROOT)) if index_dir.is_relative_to(ROOT) else str(index_dir),
            "docid": "chunk_id", "contents": "title + '\\n' + text",
            "analyzer": "Pyserini default (English, Porter stemmer, stopwords)",
            "bm25_k1": BM25_K1, "bm25_b": BM25_B, "num_chunks": n,
            "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        # Đặt file meta CẠNH thư mục index, không đặt bên trong (tránh lẫn với file của Lucene)
        meta_path = index_dir.parent / "lucene_wikipedia_chunks_v1.meta.json"
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Ghi cấu hình index -> {meta_path}")

    search(index_dir, args.query or DEFAULT_QUERIES)