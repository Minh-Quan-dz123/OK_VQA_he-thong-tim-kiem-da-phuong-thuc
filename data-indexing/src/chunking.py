"""
Chia bài thành chunks (cửa sổ trượt theo từ).

Input : data/processed/documents.jsonl
Output: data/processed/chunks.jsonl
        mỗi dòng: chunk_id, document_id, title, chunk_index, text

Mặc định: 200 từ / chunk, overlap 40 từ (bước nhảy 160).
Đoạn cuối quá ngắn (< min-last từ) được gộp vào chunk trước để không sinh chunk vụn.

Lưu ý cho bước lập index: nên ghép "title: text" khi encode / BM25,
vì nhiều chunk ở giữa bài không nhắc lại tên con vật.

Chạy (từ thư mục gốc repo):
    python data-indexing/src/chunking.py
    python data-indexing/src/chunking.py --size 150 --overlap 30   # thử cấu hình khác
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

IN_FILE = Path("data/processed/documents.jsonl")
OUT_FILE = Path("data/processed/chunks.jsonl")


def chunk_words(words: list[str], size: int, overlap: int, min_last: int) -> list[list[str]]:
    if len(words) <= size:
        return [words]
    step = size - overlap
    chunks = []
    for start in range(0, len(words), step):
        piece = words[start:start + size]
        if start + size >= len(words):
            # đoạn cuối: nếu phần MỚI quá ngắn thì nối vào chunk trước
            new_part = len(words) - (start + overlap) if start else len(piece)
            if chunks and new_part < min_last:
                chunks[-1] = words[start - step:]
            else:
                chunks.append(piece)
            break
        chunks.append(piece)
    return chunks


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--size", type=int, default=200)
    p.add_argument("--overlap", type=int, default=40)
    p.add_argument("--min-last", type=int, default=50)
    args = p.parse_args()
    assert 0 <= args.overlap < args.size

    lengths, n_docs = [], 0
    with open(IN_FILE, encoding="utf-8") as fin, open(OUT_FILE, "w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            d = json.loads(line)
            n_docs += 1
            pieces = chunk_words(d["text"].split(), args.size, args.overlap, args.min_last)
            for i, words in enumerate(pieces):
                fout.write(json.dumps({
                    "chunk_id": f"{d['doc_id']}_c{i:03d}",
                    "document_id": d["doc_id"],
                    "title": d["title"],
                    "chunk_index": i,
                    "text": " ".join(words),
                }, ensure_ascii=False) + "\n")
                lengths.append(len(words))

    print(f"{n_docs:,} bài -> {len(lengths):,} chunks")
    if lengths:
        print(f"Số từ / chunk: trung bình {statistics.mean(lengths):.0f}, "
              f"nhỏ nhất {min(lengths)}, lớn nhất {max(lengths)}")
    print(f"-> {OUT_FILE}")


if __name__ == "__main__":
    main()