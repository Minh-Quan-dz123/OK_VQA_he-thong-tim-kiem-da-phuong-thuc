"""
Làm sạch bài Wikipedia.

Input : data/raw/wiki_animals.jsonl          (từ collect_wikipedia.py fetch)
Output: data/processed/documents.jsonl       (mỗi dòng 1 bài đã làm sạch)

Việc làm:
  - bỏ bài bị đánh dấu skipped, bỏ bài trùng (nhiều tiêu đề redirect về cùng 1 bài)
  - cắt các mục không phải tri thức: See also, References, External links, ...
  - bỏ dòng tiêu đề mục (== ... ==), gộp khoảng trắng, bỏ dòng rỗng
  - bỏ bài quá ngắn sau khi làm sạch

Chạy (từ thư mục gốc repo):
    python data-indexing/src/preprocess.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

IN_FILE = Path("data/raw/wiki_animals.jsonl")
OUT_FILE = Path("data/processed/documents.jsonl")

DROP_SECTIONS = {
    "see also", "references", "external links", "further reading", "notes",
    "bibliography", "sources", "citations", "footnotes", "gallery",
    "notes and references", "references and notes", "explanatory notes",
    "works cited", "literature", "cited sources",
}
HEADING = re.compile(r"^(=+)\s*(.*?)\s*\1\s*$")


def clean_text(text: str) -> str:
    out, drop_level = [], None
    for line in text.splitlines():
        m = HEADING.match(line.strip())
        if m:
            level, name = len(m.group(1)), m.group(2).strip().lower()
            if drop_level is not None and level <= drop_level:
                drop_level = None  # hết mục bị bỏ
            if drop_level is None and name in DROP_SECTIONS:
                drop_level = level
            continue  # không giữ dòng tiêu đề mục
        if drop_level is not None:
            continue
        line = re.sub(r"\{\\displaystyle[^}]*\}", " ", line)  # công thức toán sót lại
        line = re.sub(r"\s+", " ", line).strip()
        if line:
            out.append(line)
    return "\n".join(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--min-words", type=int, default=80, help="bỏ bài ngắn hơn N từ sau khi làm sạch")
    args = p.parse_args()

    seen_ids, seen_hash = set(), set()
    stats = {"đọc": 0, "skipped": 0, "trùng": 0, "quá ngắn": 0, "giữ": 0}
    words_before = words_after = 0

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(IN_FILE, encoding="utf-8") as fin, open(OUT_FILE, "w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                stats["dòng hỏng"] = stats.get("dòng hỏng", 0) + 1  # thường là dòng cuối bị cắt dở
                continue
            stats["đọc"] += 1
            if d.get("skipped"):
                stats["skipped"] += 1
                continue
            if d["doc_id"] in seen_ids:
                stats["trùng"] += 1
                continue

            words_before += len(d["text"].split())
            text = clean_text(d["text"])
            h = hashlib.md5(text.encode("utf-8")).hexdigest()
            if h in seen_hash:
                stats["trùng"] += 1
                continue
            n_words = len(text.split())
            if n_words < args.min_words:
                stats["quá ngắn"] += 1
                continue

            seen_ids.add(d["doc_id"])
            seen_hash.add(h)
            words_after += n_words
            stats["giữ"] += 1
            fout.write(json.dumps({
                "doc_id": d["doc_id"],
                "title": d["title"],
                "url": d.get("url", ""),
                "source": d.get("source", ""),
                "domain": "animals",
                "text": text,
            }, ensure_ascii=False) + "\n")

    print(" | ".join(f"{k}: {v}" for k, v in stats.items()))
    if words_before:
        print(f"Số từ: {words_before:,} -> {words_after:,} "
              f"(cắt {100 * (1 - words_after / words_before):.0f}% phần References, See also, ...)")
    print(f"-> {OUT_FILE}")


if __name__ == "__main__":
    main()