"""
Đo ĐỘ PHỦ ĐÁP ÁN của corpus (answer coverage).

Câu hỏi được tính là "được phủ" nếu ít nhất 1 đáp án tin cậy của nó
xuất hiện nguyên cụm (whole-word) ở đâu đó trong corpus chunks.
Đây là CẬN TRÊN cho retrieval: corpus không chứa đáp án thì retriever tốt mấy cũng không tìm ra.

Input : data/processed/chunks.jsonl
        data/raw/okvqa/okvqa_animals_{train,val}.json
Output: in tỉ lệ phủ + ghi danh sách đáp án TRAIN bị thiếu
        -> data/processed/missing_answers_train.tsv   (đáp án <TAB> số câu hỏi)
           dùng để bổ sung seed cho collect_wikipedia.py

Quy tắc:
  - Quyết định mở rộng corpus dựa trên số TRAIN.
  - Số VAL chỉ để báo cáo, KHÔNG dùng để chọn bài thêm vào corpus (tránh rò rỉ).

Chạy:
    python data-indexing/src/measure_coverage.py
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

CHUNKS = Path("data/processed/chunks.jsonl")
OKVQA = Path("data/raw/okvqa/okvqa_animals_{split}.json")
MISSING_OUT = Path("data/processed/missing_answers_train.tsv")

ARTICLES = {"a", "an", "the"}


def normalize(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[^\w\s]", " ", s)          # bỏ dấu câu
    words = [w for w in s.split() if w not in ARTICLES]
    return " ".join(words)


def variants(ans: str) -> set[str]:
    """Biến thể số ít / số nhiều đơn giản: dog <-> dogs, fox <-> foxes."""
    v = {ans}
    if ans.endswith("es"):
        v.add(ans[:-2])
    if ans.endswith("s"):
        v.add(ans[:-1])
    else:
        v.update({ans + "s", ans + "es"})
    return {x for x in v if len(x) >= 2}


def reliable_answers(answers: list[str], min_votes: int) -> list[str]:
    """Đáp án có >= min_votes lần xuất hiện (OK-VQA lặp đôi -> 4 = 2 người).
    Nếu không có đáp án nào đạt ngưỡng thì lấy đáp án phổ biến nhất."""
    cnt = Counter(normalize(a) for a in answers)
    cnt.pop("", None)
    if not cnt:
        return []
    good = [a for a, c in cnt.items() if c >= min_votes]
    return good or [cnt.most_common(1)[0][0]]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--min-votes", type=int, default=4)
    p.add_argument("--top-missing", type=int, default=30, help="in ra N đáp án thiếu nhiều nhất")
    args = p.parse_args()

    print("Đọc corpus ...")
    parts, n_chunks = [], 0
    with open(CHUNKS, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                c = json.loads(line)
                parts.append(normalize(c["title"] + " " + c["text"]))
                n_chunks += 1
    corpus = " " + " ".join(parts) + " "     # đệm khoảng trắng để so khớp nguyên từ
    print(f"  {n_chunks:,} chunks, {len(corpus.split()):,} từ\n")

    def covered(ans: str) -> bool:
        return any(f" {v} " in corpus for v in variants(ans))

    for split in ["train", "val"]:
        path = Path(str(OKVQA).format(split=split))
        items = json.loads(path.read_text(encoding="utf-8"))
        hit, missing = 0, Counter()
        for it in items:
            answers = reliable_answers(it["answers"], args.min_votes)
            if not answers:
                continue
            if any(covered(a) for a in answers):
                hit += 1
            else:
                missing[answers[0]] += 1

        rate = 100 * hit / len(items)
        tag = "(dùng để quyết định)" if split == "train" else "(chỉ để báo cáo)"
        print(f"[{split}] độ phủ: {hit}/{len(items)} = {rate:.1f}%  {tag}")

        if split == "train":
            print(f"  Top {args.top_missing} đáp án thiếu (đáp án: số câu hỏi):")
            for ans, n in missing.most_common(args.top_missing):
                print(f"    {ans:<30} {n}")
            MISSING_OUT.parent.mkdir(parents=True, exist_ok=True)
            with open(MISSING_OUT, "w", encoding="utf-8") as f:
                for ans, n in missing.most_common():
                    f.write(f"{ans}\t{n}\n")
            print(f"  -> toàn bộ {len(missing)} đáp án thiếu: {MISSING_OUT}\n")


if __name__ == "__main__":
    main()