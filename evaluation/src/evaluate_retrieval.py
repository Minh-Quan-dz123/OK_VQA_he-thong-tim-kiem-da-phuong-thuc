"""
evaluate_retrieval.py — Chấm một lần chạy RETRIEVAL bằng Answer-Containment@K và MRR.
====================================================================================

Đầu vào (--run): file JSONL, mỗi dòng là kết quả truy xuất của MỘT câu hỏi:
    {"question_id": 949225, "passages": [{"chunk_id": "...", "title": "Elephant", "text": "...", "rank": 1}, ...]}
File này do script chạy retrieval hàng loạt tạo ra (buổi 3).

Đầu ra: evaluation/results/<name>_<split>_retrieval.json, kèm bảng in ra màn hình:

    cách hiểu |   n  | @1  | @3  | @5  | @10 | @20 | MRR@20
    any       |  ... | ... | ... | ... | ... | ... |  ...
    major     |  ... | ... | ... | ... | ... | ... |  ...

Thêm bảng theo DẠNG CÂU HỎI (dùng chung cách phân nhóm của analyze_errors.py), để kiểm tra
giả thuyết H1/H2 ở chặng 5 (retrieval mạnh ở câu "how long", yếu ở câu "what breed").

Cách chạy (ở thư mục gốc repo, venv nào cũng được):
    python evaluation/src/evaluate_retrieval.py --split dev100 --run <file>.jsonl --name q_hybrid
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

from analyze_errors import question_type
from retrieval_metric import DEFAULT_KS, evaluate_retrieval

ROOT = Path(__file__).resolve().parents[2]


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        raise SystemExit(f"Không thấy {path}")
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def print_table(summary: dict) -> None:
    head = f"{'cách hiểu':9s} | {'n':>4s} | " + " | ".join(f"{'@' + str(k):>5s}" for k in DEFAULT_KS) + " | MRR@20"
    print(head)
    print("-" * len(head))
    for key in ("any", "major"):
        b = summary[key]
        if b.get("n"):
            cells = " | ".join(f"{b[f'containment@{k}']:5.1f}" for k in DEFAULT_KS)
            print(f"{key:9s} | {b['n']:4d} | {cells} | {b['mrr@20']:6.1f}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Chấm retrieval: Answer-Containment@K, MRR")
    ap.add_argument("--split", default="dev100", choices=["dev100", "val", "train"])
    ap.add_argument("--run", required=True, help="file JSONL {question_id, passages}")
    ap.add_argument("--name", help="tên lần chạy (mặc định: tên file)")
    args = ap.parse_args()

    records = read_jsonl(ROOT / "data" / "processed" / "eval" / f"okvqa_animals_{args.split}.jsonl")
    runs = {int(x["question_id"]): x["passages"] for x in read_jsonl(Path(args.run))}
    result = evaluate_retrieval(records, runs)
    s = result["summary"]
    print(f"{s['n_questions']} câu | bỏ {s['n_skipped_yes_no_only']} câu chỉ có đáp án yes/no "
          f"| thiếu kết quả: {s['n_missing_runs']}\n")
    print_table(s)

    # Theo dạng câu hỏi: Containment@5 (cách hiểu "major")
    by_type = defaultdict(list)
    for x in result["per_question"]:
        if x["has_major"]:
            by_type[question_type(x["question"])].append(1 if x["rank_major"] and x["rank_major"] <= 5 else 0)
    print(f"\n{'Dạng câu hỏi':34s} {'n':>4s} {'major@5':>8s}")
    result["by_question_type_major@5"] = {}
    for t, hits in sorted(by_type.items(), key=lambda kv: -len(kv[1])):
        pct = round(100 * sum(hits) / len(hits), 1)
        result["by_question_type_major@5"][t] = {"n": len(hits), "containment@5": pct}
        print(f"{t:34s} {len(hits):4d} {pct:7.1f}%")

    name = args.name or Path(args.run).stem
    out = ROOT / "evaluation" / "results" / f"{name}_{args.split}_retrieval.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nĐã lưu -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())