"""
compare_retrieval.py — Đặt kết quả retrieval của nhiều NGUỒN TRUY VẤN cạnh nhau (ví dụ câu hỏi gốc và HyDE).
==========================================================================================================

Đọc các file evaluation/results/<tag>_<config>_<split>_retrieval.json do evaluate_retrieval.py tạo,
rồi in một bảng: mỗi cấu hình (bm25, dense, hybrid, hybrid_rerank) một nhóm dòng, mỗi nguồn
truy vấn một dòng, kèm CHÊNH LỆCH so với nguồn đầu tiên (mốc).

    cấu hình       nguồn       @1     @5    @20   MRR@20
    bm25           question   13.1   33.3   55.6   22.1
    bm25           hyde        ...    ...    ...    ...
                   chênh lệch  +..    +..    +..    +..

Chỉ số theo cách hiểu "major" (đáp án ≥ 3 phiếu), con số chính của buổi 2.

Nhắc lại mức nhiễu trên dev100 (chặng 6, buổi 3): chênh lệch dưới ~5 điểm có thể chỉ do ngẫu
nhiên; từ ~10 điểm trở lên mới khá chắc là khác thật.

Cách chạy (ở thư mục gốc repo, venv nào cũng được):
    python evaluation/src/compare_retrieval.py --tags question,hyde --split dev100
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ("bm25", "dense", "hybrid", "hybrid_rerank")
METRICS = ("containment@1", "containment@5", "containment@20", "mrr@20")
LABELS = ("@1", "@5", "@20", "MRR@20")


def load(tag: str, config: str, split: str) -> dict | None:
    """Đọc phần summary "major" của một lần chấm; chưa có file thì trả về None."""
    p = ROOT / "evaluation" / "results" / f"{tag}_{config}_{split}_retrieval.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))["summary"]["major"]


def main() -> int:
    ap = argparse.ArgumentParser(description="So sánh retrieval giữa các nguồn truy vấn")
    ap.add_argument("--tags", default="question,hyde", help="danh sách nguồn, nguồn ĐẦU TIÊN là mốc")
    ap.add_argument("--split", default="dev100")
    args = ap.parse_args()
    tags = [t.strip() for t in args.tags.split(",")]

    print(f"{'cấu hình':15s} {'nguồn':12s} " + " ".join(f"{l:>7s}" for l in LABELS))
    print("-" * 52)
    for c in CONFIGS:
        base = load(tags[0], c, args.split)
        for t in tags:
            s = load(t, c, args.split)
            if s is None:
                print(f"{c:15s} {t:12s} (chưa có kết quả)")
                continue
            print(f"{c:15s} {t:12s} " + " ".join(f"{s[m]:7.1f}" for m in METRICS))
            if t != tags[0] and base is not None:
                # :+7.1f -> luôn in dấu + hoặc -, để thấy ngay tăng hay giảm
                print(f"{'':15s} {'chênh lệch':12s} " + " ".join(f"{s[m] - base[m]:+7.1f}" for m in METRICS))
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
