"""
evaluate_vqa.py — Chấm điểm một file câu trả lời trên bộ đánh giá chuẩn.
=======================================================================

Đầu vào:
    --split  : val | train | dev100   (đọc data/processed/eval/okvqa_animals_<split>.jsonl)
    --pred   : file JSONL câu trả lời, mỗi dòng {"question_id": 949225, "prediction": "mouth"}
    --name   : tên thí nghiệm, ví dụ base1  (đặt tên file kết quả)

Đầu ra: evaluation/results/<name>_<split>.json gồm
    summary       : điểm tổng (official + simple), điểm theo nhóm thực vật / không thực vật
    per_question  : điểm từng câu, để phân tích lỗi (câu nào sai, model trả lời gì)

Hai chế độ KIỂM TRA THƯỚC ĐO (chưa cần model), chạy để tin rằng cách chấm hoạt động đúng:
    --oracle         : "model hoàn hảo", luôn trả lời đáp án được nhiều người chọn nhất
                       -> điểm phải ≈ trần điểm đã tính ở buổi 2
    --constant cat   : "model lười", câu nào cũng trả lời "cat"
                       -> điểm phải rất thấp (chỉ đúng các câu có đáp án là cat)
Giống trước khi dùng cân để cân hàng, ta đặt quả cân chuẩn 1kg lên thử xem cân có chỉ đúng không.

Cách chạy (ở thư mục gốc repo, venv nào cũng được):
    python evaluation/src/evaluate_vqa.py --split val --oracle
    python evaluation/src/evaluate_vqa.py --split val --constant cat
    python evaluation/src/evaluate_vqa.py --split val --pred <file>.jsonl --name base1
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from vqa_metric import evaluate

ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = ROOT / "data" / "processed" / "eval"
RESULTS_DIR = ROOT / "evaluation" / "results"


def read_jsonl(path: Path) -> list[dict]:
    """Đọc file JSONL thành list dict (bỏ qua dòng trống)."""
    if not path.exists():
        raise SystemExit(f"Không thấy {path}")
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> int:
    ap = argparse.ArgumentParser(description="Chấm VQA Accuracy trên bộ đánh giá OK-VQA động vật")
    ap.add_argument("--split", default="val", choices=["val", "train", "dev100"])
    group = ap.add_mutually_exclusive_group(required=True)   # chỉ được chọn MỘT trong ba
    group.add_argument("--pred", help="file JSONL {question_id, prediction}")
    group.add_argument("--oracle", action="store_true", help="kiểm tra thước đo: trả lời đáp án phổ biến nhất")
    group.add_argument("--constant", help="kiểm tra thước đo: câu nào cũng trả lời một từ")
    ap.add_argument("--name", help="tên thí nghiệm (mặc định suy ra từ chế độ)")
    args = ap.parse_args()

    records = read_jsonl(EVAL_DIR / f"okvqa_animals_{args.split}.jsonl")

    if args.oracle:
        # Counter(...).most_common(1)[0][0]: đáp án xuất hiện nhiều nhất trong 10 đáp án
        preds = {r["question_id"]: Counter(r["answers"]).most_common(1)[0][0] for r in records}
        name = args.name or "check_oracle"
    elif args.constant:
        preds = {r["question_id"]: args.constant for r in records}
        name = args.name or f"check_constant_{args.constant}"
    else:
        rows = read_jsonl(Path(args.pred))
        preds = {int(x["question_id"]): str(x["prediction"]) for x in rows}
        name = args.name or Path(args.pred).stem
        unknown = set(preds) - {r["question_id"] for r in records}
        if unknown:
            print(f" {len(unknown)} question_id trong file dự đoán không thuộc tập {args.split} (bỏ qua)")

    result = evaluate(records, preds)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"{name}_{args.split}.json"
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(result["summary"], indent=2, ensure_ascii=False))
    print(f"\nĐã lưu -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())