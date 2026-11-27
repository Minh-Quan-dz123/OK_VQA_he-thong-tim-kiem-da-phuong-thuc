"""
try_vqa.py — Cho VLM trả lời vài câu hỏi OK-VQA ngay trên laptop (Base 1: không context).
========================================================================================

In ra cho TỪNG câu: câu hỏi, ảnh, prompt, output thô, đáp án đã lọc, 10 đáp án của người,
điểm VQA, số token và thời gian. Dùng để:
    - Xem tận mắt VLM "nhìn ảnh rồi trả lời" như thế nào
    - Đo tốc độ trên CPU, để tính xem chạy hàng loạt trên laptop có khả thi không
    - Kiểm tra prompt và extract_answer trước khi đưa lên Kaggle chạy 787 câu

Mặc định lấy câu hỏi từ tập DEV (100 câu từ train), KHÔNG dùng val, để không "học tủ" đề thi.

Cách chạy (ở thư mục gốc repo, venv vqa-server đang bật):
    python vqa-server/tools/try_vqa.py                 # 1 câu đầu tiên của dev100
    python vqa-server/tools/try_vqa.py --n 3           # 3 câu đầu
    python vqa-server/tools/try_vqa.py --qid 1642875   # đúng một câu theo question_id
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

SERVICE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SERVICE_DIR))
sys.path.insert(0, str(SERVICE_DIR.parent / "evaluation" / "src"))   # để dùng chung cách chấm điểm

from app.config import ROOT, load_vlm_settings  # noqa: E402
from app.prompts import build_prompt, extract_answer  # noqa: E402
from app.vlm import QwenVLM  # noqa: E402
from vqa_metric import score_question  # noqa: E402


def load_records(split: str) -> list[dict]:
    """Đọc bộ đánh giá chuẩn tạo ở buổi 3."""
    path = ROOT / "data" / "processed" / "eval" / f"okvqa_animals_{split}.jsonl"
    if not path.exists():
        raise SystemExit(f"Không thấy {path}: chạy evaluation/src/prepare_eval.py trước")
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(description="Thử VLM trên vài câu OK-VQA (Base 1)")
    ap.add_argument("--split", default="dev100", choices=["dev100", "train", "val"])
    ap.add_argument("--n", type=int, default=1, help="số câu đầu tiên cần thử")
    ap.add_argument("--qid", type=int, help="chỉ thử đúng câu có question_id này")
    args = ap.parse_args()

    records = load_records(args.split)
    if args.qid:
        records = [r for r in records if r["question_id"] == args.qid]
        if not records:
            raise SystemExit(f"Không có question_id {args.qid} trong tập {args.split}")
    else:
        records = records[: args.n]

    s = load_vlm_settings()
    print(f"Nạp {s.model_id} ({s.dtype}, {s.device}, tối đa {s.max_pixels // 784} token ảnh)...")
    t0 = time.time()
    vlm = QwenVLM(s)
    print(f"Nạp xong sau {time.time() - t0:.1f} giây\n")

    total = 0.0
    for r in records:
        prompt = build_prompt(r["question"])                 # Base 1: không có context
        out = vlm.generate(ROOT / r["image_path"], prompt)
        answer = extract_answer(out["raw_output"])
        score = score_question(answer, r["answers"], r["raw_answers"])
        total += score["acc_official"]

        print("=" * 80)
        print(f"question_id : {r['question_id']}")
        print(f"Ảnh         : {r['image_path']}")
        print(f"Prompt      :\n{prompt}\n")
        print(f"Output thô  : {out['raw_output']!r}")       # !r: in kèm dấu nháy, thấy rõ khoảng trắng/xuống dòng
        print(f"Đáp án lọc  : {answer!r}  →  chuẩn hóa: {score['pred_norm']!r}")
        print(f"Đáp án người: {r['answers']}")
        print(f"Điểm        : {score['n_match']}/{score['n_answers']} người trùng → official = {score['acc_official']:.2f}")
        print(f"Token       : {out['n_input_tokens']} đầu vào ({out['n_image_tokens']} token ảnh) | {out['seconds']} giây")

    print("=" * 80)
    print(f"Điểm trung bình {len(records)} câu: {100 * total / len(records):.1f}%")


if __name__ == "__main__":
    main()
