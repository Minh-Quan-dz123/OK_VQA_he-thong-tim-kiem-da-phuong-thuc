"""
call_vqa.py — Gửi một câu hỏi OK-VQA tới VQA Server qua HTTP (multipart/form-data).
==================================================================================

Đóng vai Pipeline (chặng 7): lấy ảnh + câu hỏi từ bộ đánh giá, gửi lên server, rồi
CHẤM ĐIỂM luôn câu trả lời nhận về.

Cách chạy (server đang chạy ở một terminal KHÁC):
    python vqa-server/tools/call_vqa.py                       # câu đầu tiên của dev100, không context
    python vqa-server/tools/call_vqa.py --qid 53555
    python vqa-server/tools/call_vqa.py --qid 53555 --context "Old English Sheepdog" "The Old English Sheepdog is a large dog breed..."

--context TIÊU_ĐỀ NỘI_DUNG: tự viết tay MỘT đoạn context để thử. Đến chặng 7, Pipeline
sẽ lấy context thật từ Retrieval Service (chặng 4).

Dùng thư viện httpx: tự đóng gói multipart, không phải viết tay phần "phong bì nhiều ngăn".
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import httpx

SERVICE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SERVICE_DIR.parent / "evaluation" / "src"))

from vqa_metric import score_question  # noqa: E402

ROOT = SERVICE_DIR.parent


def main() -> None:
    ap = argparse.ArgumentParser(description="Gọi POST /api/v1/vqa")
    ap.add_argument("--url", default="http://localhost:8003")
    ap.add_argument("--split", default="dev100")
    ap.add_argument("--qid", type=int, help="question_id (mặc định: câu đầu tiên)")
    ap.add_argument("--context", nargs=2, metavar=("TITLE", "TEXT"), help="một đoạn context tự viết")
    args = ap.parse_args()

    path = ROOT / "data" / "processed" / "eval" / f"okvqa_animals_{args.split}.jsonl"
    records = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    r = next((x for x in records if x["question_id"] == args.qid), None) if args.qid else records[0]
    if r is None:
        raise SystemExit(f"Không có question_id {args.qid} trong {args.split}")

    # data: các ô chữ của form; files: ngăn đựng file (tên file, nội dung byte, kiểu nội dung)
    data = {"question": r["question"]}
    if args.context:
        data["contexts_json"] = json.dumps([{"title": args.context[0], "text": args.context[1]}])
    image_path = ROOT / r["image_path"]
    files = {"image": (image_path.name, image_path.read_bytes(), "image/jpeg")}

    try:
        # timeout=600: VLM trên CPU mất khoảng 45 giây, để dư nhiều cho chắc
        resp = httpx.post(f"{args.url}/api/v1/vqa", data=data, files=files, timeout=600)
    except httpx.ConnectError:
        raise SystemExit(f"Không kết nối được {args.url}. Server đã chạy chưa?")
    if resp.status_code != 200:
        raise SystemExit(f"Server báo lỗi {resp.status_code}: {resp.text}")

    res = resp.json()
    score = score_question(res["answer"], r["answers"], r["raw_answers"])
    print(f"Câu hỏi   : {r['question']}")
    print(f"Prompt    :\n{res['prompt']}\n")
    print(f"Trả lời   : {res['answer']!r}  (thô: {res['raw_output']!r})")
    print(f"Đáp án    : {r['answers']}")
    print(f"Điểm      : {score['n_match']}/{score['n_answers']} → official = {score['acc_official']:.2f}")
    print(f"Model     : {res['model']} | {res['n_contexts']} context | {res['n_input_tokens']} token | {res['seconds']} giây")


if __name__ == "__main__":
    main()
