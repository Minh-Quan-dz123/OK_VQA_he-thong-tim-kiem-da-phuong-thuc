"""
call_hyde.py — Gọi HyDE Server qua HTTP, và (tùy chọn) chuyển tiếp kết quả sang Retrieval Service.
==================================================================================================

Đây là bản thu nhỏ của PIPELINE chặng 7, chạy trên MỘT câu hỏi:

    ảnh + câu hỏi ──► HyDE (8001) ──► P_hypo + V_query ──► Retrieval (8002) ──► top-5 đoạn
                       BƯỚC 1                               BƯỚC 2 (--retrieve)

Hai trường hypothetical_document và query_vector được CHUYỂN THẲNG từ response của HyDE
sang request của Retrieval, không đổi tên, không biến đổi gì: đúng như thiết kế API.

Cách chạy (HyDE Server đang chạy; muốn --retrieve thì Retrieval Service cũng phải chạy):
    python hyde-server/tools/call_hyde.py --qid 53555
    python hyde-server/tools/call_hyde.py --qid 53555 --retrieve
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    ap = argparse.ArgumentParser(description="Gọi POST /api/v1/hyde (và tùy chọn chuyển sang Retrieval)")
    ap.add_argument("--hyde-url", default="http://localhost:8001")
    ap.add_argument("--retrieval-url", default="http://localhost:8002")
    ap.add_argument("--split", default="dev100")
    ap.add_argument("--qid", type=int, help="question_id (mặc định: câu đầu tiên)")
    ap.add_argument("--retrieve", action="store_true", help="chuyển P_hypo + V_query sang Retrieval Service")
    args = ap.parse_args()

    path = ROOT / "data" / "processed" / "eval" / f"okvqa_animals_{args.split}.jsonl"
    records = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    r = next((x for x in records if x["question_id"] == args.qid), None) if args.qid else records[0]
    if r is None:
        raise SystemExit(f"Không có question_id {args.qid} trong {args.split}")

    # ---- BƯỚC 1: HyDE ----
    img = ROOT / r["image_path"]
    try:
        resp = httpx.post(f"{args.hyde_url}/api/v1/hyde", data={"question": r["question"]},
                          files={"image": (img.name, img.read_bytes(), "image/jpeg")}, timeout=3600)
    except httpx.ConnectError:
        raise SystemExit(f"Không kết nối được HyDE Server ở {args.hyde_url}. Server đã chạy chưa?")
    if resp.status_code != 200:
        raise SystemExit(f"HyDE báo lỗi {resp.status_code}: {resp.text}")
    h = resp.json()
    norm = math.sqrt(sum(x * x for x in h["query_vector"]))
    print(f"Câu hỏi : {r['question']}")
    print(f"Đáp án  : {sorted(set(r['answers']), key=r['answers'].count, reverse=True)}")
    print(f"P_hypo  : {h['hypothetical_document']}")
    print(f"V_query : {len(h['query_vector'])} chiều, độ dài {norm:.4f}, 5 số đầu {[round(x, 4) for x in h['query_vector'][:5]]}")
    print(f"HyDE    : {h['vlm_model']} | {h['n_words']} từ | sinh {h['gen_seconds']} giây, encode {h['embed_seconds']} giây"
          f" | mock={h['mock']} | dùng câu hỏi thay thế={h['used_fallback']}")

    if not args.retrieve:
        return

    # ---- BƯỚC 2: chuyển thẳng sang Retrieval (Hybrid, không rerank = cấu hình Advanced 1) ----
    body = {"hypothetical_document": h["hypothetical_document"], "query_vector": h["query_vector"],
            "mode": "hybrid", "rerank": False, "top_k_rerank": 5}
    try:
        rr = httpx.post(f"{args.retrieval_url}/api/v1/retrieve", json=body, timeout=600)
    except httpx.ConnectError:
        raise SystemExit(f"Không kết nối được Retrieval Service ở {args.retrieval_url}. Server đã chạy chưa?")
    if rr.status_code != 200:
        raise SystemExit(f"Retrieval báo lỗi {rr.status_code}: {rr.text}")
    print("\nTop 5 đoạn từ Retrieval Service (Hybrid, không rerank):")
    for p in rr.json()["passages"]:
        print(f"  {p['rank']}. {p['title']:30s} | {p['text'][:90]}...")


if __name__ == "__main__":
    main()
