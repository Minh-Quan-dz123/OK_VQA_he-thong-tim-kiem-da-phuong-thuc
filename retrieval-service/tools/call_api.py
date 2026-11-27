"""
call_api.py — Gọi thử Retrieval Service qua HTTP, đóng vai HyDE Server + Pipeline.
=================================================================================

Server cần query_vector 1024 số, không thể gõ tay trên trang /docs. Script này:
    1. Encode văn bản thành vector bằng BGE-M3 (tools/query_encoder.py, đúng cấu hình chặng 3)
    2. Gửi POST /api/v1/retrieve tới server
    3. In kết quả gọn gàng

Đúng như việc HyDE Server (chặng 6) và Pipeline (chặng 7) sẽ làm sau này.

Cách chạy (server đang chạy ở một terminal KHÁC):
    python retrieval-service/tools/call_api.py --text "how long do elephants live"
    python retrieval-service/tools/call_api.py --text "..." --mode sparse --no-rerank

Dùng urllib có sẵn trong Python (không cần cài thêm thư viện) để gửi HTTP.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def post_json(url: str, body: dict) -> dict:
    """Gửi POST với body JSON, trả về JSON phản hồi.

    Server trả lỗi (4xx/5xx) thì in thông báo chi tiết của server rồi dừng,
    để biết ngay sai ở đâu (ví dụ "query_vector phải có 1024 phần tử").
    """
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raise SystemExit(f"Server báo lỗi {e.code}: {e.read().decode('utf-8')}")
    except urllib.error.URLError as e:
        raise SystemExit(f"Không kết nối được {url}: {e.reason}. Server đã chạy chưa?")


def main() -> None:
    ap = argparse.ArgumentParser(description="Gọi thử POST /api/v1/retrieve")
    ap.add_argument("--text", required=True)
    ap.add_argument("--url", default="http://localhost:8002")
    ap.add_argument("--mode", default="hybrid", choices=["hybrid", "sparse", "dense"])
    ap.add_argument("--no-rerank", action="store_true")
    ap.add_argument("--k2", type=int, default=5)
    args = ap.parse_args()

    body = {"hypothetical_document": args.text, "mode": args.mode,
            "rerank": not args.no_rerank, "top_k_rerank": args.k2}
    if args.mode in ("hybrid", "dense"):
        from tools.query_encoder import QueryEncoder

        t0 = time.time()
        body["query_vector"] = QueryEncoder().encode(args.text)
        print(f"Encode câu truy vấn (gồm cả nạp BGE-M3) mất {time.time() - t0:.1f} giây")

    t0 = time.time()
    res = post_json(f"{args.url}/api/v1/retrieve", body)
    print(f"Server trả lời sau {time.time() - t0:.2f} giây | từng bước (ms): {res['timings_ms']}\n")
    for p in res["passages"]:
        print(f"{p['rank']}. score={p['score']:.4f}  BM25#{p['sparse_rank']}  Dense#{p['dense_rank']}  {p['title']}")
        print(f"   {p['text'][:150]}...")


if __name__ == "__main__":
    main()
