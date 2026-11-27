"""
try_retrieve.py — Chạy thử toàn bộ quy trình truy xuất từ dòng lệnh (chưa cần server).
=====================================================================================

In ra kết quả TỪNG BƯỚC để thấy tận mắt mỗi bước thay đổi thứ hạng ra sao:

    [1] BM25 top 10  ->  [2] Dense top 10  ->  [3] RRF top 10  ->  [4] Rerank top K2

Cách chạy (ở thư mục gốc repo, Docker đang chạy, venv retrieval-service đang bật):
    python retrieval-service/tools/try_retrieve.py --text "how long do elephants live"
    python retrieval-service/tools/try_retrieve.py --text "..." --mode sparse --no-rerank
    python retrieval-service/tools/try_retrieve.py --text "..." --no-rerank      # không nạp reranker, nhanh hơn

Tùy chọn:
    --text       văn bản truy vấn (câu hỏi Q hoặc một đoạn P_hypo tự viết)
    --mode       hybrid (mặc định) | sparse | dense
    --no-rerank  bỏ bước reranker
    --k1 / --fusion / --k2   các tham số K1 (mặc định 50), số ứng viên sau RRF (20), K2 (5)

Lần chạy đầu mất khoảng 1–2 phút (nạp BGE-M3, reranker và khởi động Java).
Các lần sau vẫn phải nạp lại, vì mỗi lần chạy là một tiến trình mới. Server ở
bước sau sẽ giải quyết việc này: nạp MỘT lần, phục vụ nhiều câu hỏi.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # để import được "app" và "tools"

from app.config import load_settings  # noqa: E402
from app.service import build_service  # noqa: E402


def show(title: str, rows: list[str]) -> None:
    """In một khối kết quả có tiêu đề."""
    print(f"\n{title}")
    for r in rows:
        print("  " + r)


def main() -> None:
    ap = argparse.ArgumentParser(description="Thử Retrieval Service từ dòng lệnh")
    ap.add_argument("--text", required=True, help="câu hỏi hoặc đoạn P_hypo")
    ap.add_argument("--mode", default="hybrid", choices=["hybrid", "sparse", "dense"])
    ap.add_argument("--no-rerank", action="store_true")
    ap.add_argument("--k1", type=int, default=50)
    ap.add_argument("--fusion", type=int, default=20)
    ap.add_argument("--k2", type=int, default=5)
    args = ap.parse_args()
    rerank = not args.no_rerank

    t0 = time.time()
    settings = load_settings()
    service = build_service(settings, load_reranker=rerank)
    vector = None
    if args.mode in ("hybrid", "dense"):
        from tools.query_encoder import QueryEncoder

        vector = QueryEncoder(settings.qdrant_collection).encode(args.text)
    print(f"Khởi động xong sau {time.time() - t0:.1f} giây")

    res = service.retrieve(args.text, vector, args.k1, args.fusion, args.k2,
                           mode=args.mode, rerank=rerank, debug=True)
    dbg = res["debug"]

    # Lấy tiêu đề cho mọi chunk xuất hiện ở các bước (chỉ để in cho dễ đọc)
    ids = {h["chunk_id"] for h in dbg["sparse"][:10] + dbg["dense"][:10]} | {f["chunk_id"] for f in dbg["fused"][:10]}
    titles = {cid: row["title"] for cid, row in service.fetch(list(ids)).items()}

    if dbg["sparse"]:
        show("[1] BM25 — top 10 (điểm BM25)",
             [f"{i:>2}. {h['score']:7.2f}  {titles.get(h['chunk_id'], '?')}  ({h['chunk_id']})"
              for i, h in enumerate(dbg["sparse"][:10], 1)])
    if dbg["dense"]:
        show("[2] Dense — top 10 (cosine)",
             [f"{i:>2}. {h['score']:7.3f}  {titles.get(h['chunk_id'], '?')}  ({h['chunk_id']})"
              for i, h in enumerate(dbg["dense"][:10], 1)])
    show("[3] RRF — top 10 (điểm RRF | hạng BM25 / hạng Dense)",
         [f"{i:>2}. {f['rrf_score']:.5f}  | {str(f['ranks'].get('sparse', '-')):>2} / {str(f['ranks'].get('dense', '-')):>2}"
          f"  {titles.get(f['chunk_id'], '?')}" for i, f in enumerate(dbg["fused"][:10], 1)])
    show(f"[4] KẾT QUẢ CUỐI — top {args.k2}" + (" (điểm reranker)" if rerank else " (điểm RRF)"),
         [f"{p['rank']:>2}. {p['score']:.4f}  {p['title']}  | {p['text'][:80]}..." for p in res["passages"]])
    print(f"\nThời gian từng bước (ms): {res['timings_ms']}")


if __name__ == "__main__":
    main()
