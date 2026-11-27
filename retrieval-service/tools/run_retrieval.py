"""
run_retrieval.py — Chạy RETRIEVAL HÀNG LOẠT trên bộ câu hỏi, lưu top-K đoạn để chấm điểm.
=======================================================================================

Dùng cho 2 việc:
    - Chặng 6, buổi 3: đo MỐC bằng câu hỏi gốc (chưa có HyDE)
    - Chặng 6, buổi 7 và chặng 7: chạy với P_hypo + V_query do HyDE tạo trên Kaggle (--queries)

Gọi THẲNG RetrievalService trong cùng tiến trình (không qua HTTP), vì:
    - Nhanh hơn: nạp BGE-M3/reranker một lần, chạy trăm câu liền
    - Không cần bật server ở terminal khác
Kết quả GIỐNG HỆT khi gọi qua API, vì dùng chung app/service.py.

-------------------------------------------------------------------------------
Bốn cấu hình (--configs), khớp các thí nghiệm của kế hoạch:
| Tên            | mode    | rerank | Tương ứng thí nghiệm       |
|----------------|---------|--------|----------------------------|
| bm25           | sparse  | không  | Base 2                     |
| dense          | dense   | không  | Base 3                     |
| hybrid         | hybrid  | không  | Base 4 / Advanced 1        |
| hybrid_rerank  | hybrid  | có     | Advanced 2                 |

Mỗi câu lưu TOP-20 đoạn (không chỉ top-5), để đo được Containment@1/3/5/10/20.
Với hybrid_rerank: RRF giữ 20 ứng viên, reranker chấm lại CẢ 20 rồi xếp lại.

-------------------------------------------------------------------------------
Nguồn truy vấn:
    Mặc định           : văn bản = CÂU HỎI GỐC; vector = BGE-M3(câu hỏi), encode ngay trên laptop
    --queries <file>   : file JSONL {"question_id", "hypothetical_document", "query_vector"} (từ HyDE)

Đầu ra: data/processed/retrieval/<tag>_<config>_<split>.jsonl, mỗi dòng:
    {"question_id": ..., "query": "...", "passages": [{"chunk_id", "title", "text", "rank", "score", ...} × 20]}

CHẠY TIẾP được: mỗi câu xong ghi ngay một dòng; chạy lại thì bỏ qua câu đã có (giống batch.py chặng 5).

Cách chạy (ở thư mục gốc repo, venv retrieval-service, Docker đang chạy):
    python retrieval-service/tools/run_retrieval.py --split dev100 --tag question
    python retrieval-service/tools/run_retrieval.py --split dev100 --tag question --configs bm25,dense,hybrid
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import ROOT  # noqa: E402

CONFIGS = {"bm25": ("sparse", False), "dense": ("dense", False),
           "hybrid": ("hybrid", False), "hybrid_rerank": ("hybrid", True)}
TOP_K_RETRIEVAL, TOP_K_KEEP = 50, 20     # K1 = 50 theo kế hoạch; lưu 20 đoạn để đo @1..@20


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def run_config(service, records: list[dict], queries: dict[int, dict], config: str, out_path: Path,
               log_every: int = 10) -> int:
    """Chạy MỘT cấu hình trên mọi câu hỏi, ghi dần vào out_path. Trả về số câu chạy mới.

    queries: question_id -> {"text": văn bản truy vấn, "vector": list 1024 số hoặc None}
    """
    mode, rerank = CONFIGS[config]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = {r["question_id"] for r in read_jsonl(out_path)}
    todo = [r for r in records if r["question_id"] not in done]
    print(f"[{config}] đã có {len(done)} | cần chạy {len(todo)}", flush=True)

    # perf_counter: đồng hồ chuyên đo KHOẢNG thời gian, chính xác trên mọi hệ điều hành.
    # (time.time() trên Windows chỉ nhảy theo bước ~15,6 ms: chạy quá nhanh thì đo ra 0.)
    t0 = time.perf_counter()
    with out_path.open("a", encoding="utf-8") as f:
        for i, r in enumerate(todo, 1):
            q = queries[r["question_id"]]
            res = service.retrieve(q["text"], q["vector"], top_k_retrieval=TOP_K_RETRIEVAL,
                                   top_k_fusion=TOP_K_KEEP, top_k_rerank=TOP_K_KEEP,
                                   mode=mode, rerank=rerank)
            f.write(json.dumps({"question_id": r["question_id"], "query": q["text"],
                                "passages": res["passages"]}, ensure_ascii=False) + "\n")
            f.flush()
            if i % log_every == 0 or i == len(todo):
                rate = i / max(time.perf_counter() - t0, 1e-9)   # max(...): không bao giờ chia cho 0
                print(f"  {i}/{len(todo)}  {rate:.2f} câu/s  còn ~{(len(todo) - i) / rate / 60:.1f} phút", flush=True)
    return len(todo)


def build_queries(records: list[dict], queries_file: str | None, need_vector: bool) -> dict[int, dict]:
    """Tạo truy vấn cho từng câu: từ file HyDE, hoặc từ câu hỏi gốc (encode BGE-M3 trên laptop).

    Câu hỏi gốc ngắn (~10–15 token) nên encode trên CPU chỉ ~0,2 giây/câu.
    """
    if queries_file:
        rows = {int(x["question_id"]): x for x in read_jsonl(Path(queries_file))}
        missing = [r["question_id"] for r in records if r["question_id"] not in rows]
        if missing:
            raise SystemExit(f"File truy vấn thiếu {len(missing)} câu, ví dụ {missing[:3]}")
        return {qid: {"text": x["hypothetical_document"], "vector": x.get("query_vector")} for qid, x in rows.items()}

    queries = {r["question_id"]: {"text": r["question"], "vector": None} for r in records}
    if need_vector:
        from tools.query_encoder import QueryEncoder

        enc = QueryEncoder()
        t0 = time.time()
        for r in records:
            queries[r["question_id"]]["vector"] = enc.encode(r["question"])
        print(f"Encode {len(records)} câu hỏi bằng BGE-M3 mất {time.time() - t0:.0f} giây")
    return queries


def main() -> None:
    ap = argparse.ArgumentParser(description="Chạy retrieval hàng loạt")
    ap.add_argument("--split", default="dev100", choices=["dev100", "val", "train"])
    ap.add_argument("--tag", required=True, help="tên nguồn truy vấn: question, hyde_A, ...")
    ap.add_argument("--configs", default="bm25,dense,hybrid,hybrid_rerank")
    ap.add_argument("--queries", help="file JSONL HyDE {question_id, hypothetical_document, query_vector}")
    args = ap.parse_args()

    configs = [c.strip() for c in args.configs.split(",")]
    unknown = set(configs) - set(CONFIGS)
    if unknown:
        raise SystemExit(f"Cấu hình không hợp lệ: {unknown}. Chọn trong {list(CONFIGS)}")

    records = read_jsonl(ROOT / "data" / "processed" / "eval" / f"okvqa_animals_{args.split}.jsonl")
    if not records:
        raise SystemExit("Không thấy bộ đánh giá: chạy evaluation/src/prepare_eval.py trước")

    from app.config import load_settings
    from app.service import build_service

    need_rerank = any(CONFIGS[c][1] for c in configs)
    need_vector = any(CONFIGS[c][0] in ("dense", "hybrid") for c in configs)
    settings = load_settings()
    service = build_service(settings, load_reranker=need_rerank)
    queries = build_queries(records, args.queries, need_vector)

    out_dir = ROOT / "data" / "processed" / "retrieval"
    for c in configs:
        run_config(service, records, queries, c, out_dir / f"{args.tag}_{c}_{args.split}.jsonl")
    print(f"\nXong. Kết quả trong {out_dir}")


if __name__ == "__main__":
    main()