"""
rerank_offline.py — Chấm lại (rerank) top 20 của Hybrid KHÔNG cần Postgres/Qdrant/Lucene.
========================================================================================

Vì sao có file này (chặng 7)
----------------------------
Cấu hình "hybrid_rerank" của RetrievalService gồm 2 phần độc lập:

    [ Hybrid: BM25 + Dense + RRF -> top 20 ]   +   [ Reranker: chấm lại 20 cặp, xếp lại ]
      cần Lucene, Qdrant, Postgres                    chỉ cần văn bản truy vấn + văn bản 20 đoạn
      -> chỉ chạy trên laptop                         -> chạy ở đâu cũng được (GPU Kaggle: vài phút)

Phần đầu đã có sẵn trong file `hyde_hybrid_<split>.jsonl` do run_retrieval.py tạo ra
(mỗi dòng có `query` và 20 `passages` kèm `title`, `text`, `rrf_score`).
File này làm ĐÚNG phần sau, sao chép từng chi tiết của service.py:

| Chi tiết                | Trong service.py                                   | Ở đây                 |
|-------------------------|----------------------------------------------------|-----------------------|
| Văn bản đoạn            | passage_text(row) = "tiêu đề\\nnội dung"             | passage_text() bên dưới |
| Truy vấn cho reranker   | `text` gửi vào retrieve() (với HyDE là P_hypo)     | trường `query` của dòng |
| Model + cách chấm       | Reranker.score(): compute_score(normalize=True)    | DÙNG LẠI CHÍNH Reranker |
| Xếp hạng                | sort(-rerank_score, -rrf_score)                    | rerank_row()          |

Vì là bản sao, nó PHẢI được đối chiếu với kết quả của service thật trước khi tin:
compare_runs() so file mình tạo với `hyde_hybrid_rerank_dev100.jsonl` (chạy bằng service
ở chặng 6). Giống chặng 3 và 6 đối chiếu vector BGE-M3: tin vì ĐÃ ĐO, không phải vì hy vọng.

File này chỉ dùng thư viện chuẩn của Python: reranker được TRUYỀN VÀO (dependency
injection, giống service.py), nên test được bằng reranker giả trong vài mili-giây.

Cách chạy trên laptop (dự phòng, nếu không dùng Kaggle; rất chậm trên CPU):
    python tools/rerank_offline.py --input ../data/processed/retrieval/hyde_hybrid_val.jsonl \
        --output ../data/processed/retrieval/hyde_hybrid_rerank_val.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


# =============================================================================
# 1. Đọc / ghi JSONL
# =============================================================================
def read_jsonl(path: str | Path) -> list[dict]:
    """Đọc file JSONL (mỗi dòng một JSON) thành danh sách dict, bỏ qua dòng trống."""
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def done_ids(path: str | Path) -> set:
    """Tập question_id ĐÃ CÓ trong file kết quả (để chạy tiếp khi bị ngắt giữa chừng).

    File chưa tồn tại thì trả về tập rỗng. Dòng cuối bị ghi dở (do tắt máy đột ngột)
    thì bỏ qua: câu đó sẽ được chạy lại.
    """
    path = Path(path)
    ids = set()
    if not path.exists():
        return ids
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                ids.add(json.loads(line)["question_id"])
            except (json.JSONDecodeError, KeyError):
                continue
    return ids


# =============================================================================
# 2. Logic rerank: sao chép service.py
# =============================================================================
def passage_text(row: dict) -> str:
    """Văn bản đưa cho reranker: "tiêu đề\\nnội dung", GIỐNG HỆT service.passage_text().

    Viết lại ở đây (thay vì import service.py) để trên Kaggle không phải kéo theo
    toàn bộ service (fusion, database...). Test test_passage_text_matches_service
    trên laptop đảm bảo hai bản luôn cho cùng kết quả.
    """
    title = (row.get("title") or "").strip()
    return f"{title}\n{row['text'].strip()}" if title else row["text"].strip()


def rerank_row(reranker, row: dict) -> dict:
    """Chấm lại 20 đoạn của MỘT câu hỏi và xếp lại thứ tự.

    Tham số:
        reranker : đối tượng có .score(query, passages) -> list[float], thường là
                   app.reranker.Reranker (chính class của service)
        row      : một dòng của file hybrid: {question_id, query, passages: [...]}

    Trả về: dòng mới cùng định dạng run_retrieval.py, với passages đã xếp lại:
        - rerank_score : điểm reranker (0..1, đã qua sigmoid)
        - score        : điểm dùng để xếp hạng cuối = rerank_score (giống service)
        - rank         : 1, 2, 3... theo thứ tự mới
        - rrf_rank     : hạng cũ theo RRF (thêm vào để phân tích reranker đẩy đoạn nào lên/xuống)
    Các trường khác (chunk_id, title, text, url, rrf_score, sparse_rank, dense_rank) giữ nguyên.

    Thứ tự xếp: điểm rerank giảm dần; BẰNG điểm thì đoạn có rrf_score cao hơn đứng trước,
    đúng như service.py dòng 159.
    """
    query = row["query"]
    if not (query and query.strip()):
        raise ValueError(f"question_id {row['question_id']}: query rỗng, reranker cần văn bản")
    candidates = [dict(p) for p in row["passages"]]   # chép ra, không sửa dữ liệu gốc
    if candidates:
        scores = reranker.score(query, [passage_text(p) for p in candidates])
        if len(scores) != len(candidates):
            raise ValueError("Reranker trả về số điểm khác số đoạn văn")
        for p, s in zip(candidates, scores):
            p["rrf_rank"] = p.get("rank")
            p["rerank_score"] = float(s)
        candidates.sort(key=lambda p: (-p["rerank_score"], -p["rrf_score"]))
        for i, p in enumerate(candidates, 1):
            p["rank"] = i
            p["score"] = p["rerank_score"]
    return {"question_id": row["question_id"], "query": query, "passages": candidates}


def rerank_file(reranker, rows: list[dict], out_path: str | Path, log_every: int = 100) -> list[dict]:
    """Rerank cả một file, ghi NỐI TIẾP từng dòng, bỏ qua câu đã có (chạy tiếp được).

    Trả về: toàn bộ các dòng trong file kết quả sau khi chạy (cả cũ lẫn mới),
    theo đúng thứ tự của `rows`.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = done_ids(out_path)
    todo = [r for r in rows if r["question_id"] not in done]
    print(f"[{out_path.name}] đã có {len(done)} | cần chạy {len(todo)}")
    t0 = time.perf_counter()
    with open(out_path, "a", encoding="utf-8") as f:
        for i, row in enumerate(todo, 1):
            f.write(json.dumps(rerank_row(reranker, row), ensure_ascii=False) + "\n")
            f.flush()   # ghi xuống đĩa ngay: tắt máy giữa chừng cũng không mất câu đã xong
            if i % log_every == 0 or i == len(todo):
                rate = i / max(time.perf_counter() - t0, 1e-9)
                print(f"  {i}/{len(todo)}  {rate:.2f} câu/s  còn ~{(len(todo) - i) / rate / 60:.1f} phút")
    by_id = {r["question_id"]: r for r in read_jsonl(out_path)}
    return [by_id[r["question_id"]] for r in rows if r["question_id"] in by_id]


# =============================================================================
# 3. Đối chiếu với kết quả của service thật
# =============================================================================
def compare_runs(ours: list[dict], reference: list[dict], k: int = 5, tol: float = 1e-3) -> dict:
    """So kết quả rerank offline với kết quả của RetrievalService (file tham chiếu).

    Với mỗi câu hỏi, so danh sách chunk_id top-k theo thứ tự, và độ lệch điểm rerank
    của những đoạn có mặt ở cả hai bên.

    Một câu bị lệch thứ tự được coi là "lệch do hòa điểm" (chấp nhận được) nếu ở chỗ lệch,
    hai đoạn bị đổi chỗ có điểm reference chênh nhau < tol. Lý do: GPU và CPU cộng số thực
    theo thứ tự khác nhau, nên điểm có thể lệch ở chữ số thứ 6-7; hai đoạn gần như bằng
    điểm có thể đổi chỗ mà KHÔNG phải lỗi logic.

    Kết luận:
        ĐẠT : mọi câu có mặt đủ, max_abs_diff < tol, và mọi câu lệch đều là lệch do hòa điểm
        LỖI : còn lại (thiếu câu, lệch điểm lớn, hoặc đổi chỗ thật sự)
    """
    ref_by = {r["question_id"]: r for r in reference}
    our_by = {r["question_id"]: r for r in ours}
    missing = sorted(set(ref_by) - set(our_by), key=str)
    extra = sorted(set(our_by) - set(ref_by), key=str)

    n_same, near_ties, real_mismatch, max_diff = 0, [], [], 0.0
    for qid, ref in ref_by.items():
        if qid not in our_by:
            continue
        ref_p, our_p = ref["passages"], our_by[qid]["passages"]
        ref_score = {p["chunk_id"]: p.get("rerank_score") for p in ref_p}
        for p in our_p:
            rs = ref_score.get(p["chunk_id"])
            if rs is not None and p.get("rerank_score") is not None:
                max_diff = max(max_diff, abs(p["rerank_score"] - rs))
        ref_top = [p["chunk_id"] for p in ref_p[:k]]
        our_top = [p["chunk_id"] for p in our_p[:k]]
        if ref_top == our_top:
            n_same += 1
            continue
        # Tìm vị trí lệch đầu tiên: a là đoạn của service, b là đoạn của mình ở vị trí đó
        i = next((j for j, (x, y) in enumerate(zip(ref_top, our_top)) if x != y),
                 min(len(ref_top), len(our_top)))
        a = ref_top[i] if i < len(ref_top) else None
        b = our_top[i] if i < len(our_top) else None
        # Điểm của mỗi đoạn: ưu tiên điểm trong file service, không có thì lấy điểm của mình
        our_score = {p["chunk_id"]: p.get("rerank_score") for p in our_p}
        sa = ref_score.get(a) if ref_score.get(a) is not None else our_score.get(a)
        sb = ref_score.get(b) if ref_score.get(b) is not None else our_score.get(b)
        gap = abs(sa - sb) if sa is not None and sb is not None else None
        item = {"question_id": qid, "position": i + 1, "reference": a, "ours": b, "score_gap": gap}
        (near_ties if gap is not None and gap < tol else real_mismatch).append(item)

    passed = not missing and max_diff < tol and not real_mismatch
    return {
        "verdict": "ĐẠT" if passed else "LỖI",
        "n_reference": len(ref_by), "n_ours": len(our_by),
        "missing": missing, "extra": extra,
        f"identical_top{k}": n_same,
        "near_tie_swaps": near_ties, "real_mismatches": real_mismatch,
        "max_abs_diff": max_diff, "tol": tol, "k": k,
    }


def print_compare(res: dict) -> None:
    """In kết quả đối chiếu cho dễ đọc."""
    k = res["k"]
    print(f"Số câu tham chiếu : {res['n_reference']} | của mình: {res['n_ours']}")
    print(f"Trùng top-{k}       : {res[f'identical_top{k}']}/{res['n_reference']}")
    print(f"Lệch do hòa điểm  : {len(res['near_tie_swaps'])}")
    print(f"Lệch thật sự      : {len(res['real_mismatches'])}")
    print(f"Lệch điểm lớn nhất: {res['max_abs_diff']:.2e} (ngưỡng {res['tol']:.0e})")
    for m in res["real_mismatches"][:5]:
        print("  LỖI:", m)
    if res["missing"]:
        print(f"  Thiếu {len(res['missing'])} câu, ví dụ: {res['missing'][:5]}")
    print("Kết luận:", res["verdict"])


# =============================================================================
# 4. Chạy từ dòng lệnh (laptop, dự phòng)
# =============================================================================
def main() -> None:
    """Chạy rerank trên laptop bằng cấu hình của retrieval-service/.env."""
    ap = argparse.ArgumentParser(description="Rerank offline top 20 của file hybrid")
    ap.add_argument("--input", required=True, help="file *_hybrid_<split>.jsonl")
    ap.add_argument("--output", required=True, help="file *_hybrid_rerank_<split>.jsonl")
    ap.add_argument("--reference", help="(tùy chọn) file của service để đối chiếu")
    args = ap.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from app.config import load_settings
    from app.reranker import Reranker

    s = load_settings()
    reranker = Reranker(s.reranker_model_id, s.reranker_revision, s.rerank_max_length, s.rerank_batch_size)
    rows = rerank_file(reranker, read_jsonl(args.input), args.output)
    if args.reference:
        print_compare(compare_runs(rows, read_jsonl(args.reference)))


if __name__ == "__main__":
    main()
