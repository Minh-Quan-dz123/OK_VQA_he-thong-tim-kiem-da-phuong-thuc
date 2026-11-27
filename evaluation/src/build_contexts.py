"""
build_contexts.py — Ghép top-5 đoạn văn từ file retrieval thành context cho VQA (chặng 7).
=========================================================================================

Đây là "cầu nối" giữa Retrieval (laptop) và VQA (Kaggle):

    file retrieval (top 20 mỗi câu)  ──►  build_contexts.py  ──►  contexts_<thí nghiệm>_<split>.jsonl
    data/processed/retrieval/             lấy top 5, giữ          data/processed/contexts/
                                          nguyên độ dài           (Kaggle đọc file này)

Bảng thí nghiệm (Base 1 không dùng context nên không có ở đây):

| Thí nghiệm | Truy vấn      | Retrieval        | File retrieval nguồn            |
|------------|---------------|------------------|---------------------------------|
| base2      | câu hỏi gốc   | BM25             | question_bm25_<split>           |
| base3      | câu hỏi gốc   | Dense            | question_dense_<split>          |
| base4      | câu hỏi gốc   | Hybrid (RRF)     | question_hybrid_<split>         |
| adv1       | HyDE (P_hypo) | Hybrid (RRF)     | hyde_hybrid_<split>             |
| adv2       | HyDE (P_hypo) | Hybrid + Rerank  | hyde_hybrid_rerank_<split>      |

Vì sao GIỮ NGUYÊN độ dài đoạn (không cắt bớt từ):
    Chỉ số retrieval (Answer-Containment@5) đo trên TOÀN BỘ title + text. Nếu cắt đoạn trước
    khi đưa cho VLM, có thể retrieval báo "có chứa đáp án" mà đáp án lại nằm ở phần bị cắt;
    khi đó không phân biệt được lỗi do retrieval hay do cắt. Giữ nguyên thì chuỗi suy luận
    trong báo cáo sạch: retrieval chứa đáp án -> VLM thấy đáp án -> VLM có dùng được không.

Mỗi dòng đầu ra:
    {"question_id": ..., "experiment": "adv1", "source": "hyde_hybrid_val.jsonl",
     "contexts": [{"chunk_id", "title", "text", "rank", "score"}, ... 5 phần tử]}
`contexts` đúng định dạng build_prompt() của vqa-server cần: danh sách {"title", "text"}.

Cách chạy (ở thư mục gốc repo, venv nào cũng được vì chỉ dùng thư viện chuẩn):
    python evaluation/src/build_contexts.py --split val
    python evaluation/src/build_contexts.py --split val --experiments base2,base3,base4,adv1
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RETRIEVAL_DIR = ROOT / "data" / "processed" / "retrieval"
EVAL_DIR = ROOT / "data" / "processed" / "eval"
OUT_DIR = ROOT / "data" / "processed" / "contexts"

# Thí nghiệm -> (tag truy vấn, cấu hình retrieval). Tên file = f"{tag}_{config}_{split}.jsonl"
EXPERIMENTS: dict[str, tuple[str, str]] = {
    "base2": ("question", "bm25"),
    "base3": ("question", "dense"),
    "base4": ("question", "hybrid"),
    "adv1": ("hyde", "hybrid"),
    "adv2": ("hyde", "hybrid_rerank"),
}
TOP_K = 5
KEEP_FIELDS = ("chunk_id", "title", "text", "rank", "score")


def read_jsonl(path: str | Path) -> list[dict]:
    """Đọc file JSONL thành danh sách dict, bỏ qua dòng trống."""
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(rows: list[dict], path: str | Path) -> None:
    """Ghi danh sách dict ra JSONL (ghi đè: file context luôn được tạo lại từ đầu)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def source_name(experiment: str, split: str) -> str:
    """Tên file retrieval nguồn của một thí nghiệm, ví dụ adv1 + val -> hyde_hybrid_val.jsonl."""
    tag, config = EXPERIMENTS[experiment]
    return f"{tag}_{config}_{split}.jsonl"


def top_contexts(row: dict, k: int = TOP_K) -> list[dict]:
    """Lấy k đoạn đầu của MỘT dòng retrieval, theo đúng thứ tự rank.

    Sắp lại theo `rank` cho chắc (file đã đúng thứ tự, nhưng không nên phụ thuộc vào
    thứ tự dòng trong JSON). Chỉ giữ các trường VQA và phân tích cần, bỏ url, điểm
    từng nhánh... cho file gọn.
    """
    passages = sorted(row["passages"], key=lambda p: p.get("rank", 0))[:k]
    out = []
    for p in passages:
        if not (p.get("text") or "").strip():
            raise ValueError(f"question_id {row['question_id']}: đoạn {p.get('chunk_id')} không có text")
        out.append({f: p.get(f) for f in KEEP_FIELDS})
    return out


def build_experiment(experiment: str, split: str, eval_ids: list, k: int = TOP_K,
                     retrieval_dir: Path = RETRIEVAL_DIR) -> tuple[list[dict], dict]:
    """Tạo toàn bộ dòng context cho một thí nghiệm, kèm thống kê để kiểm tra bằng mắt.

    Tham số:
        eval_ids : question_id của split, theo thứ tự file eval. Đầu ra theo đúng thứ tự này.

    Dừng (ValueError) nếu file retrieval thiếu câu, thừa câu hoặc trùng câu: thí nghiệm
    nào thiếu câu thì điểm của nó không so được với thí nghiệm khác.
    Câu có ít hơn k đoạn thì vẫn giữ (ghi lại trong thống kê), vì đó là kết quả thật
    của retrieval chứ không phải lỗi dữ liệu.
    """
    path = retrieval_dir / source_name(experiment, split)
    rows = read_jsonl(path)
    ids = [r["question_id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path.name}: có question_id bị trùng")
    if set(ids) != set(eval_ids):
        raise ValueError(f"{path.name}: {len(set(ids))} câu, split {split} có {len(set(eval_ids))} câu "
                         f"(thiếu {len(set(eval_ids) - set(ids))}, thừa {len(set(ids) - set(eval_ids))})")

    by_id = {r["question_id"]: r for r in rows}
    out, n_short, words = [], 0, []
    for qid in eval_ids:
        ctx = top_contexts(by_id[qid], k)
        n_short += len(ctx) < k
        words.extend(len(c["text"].split()) for c in ctx)
        out.append({"question_id": qid, "experiment": experiment, "source": path.name, "contexts": ctx})

    stats = {
        "experiment": experiment, "source": path.name, "n_questions": len(out),
        "questions_with_fewer_than_k": n_short,
        "avg_words_per_context": round(sum(words) / max(len(words), 1), 1),
        "max_words_per_context": max(words, default=0),
        # Ước lượng thô: 1 từ tiếng Anh khoảng 1,3 token; cộng phần tiêu đề và đánh số [i]
        "est_context_tokens_per_question": round(sum(words) / max(len(out), 1) * 1.3 + 10 * k),
    }
    return out, stats


def main() -> None:
    """Tạo file context cho các thí nghiệm được chọn; file retrieval nào chưa có thì BỎ QUA."""
    ap = argparse.ArgumentParser(description="Ghép top-k đoạn văn thành context cho VQA")
    ap.add_argument("--split", default="val", choices=["dev100", "val", "train"])
    ap.add_argument("--experiments", default=",".join(EXPERIMENTS),
                    help="danh sách cách nhau bằng dấu phẩy, ví dụ base2,adv1")
    ap.add_argument("--k", type=int, default=TOP_K)
    args = ap.parse_args()

    eval_ids = [r["question_id"] for r in read_jsonl(EVAL_DIR / f"okvqa_animals_{args.split}.jsonl")]
    exps = [e.strip() for e in args.experiments.split(",") if e.strip()]
    unknown = [e for e in exps if e not in EXPERIMENTS]
    if unknown:
        raise SystemExit(f"Thí nghiệm không hợp lệ: {unknown}. Chọn trong {list(EXPERIMENTS)}")

    all_stats = []
    for exp in exps:
        if not (RETRIEVAL_DIR / source_name(exp, args.split)).exists():
            print(f"BỎ QUA  {exp:6s}: chưa có {source_name(exp, args.split)}")
            continue
        rows, stats = build_experiment(exp, args.split, eval_ids, args.k)
        out_path = OUT_DIR / f"contexts_{exp}_{args.split}.jsonl"
        write_jsonl(rows, out_path)
        all_stats.append(stats)
        print(f"ĐẠT     {exp:6s}: {stats['n_questions']} câu -> {out_path.name} | "
              f"{stats['avg_words_per_context']} từ/đoạn, ~{stats['est_context_tokens_per_question']} token/câu"
              + (f" | CẢNH BÁO {stats['questions_with_fewer_than_k']} câu có < {args.k} đoạn"
                 if stats["questions_with_fewer_than_k"] else ""))

    if all_stats:
        # Gộp với thống kê cũ (nếu có): chạy adv2 riêng sau thì vẫn giữ thống kê base2..adv1
        meta_path = OUT_DIR / f"contexts_meta_{args.split}.json"
        old = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        merged = {s["experiment"]: s for s in old.get("experiments", [])}
        merged.update({s["experiment"]: s for s in all_stats})
        meta = {"split": args.split, "k": args.k, "truncation": "none",
                "experiments": [merged[e] for e in EXPERIMENTS if e in merged]}
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Thống kê ghi ở {meta_path}")


if __name__ == "__main__":
    main()
