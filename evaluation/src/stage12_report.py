"""
stage12_report.py — Chấm kết quả chặng 12 (sinh ứng viên + kiểm chứng) trên laptop.
==================================================================================

Đầu vào: data/kaggle/stage12_output/ (tải từ Kaggle)
    candidates_dev100.jsonl, candidates_val.jsonl   ứng viên + log-xác-suất có / không context
Đầu ra: evaluation/results/stage12_summary.json, stage12_<src>_val.json (từng câu, để phân tích lỗi)

Quy trình (giống mọi chặng trước): chọn (λ, agg) trên dev100, áp NGUYÊN XI lên val.

Cách chạy (ở thư mục gốc repo):
    python evaluation/src/stage12_report.py                     # chặng 12
    python evaluation/src/stage12_report.py --in-dir data/kaggle/stage12b_output \
        --file-prefix candidates_rescored --sources adv2 --tag stage12b   # chặng 12b (sửa kiểu chữ)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

import verify_select as vs  # noqa: E402

ROOT = SRC.parents[1]
EVAL_DIR = ROOT / "data" / "processed" / "eval"
RESULTS = ROOT / "evaluation" / "results"


def read_jsonl(path: Path) -> list[dict]:
    """Đọc file JSONL. Thiếu file thì dừng và báo rõ tên file."""
    if not path.exists():
        raise SystemExit(f"Không thấy {path}: đã tải đủ output chặng 12 từ Kaggle chưa?")
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    """Chỉnh (λ, agg) trên dev100 cho từng nguồn context, chấm val, in bảng và ví dụ."""
    ap = argparse.ArgumentParser(description="Chấm chặng 12")
    ap.add_argument("--in-dir", default="data/kaggle/stage12_output")
    ap.add_argument("--file-prefix", default="candidates", help="tên file: <prefix>_dev100.jsonl, <prefix>_val.jsonl")
    ap.add_argument("--sources", default="adv1,adv2", help="nguồn context có điểm trong file, cách nhau dấu phẩy")
    ap.add_argument("--tag", default="stage12", help="tiền tố tên file kết quả trong evaluation/results")
    args = ap.parse_args()
    in_dir = Path(args.in_dir) if Path(args.in_dir).is_absolute() else ROOT / args.in_dir

    dev = read_jsonl(EVAL_DIR / "okvqa_animals_dev100.jsonl")
    val = read_jsonl(EVAL_DIR / "okvqa_animals_val.jsonl")
    rows_dev = read_jsonl(in_dir / f"{args.file_prefix}_dev100.jsonl")
    rows_val = read_jsonl(in_dir / f"{args.file_prefix}_val.jsonl")
    n_cand = sum(len(r["candidates"]) for r in rows_val) / len(rows_val)
    print(f"Trung bình {n_cand:.1f} ứng viên mỗi câu (val)\n")

    summary = {}
    for src in [x.strip() for x in args.sources.split(",") if x.strip()]:
        best = vs.tune(dev, rows_dev, src)
        res = vs.evaluate_choice(val, rows_val, src, best["lam"], best["agg"])
        lam0 = vs.evaluate_choice(val, rows_val, src, 0.0, best["agg"])["acc"]
        summary[src] = {"lam": best["lam"], "agg": best["agg"], "dev_acc": best["dev_acc"],
                        **{k: v for k, v in res.items() if k != "per_question"}, "val_acc_lambda0": lam0}
        (RESULTS / f"{args.tag}_{src}_val.json").write_text(
            json.dumps(res["per_question"], indent=2, ensure_ascii=False), encoding="utf-8")

        b1 = res["base1_acc"]
        print(f"=== Nguồn context {src}: λ = {best['lam']}, gộp '{best['agg']}' (dev100 {best['dev_acc']:.2f})")
        print(f"  {'Base 1 (7B)':34s} {b1:6.2f}")
        print(f"  {'Chỉ xếp hạng ứng viên (λ = 0)':34s} {lam0:6.2f}  ({lam0 - b1:+.2f})")
        print(f"  {'Ứng viên + kiểm chứng':34s} {res['acc']:6.2f}  ({res['acc'] - b1:+.2f})")
        print(f"  {'Trần ứng viên (chọn đúng tuyệt đối)':34s} {res['candidate_oracle']:6.2f}")
        c = res["changed"]
        print(f"  Đổi đáp án so với Base 1: {c['n']} câu | tốt hơn {c['better']} | tệ hơn {c['worse']}")

        # Kiểm định chéo 5 phần trên val (+ dev100): chọn tham số trên tập lớn hơn dev100 nhiều lần
        cv = vs.cross_validate(val, rows_val, src, k=5, extra_records=dev, extra_rows=rows_dev)
        ci = vs.bootstrap_diff(val, cv["preds"], {r["question_id"]: r["base1"] for r in rows_val})
        summary[src]["cv5"] = {"acc": cv["acc"], "params": cv["params"], "vs_base1": ci}
        print(f"  {'Kiểm định chéo 5 phần (val + dev100)':34s} {cv['acc']:6.2f}  ({ci['diff']:+.2f}, "
              f"khoảng tin cậy 95% [{ci['ci95'][0]:+.2f}, {ci['ci95'][1]:+.2f}])")
        print(f"    tham số chọn ở từng phần: {cv['params']}")

        qtext = {r["question_id"]: r["question"] for r in val}
        for label, cond in (("tốt hơn", lambda x: x["acc"] > x["base1_acc"]),
                            ("tệ hơn", lambda x: x["acc"] < x["base1_acc"])):
            ex = [x for x in res["per_question"] if cond(x)][:6]
            if ex:
                print(f"  Ví dụ {label}:")
                for x in ex:
                    print(f"    {qtext[x['question_id']][:50]:52s} {x['base1'][:18]:>18s} -> {x['pred'][:20]}")
        print()

    path = RESULTS / f"{args.tag}_summary.json"
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Đã ghi {path}")


if __name__ == "__main__":
    main()
