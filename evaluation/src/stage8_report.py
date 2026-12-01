"""
stage8_report.py — Chấm lại TOÀN BỘ kết quả chặng 8 trên laptop và ghi bảng tổng hợp.
=====================================================================================

Notebook Kaggle đã in điểm, nhưng file này CHẤM LẠI từ đầu bằng file đáp án gốc trên laptop,
không tin vào con số in trên Kaggle. Giống chặng 7: Kaggle chỉ sinh câu trả lời, chấm điểm làm
ở một nơi duy nhất (vqa_metric.py) để mọi thí nghiệm đi qua cùng một thước đo.

Đầu vào: data/kaggle/stage8_output/ (tải từ Kaggle)
    base1_dev100.jsonl, dev100_<cấu hình>.jsonl     Phần A: lưới cấu hình trên dev100
    base1conf_val.jsonl, stage8_<src>_val.jsonl      Phần B: val
    stage8_run_meta.json                             cấu hình thắng do notebook chọn

Đầu ra: evaluation/results/
    stage8_summary.json            bảng dev100, bảng val, chính sách gating và điểm
    stage8_gating_<src>_val.json   điểm từng câu của hệ thống cuối (có trường "used": base1/rag),
                                   cùng định dạng với base1_val.json để phân tích lỗi tiếp

Cách chạy (ở thư mục gốc repo, venv nào cũng được vì chỉ dùng thư viện chuẩn):
    python evaluation/src/stage8_report.py                      # kết quả Qwen 3B (chặng 8)
    python evaluation/src/stage8_report.py --in-dir data/kaggle/stage9_output --tag stage9_7b
                                                                # kết quả Qwen 7B (chặng 9)
--tag đặt tên file kết quả, nên chấm 7B không ghi đè kết quả 3B.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

import gating  # noqa: E402
from vqa_metric import evaluate  # noqa: E402

ROOT = SRC.parents[1]
IN_DIR = ROOT / "data" / "kaggle" / "stage8_output"
EVAL_DIR = ROOT / "data" / "processed" / "eval"
RESULTS = ROOT / "evaluation" / "results"


def read_jsonl(path: Path) -> list[dict]:
    """Đọc file JSONL thành list dict (bỏ dòng trống). Thiếu file thì dừng, báo rõ tên file."""
    if not path.exists():
        raise SystemExit(f"Không thấy {path}: đã tải đủ output chặng 8 từ Kaggle chưa?")
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def by_qid(rows: list[dict]) -> dict:
    """list dòng kết quả -> dict question_id -> dòng."""
    return {r["question_id"]: r for r in rows}


def acc(records: list[dict], rows: list[dict]) -> dict:
    """Điểm official + tỉ lệ câu dài (model "viết văn") của một file kết quả."""
    s = evaluate(records, {r["question_id"]: r["prediction"] for r in rows})["summary"]
    long_rate = 100 * sum(len((r["prediction"] or "").split()) > gating.LONG_WORDS for r in rows) / len(rows)
    return {"acc": s["vqa_accuracy_official"], "long_rate": round(long_rate, 1)}


def main() -> None:
    """Chấm dev100, val, gating; in bảng và ghi file kết quả.

    Hai notebook chặng 8 (Qwen 3B) và chặng 9 (Qwen 7B) ghi output CÙNG tên file và cùng cấu trúc
    stage8_run_meta.json, nên một script chấm được cả hai; chỉ khác thư mục đầu vào và tên đầu ra.
    """
    ap = argparse.ArgumentParser(description="Chấm lại kết quả chặng 8/9 trên laptop")
    ap.add_argument("--in-dir", default=str(IN_DIR), help="thư mục chứa output tải từ Kaggle")
    ap.add_argument("--tag", default="stage8", help="tiền tố tên file kết quả trong evaluation/results")
    args = ap.parse_args()
    in_dir = Path(args.in_dir)
    if not in_dir.is_absolute():
        in_dir = ROOT / in_dir
    meta_path = in_dir / "stage8_run_meta.json"
    if not meta_path.exists():
        raise SystemExit(f"Không thấy {meta_path}: đã tải đủ output từ Kaggle chưa?")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("model_id"):
        print(f"Model: {meta['model_id']} (revision {meta.get('revision', '?')})")
    grid = meta["config"]["grid"]
    best = meta["best_config"]
    dev = read_jsonl(EVAL_DIR / "okvqa_animals_dev100.jsonl")
    val = read_jsonl(EVAL_DIR / "okvqa_animals_val.jsonl")

    # --- Phần A: dev100 ---
    base_dev = read_jsonl(in_dir / "base1_dev100.jsonl")
    dev_table = {"base1": acc(dev, base_dev)}
    for g in grid:
        dev_table[g["name"]] = acc(dev, read_jsonl(in_dir / f"dev100_{g['name']}.jsonl"))
    print(f"{'dev100':15s} | {'acc':>6s} | {'vs base1':>8s} | {'% dài':>5s}")
    for name, s in dev_table.items():
        mark = "  <- thắng" if name == best["name"] else ""
        print(f"{name:15s} | {s['acc']:6.2f} | {s['acc'] - dev_table['base1']['acc']:+8.2f} | {s['long_rate']:5.1f}{mark}")

    # --- Phần B + C: val và gating ---
    base_val = read_jsonl(in_dir / "base1conf_val.jsonl")
    val_table = {"base1": acc(val, base_val)}
    gating_table, fallback_table = {}, {}
    for src in meta["config"]["val_sources"]:
        rag_val = read_jsonl(in_dir / f"stage8_{src}_val.jsonl")
        val_table[src] = acc(val, rag_val)
        # Chính sách chọn trên dev100: dùng đúng file dev100 notebook đã dùng (cùng nguồn, cùng prompt)
        dev_file = (in_dir / f"dev100_{best['name']}.jsonl" if best["source"] == src
                    else in_dir / f"dev100_{src}_{best['name']}.jsonl")
        policy = gating.tune(dev, by_qid(base_dev), by_qid(read_jsonl(dev_file)))
        res = gating.evaluate_policy(val, by_qid(base_val), by_qid(rag_val), policy)
        out = RESULTS / f"{args.tag}_gating_{src}_val.json"
        out.write_text(json.dumps(res["evaluation"], indent=2, ensure_ascii=False), encoding="utf-8")
        gating_table[src] = {"policy": policy, **{k: v for k, v in res.items() if k != "evaluation"}}
        # Chặng 11: luật hậu xử lý (không có tham số nên không cần chọn trên dev100)
        fallback_table[src] = gating.evaluate_fallback(val, by_qid(base_val), by_qid(rag_val))

    print(f"\n{'val (' + str(len(val)) + ' câu)':28s} | {'acc':>6s} | {'vs base1':>8s}")
    b1 = val_table["base1"]["acc"]
    print(f"{'Base 1 (không context)':28s} | {b1:6.2f} | {0:+8.2f}")
    for src, s in val_table.items():
        if src != "base1":
            print(f"{src + ' + prompt mới':28s} | {s['acc']:6.2f} | {s['acc'] - b1:+8.2f}")
    for src, g in gating_table.items():
        print(f"{src + ' + prompt mới + gating':28s} | {g['acc']:6.2f} | {g['acc'] - b1:+8.2f}"
              f"   (dùng context ở {g['rag_share']}% câu, oracle {g['oracle_acc']:.2f})")

    for src, f in fallback_table.items():
        print(f"{src + ' + prompt mới + hậu xử lý':28s} | {f['acc']:6.2f} | {f['acc'] - b1:+8.2f}"
              f"   (dùng context ở {f['rag_share']}% câu, lý do quay về Base 1: {f['reasons']})")

    summary = {"best_config": best, "dev100": dev_table, "val": val_table, "gating": gating_table,
               "fallback": fallback_table}
    path = RESULTS / f"{args.tag}_summary.json"
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"\nĐã ghi {path} và {len(gating_table)} file {args.tag}_gating_<src>_val.json")


if __name__ == "__main__":
    main()
