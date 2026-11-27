"""
compare_vqa.py — Chẩn đoán VÌ SAO điểm VQA thay đổi khi thêm context (chặng 7).
==============================================================================

evaluate_vqa.py cho biết MỘT con số cho mỗi thí nghiệm. File này trả lời câu hỏi tiếp theo:
con số đó thay đổi VÌ ĐÂU? Nó đọc kết quả đã chấm của Base 1 và các thí nghiệm có context,
rồi tách ra 4 góc nhìn:

| Phân tích              | Trả lời câu hỏi                                                       |
|------------------------|-----------------------------------------------------------------------|
| 1. Chuyển trạng thái   | So với Base 1: bao nhiêu câu ĐÚNG -> SAI, bao nhiêu câu SAI -> ĐÚNG?   |
| 2. Câu trả lời dài     | Bao nhiêu câu model "viết văn" (>= 4 từ) thay vì trả lời ngắn?         |
|                        | Nhóm này mất bao nhiêu điểm?                                          |
| 3. Tách theo retrieval | Khi top 5 CÓ đáp án / KHÔNG có đáp án: VQA đạt bao nhiêu, so với       |
|                        | chính Base 1 trên CÙNG nhóm câu đó?                                   |
| 4. Bị context lừa      | Câu Base 1 đúng, thí nghiệm sai, và câu trả lời sai lại NẰM TRONG      |
|                        | context: model đã bỏ điều nó nhìn thấy để chép theo đoạn văn           |

Định nghĩa "đúng" (để đếm chuyển trạng thái): acc_official >= 0.5, tức khoảng 2 người chấm
trở lên đồng ý. Đây là ngưỡng để ĐẾM câu cho dễ hiểu; điểm trung bình vẫn tính bằng
acc_official đầy đủ như evaluate_vqa.py.

Phân tích 3 dùng ĐÚNG hàm của retrieval_metric.py (answer_sets, first_hit_rank), nên "top 5
có đáp án" ở đây trùng định nghĩa với major@5 của evaluate_retrieval.py.

Đầu vào (phải chạy evaluate_vqa.py trước cho từng thí nghiệm):
    evaluation/results/<exp>_val.json                     điểm từng câu (per_question)
    data/kaggle/stage7_output/<exp>_val.jsonl             raw_output của từng thí nghiệm
    data/processed/contexts/contexts_<exp>_val.jsonl      5 đoạn context đã đưa cho VLM
    data/processed/eval/okvqa_animals_val.jsonl           đáp án

Đầu ra: in bảng ra màn hình + evaluation/results/stage7_comparison_val.json

Cách chạy (ở thư mục gốc repo):
    python evaluation/src/compare_vqa.py
    python evaluation/src/compare_vqa.py --examples 5      # in thêm ví dụ "bị context lừa"
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Callable

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

ROOT = SRC.parents[1]
RESULTS = ROOT / "evaluation" / "results"
EVAL_VAL = ROOT / "data" / "processed" / "eval" / "okvqa_animals_val.jsonl"
STAGE7_RAW = ROOT / "data" / "kaggle" / "stage7_output"
CONTEXT_DIR = ROOT / "data" / "processed" / "contexts"

EXPERIMENTS = ["base2", "base3", "base4", "adv1", "adv2"]
CORRECT = 0.5        # acc_official >= 0.5 thì coi là "đúng" khi đếm chuyển trạng thái
LONG_WORDS = 4       # raw_output từ 4 từ trở lên: model đang "viết văn"


# =============================================================================
# 1. Đọc dữ liệu
# =============================================================================
def read_jsonl(path: str | Path) -> list[dict]:
    """Đọc file JSONL thành danh sách dict, bỏ qua dòng trống."""
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_scores(name: str, split: str = "val") -> dict:
    """question_id -> phần tử per_question trong evaluation/results/<name>_<split>.json."""
    path = RESULTS / f"{name}_{split}.json"
    if not path.exists():
        raise SystemExit(f"LỖI: thiếu {path.name}. Chạy evaluate_vqa.py --pred ... --name {name} trước")
    return {q["question_id"]: q for q in json.loads(path.read_text(encoding="utf-8"))["per_question"]}


def load_raw(path: Path) -> dict:
    """question_id -> raw_output (câu VLM sinh ra, trước khi extract_answer cắt gọn)."""
    return {r["question_id"]: r.get("raw_output", r.get("prediction", "")) for r in read_jsonl(path)}


def context_text(ctx: dict) -> str:
    """Văn bản một đoạn context để dò đáp án: tiêu đề + nội dung (giống lúc chấm retrieval)."""
    return f"{ctx.get('title') or ''}\n{ctx['text']}"


# =============================================================================
# 2. Các phép đo trên từng câu (hàm thuần, test được không cần file)
# =============================================================================
def is_correct(score: dict) -> bool:
    """Câu được coi là đúng nếu acc_official >= CORRECT."""
    return score["acc_official"] >= CORRECT


def is_long(raw: str) -> bool:
    """Model trả lời dài (>= LONG_WORDS từ): dấu hiệu đang viết câu thay vì trả lời ngắn."""
    return len(raw.split()) >= LONG_WORDS


def in_context(pred_norm: str, contexts: list[dict], normalize: Callable[[str], str]) -> bool:
    """Câu trả lời (đã chuẩn hóa) có xuất hiện NGUYÊN CỤM trong một đoạn context không.

    So theo ranh giới từ (thêm khoảng trắng hai đầu), để "cat" không khớp nhầm với "category".
    """
    if not pred_norm:
        return False
    needle = f" {pred_norm} "
    return any(needle in f" {normalize(context_text(c))} " for c in contexts)


def mean(values: list[float]) -> float | None:
    """Trung bình theo phần trăm, làm tròn 2 chữ số; danh sách rỗng thì None."""
    return round(100 * sum(values) / len(values), 2) if values else None


# =============================================================================
# 3. Phân tích một thí nghiệm so với Base 1
# =============================================================================
def analyze(exp_scores: dict, base_scores: dict, exp_raw: dict, contexts: dict, records: dict,
            hit_fn: Callable[[dict, list[dict]], bool | None],
            normalize: Callable[[str], str]) -> tuple[dict, list[dict]]:
    """So một thí nghiệm có context với Base 1, trên đúng các câu có trong cả hai.

    Tham số:
        exp_scores, base_scores : question_id -> per_question (acc_official, pred_norm...)
        exp_raw                 : question_id -> raw_output của thí nghiệm
        contexts                : question_id -> 5 đoạn context đã đưa cho VLM
        records                 : question_id -> câu trong bộ đánh giá (answers...)
        hit_fn(record, ctx)     : True/False = top 5 có/không có đáp án major;
                                  None = câu không có đáp án major (bỏ khỏi phân tích 3)
        normalize               : hàm chuẩn hóa văn bản của retrieval_metric

    Trả về: (bảng thống kê, danh sách câu "bị context lừa" để in ví dụ)
    """
    qids = [q for q in records if q in exp_scores and q in base_scores]
    trans = {"dung_dung": 0, "dung_sai": 0, "sai_dung": 0, "sai_sai": 0}
    long_acc, short_acc, n_long = [], [], 0
    groups = {"co_dap_an": {"exp": [], "base1": []}, "khong_dap_an": {"exp": [], "base1": []}}
    fooled = []

    for q in qids:
        e, b = exp_scores[q], base_scores[q]
        ce, cb = is_correct(e), is_correct(b)
        trans[("dung" if cb else "sai") + "_" + ("dung" if ce else "sai")] += 1

        raw = exp_raw.get(q, e.get("prediction", ""))
        if is_long(raw):
            n_long += 1
            long_acc.append(e["acc_official"])
        else:
            short_acc.append(e["acc_official"])

        hit = hit_fn(records[q], contexts[q])
        if hit is not None:
            g = groups["co_dap_an" if hit else "khong_dap_an"]
            g["exp"].append(e["acc_official"])
            g["base1"].append(b["acc_official"])

        if cb and not ce and not is_long(raw) and in_context(e["pred_norm"], contexts[q], normalize):
            fooled.append({"question_id": q, "question": records[q]["question"],
                           "base1": b["prediction"], "exp": e["prediction"],
                           "top_answers": b.get("top_answers")})

    n = len(qids)
    stats = {
        "n": n,
        "acc_official": mean([exp_scores[q]["acc_official"] for q in qids]),
        "base1_acc_official": mean([base_scores[q]["acc_official"] for q in qids]),
        "transitions": trans,
        "long_answers": {
            "n": n_long, "rate": mean([1.0] * n_long + [0.0] * (n - n_long)),
            "acc_long": mean(long_acc), "acc_short": mean(short_acc),
        },
        "by_retrieval": {
            k: {"n": len(v["exp"]), "acc_exp": mean(v["exp"]), "acc_base1": mean(v["base1"]),
                "delta": (round(mean(v["exp"]) - mean(v["base1"]), 2) if v["exp"] else None)}
            for k, v in groups.items()
        },
        "fooled_by_context": {"n": len(fooled), "rate_of_base1_correct":
                              mean([1.0] * len(fooled) + [0.0] * (trans["dung_dung"] + trans["dung_sai"]
                                                                  - len(fooled)))},
    }
    return stats, fooled


# =============================================================================
# 4. In bảng
# =============================================================================
def print_tables(all_stats: dict) -> None:
    """In 4 bảng: điểm + chuyển trạng thái, câu dài, tách theo retrieval, bị lừa."""
    exps = list(all_stats)
    print("\n1. ĐIỂM VÀ CHUYỂN TRẠNG THÁI SO VỚI BASE 1 (đúng = acc_official >= 0.5)")
    print(f"{'thí nghiệm':10s} {'VQA':>7s} {'Base1':>7s} {'đúng->đúng':>11s} {'đúng->SAI':>10s} "
          f"{'sai->ĐÚNG':>10s} {'sai->sai':>9s}")
    for x in exps:
        s, t = all_stats[x], all_stats[x]["transitions"]
        print(f"{x:10s} {s['acc_official']:7.2f} {s['base1_acc_official']:7.2f} {t['dung_dung']:11d} "
              f"{t['dung_sai']:10d} {t['sai_dung']:10d} {t['sai_sai']:9d}")

    print(f"\n2. CÂU TRẢ LỜI DÀI (raw_output >= {LONG_WORDS} từ: model viết câu thay vì trả lời ngắn)")
    print(f"{'thí nghiệm':10s} {'số câu':>7s} {'tỷ lệ %':>8s} {'VQA câu dài':>12s} {'VQA câu ngắn':>13s}")
    for x in exps:
        lo = all_stats[x]["long_answers"]
        fmt = lambda v: f"{v:.2f}" if v is not None else "-"   # noqa: E731
        print(f"{x:10s} {lo['n']:7d} {fmt(lo['rate']):>8s} {fmt(lo['acc_long']):>12s} {fmt(lo['acc_short']):>13s}")

    print("\n3. TÁCH THEO RETRIEVAL (top 5 có đáp án major hay không), so với Base 1 trên CÙNG nhóm câu")
    print(f"{'thí nghiệm':10s} {'nhóm':13s} {'n':>5s} {'VQA':>7s} {'Base1':>7s} {'chênh':>7s}")
    for x in exps:
        for k, label in (("co_dap_an", "có đáp án"), ("khong_dap_an", "không đáp án")):
            g = all_stats[x]["by_retrieval"][k]
            if g["n"]:
                print(f"{x:10s} {label:13s} {g['n']:5d} {g['acc_exp']:7.2f} {g['acc_base1']:7.2f} {g['delta']:+7.2f}")

    print("\n4. BỊ CONTEXT LỪA (Base 1 đúng, thí nghiệm sai, câu trả lời sai nằm trong context)")
    print(f"{'thí nghiệm':10s} {'số câu':>7s} {'% trên số câu Base 1 đúng':>27s}")
    for x in exps:
        f = all_stats[x]["fooled_by_context"]
        print(f"{x:10s} {f['n']:7d} {f['rate_of_base1_correct']:27.2f}")


# =============================================================================
# 5. Chạy
# =============================================================================
def main() -> None:
    """Đọc mọi kết quả, phân tích từng thí nghiệm, in bảng và ghi JSON."""
    ap = argparse.ArgumentParser(description="Chẩn đoán thay đổi VQA khi thêm context")
    ap.add_argument("--experiments", default=",".join(EXPERIMENTS))
    ap.add_argument("--examples", type=int, default=0, help="số ví dụ 'bị context lừa' in ra mỗi thí nghiệm")
    args = ap.parse_args()

    from retrieval_metric import answer_sets, first_hit_rank, normalize_text

    records = {r["question_id"]: r for r in read_jsonl(EVAL_VAL)}

    def hit_fn(record: dict, ctx: list[dict]) -> bool | None:
        """True/False: top 5 có/không có đáp án major. None: câu không có đáp án major."""
        sets = answer_sets(record)
        if "major" not in sets:
            raise SystemExit(f"LỖI: answer_sets() trả về {list(sets)}, không có khóa 'major'")
        if not sets["major"]:
            return None
        return first_hit_rank([context_text(c) for c in ctx], sets["major"]) is not None

    base_scores = load_scores("base1")
    all_stats, all_fooled = {}, {}
    for exp in [e.strip() for e in args.experiments.split(",") if e.strip()]:
        contexts = {r["question_id"]: r["contexts"] for r in read_jsonl(CONTEXT_DIR / f"contexts_{exp}_val.jsonl")}
        stats, fooled = analyze(load_scores(exp), base_scores, load_raw(STAGE7_RAW / f"{exp}_val.jsonl"),
                                contexts, records, hit_fn, normalize_text)
        all_stats[exp], all_fooled[exp] = stats, fooled

    print_tables(all_stats)
    if args.examples:
        for exp, fooled in all_fooled.items():
            print(f"\n--- Ví dụ bị context lừa: {exp} ---")
            for f in fooled[:args.examples]:
                print(f"  {f['question']} | đáp án: {f['top_answers']} | Base 1: {f['base1']} | {exp}: {f['exp']}")

    out = RESULTS / "stage7_comparison_val.json"
    out.write_text(json.dumps({"definitions": {"correct": f"acc_official >= {CORRECT}",
                                               "long_answer": f"raw_output >= {LONG_WORDS} từ"},
                               "experiments": all_stats}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nĐã lưu -> {out}")


if __name__ == "__main__":
    main()
