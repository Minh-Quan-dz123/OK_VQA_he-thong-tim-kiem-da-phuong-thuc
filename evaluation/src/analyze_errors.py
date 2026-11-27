"""
analyze_errors.py — Phân tích lỗi: điểm bị mất nằm ở ĐÂU?
=========================================================

Đọc file kết quả do evaluate_vqa.py tạo (evaluation/results/<name>_<split>.json) và bộ
đánh giá chuẩn, rồi trả lời 3 câu hỏi:

1. Mỗi câu thuộc loại nào?
       đúng hẳn  : acc_official = 1
       một phần  : 0 < acc < 1   (trùng ít người, thường là đáp án "thiểu số")
       sai hẳn   : acc = 0

2. Câu sai hẳn sai THEO KIỂU GÌ? (so câu trả lời với đáp án của người, sau chuẩn hóa)

   | Nhóm            | Quy tắc nhận diện                                        | Ví dụ (đáp án người)            |
   |-----------------|----------------------------------------------------------|---------------------------------|
   | rong            | câu trả lời rỗng                                         | ""                              |
   | khac_khoang_trang| bỏ hết khoảng trắng thì GIỐNG một đáp án                | sheepdog  (sheep dog)           |
   | dai_hon         | câu trả lời CHỨA trọn một đáp án, thêm từ khác           | time and love  (love)           |
   | ngan_hon        | một đáp án CHỨA trọn câu trả lời, đáp án dài hơn         | dog  (sheep dog)                |
   | chung_tu        | có chung ít nhất một từ với một đáp án (nhưng không thuộc nhóm trên) | brown bear (black bear) |
   | sai_han         | không có từ nào chung với bất kỳ đáp án nào              | horse  (zebra)                  |

   "dai_hon", "ngan_hon", "khac_khoang_trang" thường là "ĐÚNG Ý, SAI CHỮ": model biết đáp án
   nhưng diễn đạt khác người. "sai_han" mới là chỗ thiếu kiến thức hoặc nhìn nhầm ảnh.

   Đây là quy tắc ƯỚC LƯỢNG bằng so khớp chữ, không hiểu nghĩa: "fox" và "wolf" không
   có chữ chung nên vào "sai_han", dù khá gần nghĩa. Dùng để thấy XU HƯỚNG, rồi đọc ví dụ
   để kiểm chứng.

3. Model yếu ở DẠNG CÂU HỎI nào? (nhóm theo vài từ đầu câu: "what type", "where", "how many"...)

Điểm bị mất của một nhóm = Σ (1 − acc) của các câu trong nhóm, quy ra % trên TOÀN BỘ số câu.
Cộng điểm mất của mọi nhóm + điểm đạt được = 100%.

Cách chạy (ở thư mục gốc repo, venv nào cũng được):
    python evaluation/src/analyze_errors.py --name base1 --split val
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

from vqa_metric import normalize_answer

ROOT = Path(__file__).resolve().parents[2]

# Dạng câu hỏi: xét theo THỨ TỰ, khớp mẫu nào trước thì nhận mẫu đó
QUESTION_TYPES = [
    ("what type/kind/breed", ("what type", "what kind", "what breed", "what species", "which type", "which kind", "which breed")),
    ("what color", ("what color", "what colour")),
    ("how many / how much", ("how many", "how much")),
    ("how long / how old / how fast...", ("how long", "how old", "how fast", "how big", "how tall", "how heavy", "how far")),
    ("where", ("where",)),
    ("why", ("why",)),
    ("who / whose", ("who", "whose")),
    ("when / what time / what year", ("when", "what time", "what year", "what season", "what month")),
    ("có/không (is, are, does, can...)", ("is ", "are ", "does ", "do ", "can ", "was ", "will ", "would ", "could ")),
    ("what / which (khác)", ("what", "which")),
]


def question_type(question: str) -> str:
    """Gán dạng câu hỏi theo vài từ đầu tiên (chữ thường)."""
    q = question.lower().strip()
    for name, prefixes in QUESTION_TYPES:
        if q.startswith(prefixes):   # startswith nhận một tuple: khớp BẤT KỲ phần tử nào
            return name
    return "khác"


def error_kind(pred_norm: str, gts: set[str]) -> str:
    """Phân loại một câu SAI HẲN (acc = 0) theo bảng ở đầu file.

    pred_norm : câu trả lời đã chuẩn hóa
    gts       : tập đáp án của người đã chuẩn hóa (gồm cả dạng answer và raw_answer)
    """
    if not pred_norm:
        return "rong"
    p_words = pred_norm.split()
    nospace = pred_norm.replace(" ", "")
    if any(g.replace(" ", "") == nospace for g in gts):
        return "khac_khoang_trang"

    def contains(longer: list[str], shorter: list[str]) -> bool:
        """longer có chứa shorter như một CỤM TỪ liên tiếp không ("time and love" chứa "love")."""
        n = len(shorter)
        return any(longer[i:i + n] == shorter for i in range(len(longer) - n + 1))

    if any(contains(p_words, g.split()) for g in gts if len(g.split()) < len(p_words)):
        return "dai_hon"
    if any(contains(g.split(), p_words) for g in gts if len(g.split()) > len(p_words)):
        return "ngan_hon"
    if any(set(p_words) & set(g.split()) for g in gts):
        return "chung_tu"
    return "sai_han"


def main() -> int:
    ap = argparse.ArgumentParser(description="Phân tích lỗi một thí nghiệm VQA")
    ap.add_argument("--name", default="base1")
    ap.add_argument("--split", default="val")
    ap.add_argument("--examples", type=int, default=6, help="số ví dụ in ra cho mỗi nhóm")
    args = ap.parse_args()

    res_path = ROOT / "evaluation" / "results" / f"{args.name}_{args.split}.json"
    if not res_path.exists():
        raise SystemExit(f"Không thấy {res_path}: chạy evaluate_vqa.py trước")
    per_q = json.loads(res_path.read_text(encoding="utf-8"))["per_question"]
    eval_path = ROOT / "data" / "processed" / "eval" / f"okvqa_animals_{args.split}.jsonl"
    records = {r["question_id"]: r for r in map(json.loads, eval_path.open(encoding="utf-8"))}
    n = len(per_q)

    # ---------------- 1 + 2: loại câu và kiểu lỗi ----------------
    groups: dict[str, list[dict]] = defaultdict(list)
    for x in per_q:
        r = records[x["question_id"]]
        gts = {normalize_answer(a) for a in r["answers"] + r["raw_answers"]}
        if x["acc_official"] == 1:
            kind = "dung_han"
        elif x["acc_official"] > 0:
            kind = "mot_phan"
        else:
            kind = "sai:" + error_kind(x["pred_norm"], gts)
        groups[kind].append({**x, "answers": r["answers"]})

    total_acc = sum(x["acc_official"] for x in per_q)
    print(f"Tổng {n} câu | điểm official = {100 * total_acc / n:.2f}%\n")
    print(f"{'Nhóm':24s} {'số câu':>7s} {'% câu':>7s} {'điểm MẤT (%)':>13s}")
    order = ["dung_han", "mot_phan", "sai:khac_khoang_trang", "sai:dai_hon", "sai:ngan_hon",
             "sai:chung_tu", "sai:sai_han", "sai:rong"]
    summary = {}
    for k in order:
        rows = groups.get(k, [])
        lost = 100 * sum(1 - x["acc_official"] for x in rows) / n
        summary[k] = {"n": len(rows), "pct_questions": round(100 * len(rows) / n, 1), "points_lost": round(lost, 2)}
        print(f"{k:24s} {len(rows):7d} {100 * len(rows) / n:6.1f}% {lost:12.2f}")

    # ---------------- 3: theo dạng câu hỏi ----------------
    by_type: dict[str, list[float]] = defaultdict(list)
    for x in per_q:
        by_type[question_type(x["question"])].append(x["acc_official"])
    print(f"\n{'Dạng câu hỏi':34s} {'số câu':>7s} {'official':>9s}")
    type_summary = {}
    for t, accs in sorted(by_type.items(), key=lambda kv: -len(kv[1])):
        type_summary[t] = {"n": len(accs), "vqa_accuracy_official": round(100 * sum(accs) / len(accs), 2)}
        print(f"{t:34s} {len(accs):7d} {100 * sum(accs) / len(accs):8.1f}%")

    # ---------------- Ví dụ từng nhóm lỗi ----------------
    examples = {}
    for k in order[1:]:
        rows = groups.get(k, [])[: args.examples]
        if not rows:
            continue
        examples[k] = [{"question": x["question"], "prediction": x["prediction"],
                        "answers": sorted(set(x["answers"]), key=x["answers"].count, reverse=True)} for x in rows]
        print(f"\n--- {k} ---")
        for e in examples[k]:
            print(f"  Q: {e['question']}\n     model: {e['prediction']!r} | người: {e['answers']}")

    out = ROOT / "evaluation" / "results" / f"{args.name}_{args.split}_errors.json"
    out.write_text(json.dumps({"groups": summary, "question_types": type_summary, "examples": examples},
                              indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nĐã lưu -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())