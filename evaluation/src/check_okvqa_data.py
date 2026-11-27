"""
check_okvqa_data.py — Kiểm tra bộ câu hỏi OK-VQA động vật (output chặng 1) trước khi dùng cho VQA.
=================================================================================================

Vì sao cần kiểm tra trước?
    Mọi điểm số ở chặng 5–7 đều tính trên bộ dữ liệu này. Dữ liệu có lỗi (thiếu ảnh,
    thiếu đáp án, trùng câu giữa train và val...) thì mọi con số phía sau đều sai, mà
    rất khó phát hiện. Giống kiểm tra nguyên liệu trước khi nấu: phát hiện trứng hỏng
    lúc còn trong giỏ rẻ hơn nhiều so với lúc món ăn đã lên đĩa.

Đầu vào (định dạng chặng 1 tạo ra: một list, mỗi phần tử một câu hỏi):
    {"question_id": 949225, "image_id": 94922, "split": "val", "question_type": "eight",
     "question": "...", "answers": ["mouth", ... 10 chuỗi]}

Script kiểm tra 8 điểm:
    1. Cấu trúc     : đủ trường, đúng kiểu, mỗi câu đúng 10 đáp án
    2. Trùng lặp    : question_id không trùng trong một tập và giữa train/val
    3. Nhất quán    : trường split khớp tên file; question_type đều là "eight"
    4. Ảnh          : file ảnh COCO có tồn tại; giải thích vì sao số ảnh < số câu hỏi
    5. Nguồn đáp án : 10 đáp án lấy từ trường "answer" hay "raw_answer" của file gốc
    6. Thực vật     : ước lượng còn bao nhiêu câu về cây cối (corpus chỉ có động vật)
    7. Thống kê     : đáp án phổ biến, độ dài đáp án
    8. Trần điểm    : điểm VQA tối đa có thể đạt (kể cả khi model trả lời hoàn hảo)

Chỉ dùng thư viện có sẵn của Python, nên chạy được trong BẤT KỲ venv nào.

Cách chạy (ở thư mục gốc repo):
    python evaluation/src/check_okvqa_data.py
Kết quả in ra màn hình và lưu vào evaluation/results/okvqa_data_check.json
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

# evaluation/src/check_okvqa_data.py -> parents[2] = thư mục gốc repo
ROOT = Path(__file__).resolve().parents[2]
OKVQA_DIR = ROOT / "data" / "raw" / "okvqa"
COCO_DIR = ROOT / "data" / "raw" / "coco"
SPLITS = ("train", "val")
REQUIRED = {"question_id": int, "image_id": int, "split": str,
            "question_type": str, "question": str, "answers": list}

# Từ khóa gợi ý câu hỏi về THỰC VẬT. Đây chỉ là ước lượng thô:
# "tree" có thể xuất hiện trong câu hỏi về động vật ("what animal lives in this tree?").
# Vì vậy script chỉ ĐẾM và IN VÍ DỤ để bạn tự xem, không tính là lỗi.
PLANT_WORDS = {"plant", "plants", "flower", "flowers", "tree", "trees", "leaf", "leaves",
               "fruit", "fruits", "vegetable", "vegetables", "grass", "bush", "shrub",
               "mushroom", "cactus", "seed", "seeds", "bloom", "petal", "petals", "vine"}


def image_path(split: str, image_id: int) -> Path:
    """Đường dẫn ảnh COCO từ image_id: đệm số 0 cho đủ 12 chữ số.

    Ví dụ: ("val", 94922) -> data/raw/coco/val2014/COCO_val2014_000000094922.jpg
    :012d nghĩa là in số nguyên, đệm số 0 bên trái cho đủ 12 chữ số.
    """
    return COCO_DIR / f"{split}2014" / f"COCO_{split}2014_{image_id:012d}.jpg"


def load_split(split: str) -> list[dict]:
    """Đọc file okvqa_animals_<split>.json (là một list các câu hỏi)."""
    path = OKVQA_DIR / f"okvqa_animals_{split}.json"
    if not path.exists():
        raise SystemExit(f"Không thấy {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise SystemExit(f"{path.name}: cần là list, nhận được {type(data).__name__}")
    return data


def check_structure(split: str, items: list[dict], errors: list[str]) -> None:
    """Kiểm tra 1 và 3: đủ trường, đúng kiểu, đúng 10 đáp án, split và question_type khớp.

    Mỗi lỗi được ghi vào danh sách errors (tối đa 5 lỗi mỗi loại, để màn hình không
    bị ngập nếu cả file sai cùng một kiểu).
    """
    shown = Counter()   # đếm số lỗi đã in theo từng loại

    def err(kind: str, msg: str) -> None:
        shown[kind] += 1
        if shown[kind] <= 5:
            errors.append(f"[{split}] {msg}")

    for i, q in enumerate(items):
        for field, typ in REQUIRED.items():
            if field not in q:
                err("missing", f"mẫu #{i} thiếu trường '{field}'")
            elif not isinstance(q[field], typ):
                err("type", f"mẫu #{i} trường '{field}' có kiểu {type(q[field]).__name__}, cần {typ.__name__}")
        answers = q.get("answers", [])
        if len(answers) != 10:
            err("n_answers", f"question_id {q.get('question_id')} có {len(answers)} đáp án (cần 10)")
        if any(not isinstance(a, str) or not a.strip() for a in answers):
            err("empty_answer", f"question_id {q.get('question_id')} có đáp án rỗng/không phải chuỗi")
        if q.get("split") != split:
            err("split", f"question_id {q.get('question_id')} có split='{q.get('split')}' nhưng nằm trong file {split}")
        if q.get("question_type") != "eight":
            err("qtype", f"question_id {q.get('question_id')} có question_type='{q.get('question_type')}'")
    for kind, n in shown.items():
        if n > 5:
            errors.append(f"[{split}] ... và {n - 5} lỗi '{kind}' nữa")


def check_images(split: str, items: list[dict], errors: list[str]) -> dict:
    """Kiểm tra 4: ảnh có tồn tại không, và mỗi ảnh có bao nhiêu câu hỏi.

    Nếu ảnh nào cũng "thiếu", nhiều khả năng do tên file khác quy ước
    COCO_<split>2014_<12 chữ số>.jpg, nên in thử vài tên file thật để so.
    """
    ids = [q["image_id"] for q in items]
    unique = sorted(set(ids))
    missing = [i for i in unique if not image_path(split, i).exists()]
    per_image = Counter(ids)                       # image_id -> số câu hỏi về ảnh đó
    multi = {i: n for i, n in per_image.items() if n > 1}

    if missing:
        errors.append(f"[{split}] THIẾU {len(missing)}/{len(unique)} ảnh, ví dụ: {image_path(split, missing[0]).name}")
        if len(missing) == len(unique):
            folder = COCO_DIR / f"{split}2014"
            sample = [p.name for p in list(folder.glob("*"))[:3]] if folder.exists() else "thư mục không tồn tại"
            errors.append(f"[{split}] Mọi ảnh đều thiếu, có thể sai quy ước tên. Tên file thật: {sample}")
    return {
        "questions": len(items),
        "unique_images": len(unique),
        "missing_images": len(missing),
        "images_with_multiple_questions": len(multi),
        "example_multi": dict(list(multi.items())[:3]),
    }


def detect_answer_source(split: str, items: list[dict]) -> dict:
    """Kiểm tra 5: 10 đáp án lấy từ trường nào trong file annotations GỐC.

    OK-VQA v1.1 có 2 trường cho mỗi đáp án:
        raw_answer : người gõ nguyên văn    (ví dụ "racing")
        answer     : đã rút về gốc từ       (ví dụ "race")
    So danh sách 10 đáp án của mỗi câu với cả hai dạng trong file gốc, đếm xem
    khớp dạng nào nhiều hơn. Kết quả quyết định cách chấm điểm ở buổi 4.
    """
    path = OKVQA_DIR / f"mscoco_{split}2014_annotations.json"
    if not path.exists():
        return {"status": f"không thấy {path.name}, bỏ qua kiểm tra này"}
    original = {a["question_id"]: a for a in json.loads(path.read_text(encoding="utf-8"))["annotations"]}

    counts = Counter()
    examples = []   # vài câu mà 2 dạng KHÁC nhau, để thấy tận mắt
    for q in items:
        ann = original.get(q["question_id"])
        if ann is None:
            counts["not_in_original"] += 1
            continue
        processed = [a["answer"] for a in ann["answers"]]
        raw = [a.get("raw_answer", a["answer"]) for a in ann["answers"]]
        mine = q["answers"]
        if processed == raw:
            counts["both_forms_identical"] += 1     # 2 dạng giống nhau, không phân biệt được
        elif mine == processed:
            counts["matches_answer"] += 1
            if len(examples) < 3:
                examples.append({"question": q["question"], "answer": processed[:3], "raw_answer": raw[:3]})
        elif mine == raw:
            counts["matches_raw_answer"] += 1
        else:
            counts["matches_neither"] += 1
    return {"counts": dict(counts), "examples_where_forms_differ": examples}


def plant_questions(items: list[dict]) -> dict:
    """Kiểm tra 6: đếm câu hỏi có từ khóa thực vật (ước lượng thô, xem chú thích PLANT_WORDS)."""
    hits = []
    for q in items:
        words = {w.strip("?,.!'\"").lower() for w in q["question"].split()}
        if words & PLANT_WORDS:          # & = phần giao của hai tập hợp
            hits.append(q)
    return {"count": len(hits), "examples": [f"{q['question']} -> {q['answers'][0]}" for q in hits[:8]]}


def answer_stats(items: list[dict]) -> dict:
    """Kiểm tra 7 và 8: thống kê đáp án và "trần điểm".

    Trần điểm: giả sử model luôn trả lời đúng đáp án ĐƯỢC NHIỀU NGƯỜI CHỌN NHẤT. Khi đó

        Acc(câu i) = min(1, số người chọn đáp án phổ biến nhất / 3)

    Nếu 10 người trả lời 10 kiểu khác nhau thì kể cả trả lời "hoàn hảo" cũng chỉ
    được 1/3 điểm. Trung bình trên mọi câu chính là điểm TỐI ĐA hệ thống có thể đạt,
    giúp đặt kỳ vọng đúng khi đọc điểm số.
    """
    all_answers = Counter()
    top_counts = []
    n_unique = []
    for q in items:
        c = Counter(a.strip().lower() for a in q["answers"])
        all_answers.update(c)
        top_counts.append(c.most_common(1)[0][1])
        n_unique.append(len(c))
    ceiling = sum(min(1.0, n / 3) for n in top_counts) / len(top_counts)
    return {
        "upper_bound_vqa_accuracy": round(ceiling * 100, 2),
        "questions_with_full_agreement_10_of_10": sum(1 for n in top_counts if n == 10),
        "questions_where_top_answer_has_lt_3_votes": sum(1 for n in top_counts if n < 3),
        "avg_distinct_answers_per_question": round(sum(n_unique) / len(n_unique), 2),
        "avg_answer_words": round(sum(len(a.split()) for a in all_answers.elements()) / sum(all_answers.values()), 2),
        "most_common_answers": all_answers.most_common(15),
    }


def main() -> int:
    errors: list[str] = []
    report: dict = {}
    data = {s: load_split(s) for s in SPLITS}

    for split, items in data.items():
        check_structure(split, items, errors)
        qids = [q["question_id"] for q in items]
        dup = len(qids) - len(set(qids))
        if dup:
            errors.append(f"[{split}] có {dup} question_id bị trùng")
        report[split] = {
            "images": check_images(split, items, errors),
            "answer_source": detect_answer_source(split, items),
            "plant_like_questions": plant_questions(items),
            "answers": answer_stats(items),
        }

    # Kiểm tra 2 (phần giữa hai tập): không câu hỏi nào vừa ở train vừa ở val
    overlap = {q["question_id"] for q in data["train"]} & {q["question_id"] for q in data["val"]}
    report["train_val_overlap_question_ids"] = len(overlap)
    if overlap:
        errors.append(f"{len(overlap)} question_id xuất hiện ở CẢ train và val")
    report["errors"] = errors

    out = ROOT / "evaluation" / "results" / "okvqa_data_check.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nĐã lưu báo cáo -> {out}")
    print("\nDữ liệu đạt mọi kiểm tra bắt buộc" if not errors else f"\nCó {len(errors)} lỗi, xem mục 'errors'")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())