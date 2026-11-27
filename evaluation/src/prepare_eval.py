"""
prepare_eval.py — Tạo BỘ ĐÁNH GIÁ CHUẨN cho mọi thí nghiệm (chặng 5 → 7).
=======================================================================

Đầu vào:
    data/raw/okvqa/okvqa_animals_{train,val}.json      (chặng 1: đã lọc, chỉ có trường "answer")
    data/raw/okvqa/mscoco_{train,val}2014_annotations.json   (file gốc: có thêm "raw_answer")

Đầu ra (thư mục data/processed/eval/):
    okvqa_animals_val.jsonl     787 câu  — TẬP KIỂM TRA: mọi con số trong báo cáo lấy từ đây
    okvqa_animals_train.jsonl   1.355 câu
    okvqa_animals_dev100.jsonl  100 câu ngẫu nhiên từ train — TẬP THỬ: chỉnh prompt, gỡ lỗi
    eval_meta.json              ghi lại MỌI quyết định xử lý dữ liệu (để viết báo cáo, tái lập)

Mỗi dòng của file .jsonl:
    {"question_id": 949225, "image_id": 94922, "split": "val",
     "question": "Which part of this animal ...?",
     "image_file": "COCO_val2014_000000094922.jpg",
     "image_path": "data/raw/coco/val2014/COCO_val2014_000000094922.jpg",
     "answers":     ["mouth", ...],      <- dạng đã rút gốc từ (trường "answer" của OK-VQA)
     "raw_answers": ["mouth", ...],      <- dạng nguyên văn, CÙNG THỨ TỰ với answers
     "n_answers": 10,
     "plant_like": false}

Ba quyết định đã chốt (ghi cả vào eval_meta.json):
    1. Giữ CẢ answer lẫn raw_answer. Khi chấm, một người được tính là "trùng" nếu câu
       trả lời khớp answer HOẶC raw_answer của người đó  -> không oan "horns" và "horn".
    2. Giữ nguyên mọi câu (kể cả câu nghi về thực vật), chỉ GẮN CỜ plant_like để phân tích riêng.
    3. Bỏ đáp án rỗng (cả hai dạng đều rỗng từ file gốc). Câu đó còn ít hơn 10 đáp án,
       công thức min(1, n/3) vẫn đúng.

Vì sao answers và raw_answers lưu thành 2 list song song (cùng thứ tự)?
    Phần tử thứ j của mỗi list là của CÙNG MỘT người gán nhãn. Khi chấm, ta ghép
    lại bằng zip(answers, raw_answers) để xét từng người. Giống bảng điểm có 2 cột
    "đáp án chuẩn hóa" và "đáp án gốc", mỗi hàng là một người.

image_path dùng dấu "/" (không dùng "\\" của Windows) và tính TƯƠNG ĐỐI từ gốc repo, để
file chạy được trên cả Windows lẫn Kaggle (Linux). Trên Kaggle chỉ cần image_file
ghép với thư mục ảnh ở đó.

Cách chạy (ở thư mục gốc repo, venv nào cũng được):
    python evaluation/src/prepare_eval.py
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

# Dùng lại các hàm/hằng đã viết ở script kiểm tra, để hai script chắc chắn cùng quy tắc
from check_okvqa_data import OKVQA_DIR, PLANT_WORDS, ROOT, image_path, load_split

OUT_DIR = ROOT / "data" / "processed" / "eval"
DEV_SIZE = 100
DEV_SEED = 2026   # cố định "hạt giống" ngẫu nhiên: chạy lại bao nhiêu lần cũng ra đúng 100 câu đó


def load_raw_answers(split: str) -> dict[int, list[tuple[str, str]]]:
    """Đọc file annotations GỐC, trả về: question_id -> [(answer, raw_answer), ... 10 cặp].

    Mỗi cặp là của MỘT người gán nhãn. Có raw_answer thì lấy, không có (hiếm)
    thì dùng lại answer.
    """
    path = OKVQA_DIR / f"mscoco_{split}2014_annotations.json"
    if not path.exists():
        raise SystemExit(f"Không thấy {path}: cần file annotations gốc để lấy raw_answer")
    anns = json.loads(path.read_text(encoding="utf-8"))["annotations"]
    return {a["question_id"]: [(x["answer"], x.get("raw_answer", x["answer"])) for x in a["answers"]]
            for a in anns}


def is_plant_like(question: str) -> bool:
    """Câu hỏi có chứa từ khóa thực vật không (ước lượng thô, xem PLANT_WORDS)."""
    words = {w.strip("?,.!'\"").lower() for w in question.split()}
    return bool(words & PLANT_WORDS)


def build_split(split: str, log: dict) -> list[dict]:
    """Ghép file đã lọc với annotations gốc, áp dụng 3 quyết định, trả về list bản ghi chuẩn.

    Kiểm tra chéo: danh sách "answer" trong file gốc phải TRÙNG với "answers" trong file
    đã lọc (buổi 2 đã xác nhận điều này). Lệch thì dừng, vì nghĩa là hai file không khớp
    nhau, ghép tiếp sẽ ra dữ liệu sai.
    """
    items = load_split(split)
    original = load_raw_answers(split)
    records, dropped = [], []

    for q in items:
        qid = q["question_id"]
        pairs = original.get(qid)
        if pairs is None:
            raise SystemExit(f"question_id {qid} không có trong annotations gốc")
        if [p[0] for p in pairs] != q["answers"]:
            raise SystemExit(f"question_id {qid}: đáp án file đã lọc khác file gốc")

        # Quyết định 3: bỏ cặp mà CẢ HAI dạng đều rỗng
        kept = [(a.strip(), r.strip()) for a, r in pairs if a.strip() or r.strip()]
        if len(kept) < len(pairs):
            dropped.append({"question_id": qid, "removed": len(pairs) - len(kept)})
        if not kept:
            raise SystemExit(f"question_id {qid}: không còn đáp án nào sau khi bỏ ô rỗng")

        img = image_path(split, q["image_id"])
        if not img.exists():
            raise SystemExit(f"Thiếu ảnh {img}")

        records.append({
            "question_id": qid,
            "image_id": q["image_id"],
            "split": split,
            "question": q["question"].strip(),
            "image_file": img.name,
            # as_posix(): đổi "\\" thành "/" để đường dẫn dùng được trên cả Windows lẫn Linux
            "image_path": img.relative_to(ROOT).as_posix(),
            "answers": [a for a, _ in kept],
            "raw_answers": [r for _, r in kept],
            "n_answers": len(kept),
            "plant_like": is_plant_like(q["question"]),   # Quyết định 2: chỉ gắn cờ, không loại
        })

    # Sắp theo question_id: thứ tự cố định, dễ so sánh kết quả giữa các thí nghiệm
    records.sort(key=lambda r: r["question_id"])
    log[split] = {
        "questions": len(records),
        "questions_with_dropped_empty_answers": dropped,
        "plant_like_questions": sum(r["plant_like"] for r in records),
        "questions_where_raw_differs": sum(r["answers"] != r["raw_answers"] for r in records),
    }
    return records


def write_jsonl(path: Path, records: list[dict]) -> None:
    """Ghi mỗi bản ghi thành một dòng JSON. ensure_ascii=False giữ nguyên ký tự Unicode."""
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log: dict = {}
    data = {s: build_split(s, log) for s in ("train", "val")}

    for split, records in data.items():
        write_jsonl(OUT_DIR / f"okvqa_animals_{split}.jsonl", records)

    # Tập dev: 100 câu NGẪU NHIÊN từ train (không lấy từ val, để không "học tủ" đề thi).
    # random.Random(seed) tạo bộ sinh số ngẫu nhiên RIÊNG với hạt giống cố định,
    # nên lần nào chạy cũng chọn đúng 100 câu ấy.
    dev = random.Random(DEV_SEED).sample(data["train"], DEV_SIZE)
    dev.sort(key=lambda r: r["question_id"])
    write_jsonl(OUT_DIR / "okvqa_animals_dev100.jsonl", dev)

    meta = {
        "sources": {
            "filtered": "data/raw/okvqa/okvqa_animals_{split}.json (chặng 1, question_type == 'eight')",
            "raw_answers": "data/raw/okvqa/mscoco_{split}2014_annotations.json (OK-VQA v1.1 gốc)",
        },
        "decisions": {
            "answer_matching": "Một người gán nhãn được tính là trùng nếu câu trả lời (đã chuẩn hóa) "
                               "khớp 'answer' HOẶC 'raw_answer' của người đó. Acc = min(1, số người trùng / 3).",
            "plant_questions": "Giữ nguyên, gắn cờ plant_like (ước lượng bằng từ khóa) để phân tích riêng.",
            "empty_answers": "Bỏ đáp án mà cả answer lẫn raw_answer đều rỗng; câu hỏi giữ lại với ít đáp án hơn.",
            "test_set": "val (787 câu) — chỉ chạy khi đã chốt cấu hình",
            "dev_set": f"{DEV_SIZE} câu ngẫu nhiên từ train, seed={DEV_SEED} — dùng để chỉnh prompt/tham số",
        },
        "stats": log,
        "dev_question_ids": [r["question_id"] for r in dev],
    }
    (OUT_DIR / "eval_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    for name in ("okvqa_animals_train.jsonl", "okvqa_animals_val.jsonl", "okvqa_animals_dev100.jsonl"):
        n = sum(1 for _ in (OUT_DIR / name).open(encoding="utf-8"))
        print(f"{name:30s} {n:5d} câu")
    print(json.dumps(log, indent=2, ensure_ascii=False))
    print(f"\nĐã ghi bộ đánh giá -> {OUT_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())