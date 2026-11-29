"""
export_train_for_kaggle.py — Đóng gói CÂU HỎI + ẢNH của tập TRAIN để dùng trên Kaggle (chặng 10).
================================================================================================

Chặng 10 fine-tune LoRA cho Qwen2.5-VL-3B, cần dữ liệu train mà các Dataset cũ chưa có:
    okvqa-vqa-input (chặng 5) chỉ có ảnh của val + dev100 (~885 ảnh)
    -> thiếu ảnh của ~1.255 câu train còn lại

Gói này dùng cho HAI notebook:
    1. hyde-server/kaggle/okvqa_hyde_train.ipynb : sinh P_hypo + vector cho câu train (để retrieval)
    2. vqa-server/kaggle/okvqa_stage10_lora.ipynb : huấn luyện LoRA

Nội dung (data/kaggle/train_input/ rồi nén thành okvqa_train_input.zip):
    eval/okvqa_animals_train.jsonl   1.355 câu train (CÓ cả 100 câu dev100: notebook tự loại ra khi huấn luyện)
    images/COCO_train2014_*.jpg      ảnh của mọi câu train
    train_input.json                 file đánh dấu để notebook tìm ra Dataset này, kèm số câu, số ảnh

Vì sao giữ dev100 trong gói? dev100 được lấy từ train (prepare_eval.py). HyDE cần chạy cho cả
1.355 câu để retrieval đủ dữ liệu; còn notebook LoRA sẽ LOẠI dev100 khỏi dữ liệu huấn luyện,
để dev100 vẫn là tập "chưa từng thấy" dùng chọn epoch tốt nhất.

Cách chạy (ở thư mục gốc repo, venv nào cũng được vì chỉ dùng thư viện chuẩn):
    python vqa-server/tools/export_train_for_kaggle.py
Rồi upload okvqa_train_input.zip lên Kaggle thành Dataset tên okvqa-train-input.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = ROOT / "data" / "processed" / "eval"
OUT = ROOT / "data" / "kaggle" / "train_input"


def read_jsonl(path: Path) -> list[dict]:
    """Đọc file JSONL thành list dict (bỏ dòng trống)."""
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    """Kiểm tra dữ liệu train, chép câu hỏi + ảnh vào data/kaggle/train_input/ rồi nén zip.

    Kiểm tra trước khi chép:
        - file train tồn tại, question_id không trùng
        - dev100 nằm TRỌN trong train (đúng như prepare_eval.py đã tạo)
        - mọi ảnh đều có trên ổ đĩa (thiếu ảnh thì dừng, báo tên ảnh đầu tiên bị thiếu)
    """
    train_path = EVAL_DIR / "okvqa_animals_train.jsonl"
    dev_path = EVAL_DIR / "okvqa_animals_dev100.jsonl"
    if not train_path.exists():
        raise SystemExit(f"Không thấy {train_path}: chạy evaluation/src/prepare_eval.py trước")
    train = read_jsonl(train_path)
    ids = [r["question_id"] for r in train]
    if len(ids) != len(set(ids)):
        raise SystemExit("LỖI: question_id trong train bị trùng")
    dev_ids = {r["question_id"] for r in read_jsonl(dev_path)}
    if not dev_ids <= set(ids):
        raise SystemExit("LỖI: dev100 không nằm trọn trong train (kiểm tra lại prepare_eval.py)")

    missing = [r["image_path"] for r in train if not (ROOT / r["image_path"]).exists()]
    if missing:
        raise SystemExit(f"LỖI: thiếu {len(missing)} ảnh, ví dụ {missing[0]}. Tải lại ảnh COCO train ở chặng 1")

    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "eval").mkdir(parents=True)
    (OUT / "images").mkdir()
    shutil.copy2(train_path, OUT / "eval" / train_path.name)
    images = {(r["image_path"], r["image_file"]) for r in train}
    for rel, fname in sorted(images):
        shutil.copy2(ROOT / rel, OUT / "images" / fname)

    info = {"n_questions": len(train), "n_images": len(images), "n_dev100_inside": len(dev_ids),
            "note": "dev100 nằm trong train; notebook LoRA tự loại dev100 khỏi dữ liệu huấn luyện"}
    (OUT / "train_input.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")

    zip_path = shutil.make_archive(str(OUT.parent / "okvqa_train_input"), "zip", root_dir=OUT)
    print(json.dumps(info, indent=2, ensure_ascii=False))
    print(f"Đã tạo {zip_path} ({Path(zip_path).stat().st_size / 1e6:.0f} MB)")
    print("Upload lên Kaggle thành Dataset tên okvqa-train-input")


if __name__ == "__main__":
    main()
