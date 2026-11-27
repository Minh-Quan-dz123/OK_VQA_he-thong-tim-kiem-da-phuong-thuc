"""
export_for_kaggle.py — Đóng gói MỌI THỨ notebook Kaggle cần để chạy VQA hàng loạt.
=================================================================================

Giống export_for_kaggle.py của chặng 3: Kaggle không có ảnh, bộ đánh giá hay code của
project, nên ta gói sẵn vào MỘT file zip, upload lên làm Kaggle Dataset.

Nội dung gói (data/kaggle/vqa_input/ rồi nén thành okvqa_vqa_input.zip):

    eval/okvqa_animals_val.jsonl       787 câu  (Base 1 chạy MỘT lần trên tập này)
    eval/okvqa_animals_dev100.jsonl    100 câu  (so sánh 2 kiểu prompt)
    images/COCO_*.jpg                  CHỈ ảnh của 2 tập trên (~885 ảnh), không cần cả 1.353 ảnh train
    code/app/                          config.py, prompts.py, vlm.py, batch.py, mock_vlm.py: ĐÚNG file của server
    code/vqa_metric.py                 cách chấm điểm (evaluation/src): chấm dev100 ngay trên Kaggle
    kaggle_config.json                 model_id, revision đã pin, số token ảnh, phiên bản thư viện,
                                       và câu trả lời THAM CHIẾU đo trên laptop (buổi 5)

Điểm mấu chốt: notebook IMPORT đúng các file code ở trên, KHÔNG viết lại prompt hay cách
gọi model. Nhờ vậy kết quả trên Kaggle chính là kết quả của server, chỉ khác phần cứng.

Cách chạy (ở thư mục gốc repo, venv vqa-server đang bật):
    python vqa-server/tools/export_for_kaggle.py
"""
from __future__ import annotations

import json
import shutil
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

SERVICE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SERVICE_DIR))

from app.batch import read_jsonl  # noqa: E402
from app.config import ROOT, load_vlm_settings  # noqa: E402

OUT = ROOT / "data" / "kaggle" / "vqa_input"


def safe_version(pkg: str) -> str:
    """Phiên bản thư viện; chưa cài thì trả về "unknown" thay vì báo lỗi."""
    try:
        return version(pkg)
    except PackageNotFoundError:
        return "unknown"
CODE_FILES = ["__init__.py", "config.py", "prompts.py", "vlm.py", "batch.py", "mock_vlm.py"]

# Câu trả lời đo trên LAPTOP ở buổi 5 (CPU, bfloat16, style "plan", 247 token ảnh).
# Notebook so với các câu này để kiểm tra GPU (float16) cho kết quả tương đương.
LAPTOP_REFERENCE = {"8825": "time and love", "53555": "old english sheepdog"}


def main() -> None:
    s = load_vlm_settings()
    if s.revision == "CHANGE_ME":
        raise SystemExit("Chưa pin VLM_MODEL_REVISION trong vqa-server/.env")

    if OUT.exists():
        shutil.rmtree(OUT)   # đóng gói lại từ đầu, tránh lẫn file cũ
    for sub in ("eval", "images", "code/app"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)

    # --- 1. Bộ đánh giá + ảnh tương ứng ---
    eval_dir = ROOT / "data" / "processed" / "eval"
    images = set()
    for name in ("okvqa_animals_val.jsonl", "okvqa_animals_dev100.jsonl"):
        src = eval_dir / name
        if not src.exists():
            raise SystemExit(f"Không thấy {src}: chạy evaluation/src/prepare_eval.py trước")
        shutil.copy2(src, OUT / "eval" / name)
        for r in read_jsonl(src):
            images.add((r["image_path"], r["image_file"]))
    for rel, fname in sorted(images):
        shutil.copy2(ROOT / rel, OUT / "images" / fname)

    # --- 2. Code dùng chung (đúng file của server và của bộ chấm) ---
    for f in CODE_FILES:
        shutil.copy2(SERVICE_DIR / "app" / f, OUT / "code" / "app" / f)
    shutil.copy2(ROOT / "evaluation" / "src" / "vqa_metric.py", OUT / "code" / "vqa_metric.py")

    # --- 3. Cấu hình ---
    config = {
        "model_id": s.model_id, "revision": s.revision,
        "min_pixels": s.min_pixels, "max_pixels": s.max_pixels, "max_new_tokens": s.max_new_tokens,
        "laptop_versions": {"transformers": safe_version("transformers"), "torch": safe_version("torch")},
        "laptop_reference": {"dtype": s.dtype, "style": "plan", "answers": LAPTOP_REFERENCE},
    }
    (OUT / "kaggle_config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")

    # --- 4. Nén thành zip (Kaggle tự giải nén khi tạo Dataset) ---
    zip_path = shutil.make_archive(str(OUT.parent / "okvqa_vqa_input"), "zip", root_dir=OUT)
    size = Path(zip_path).stat().st_size / 1e6
    print(f"{len(images)} ảnh | code: {len(CODE_FILES) + 1} file | revision {s.revision[:10]}...")
    print(f"Đã tạo {zip_path}  ({size:.0f} MB)\nUpload file zip này lên Kaggle thành MỘT Dataset.")


if __name__ == "__main__":
    main()
