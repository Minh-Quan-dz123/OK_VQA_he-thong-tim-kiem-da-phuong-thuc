"""
export_stage12b_for_kaggle.py — Đóng gói cho chặng 12b: CHẤM LẠI ứng viên, không phân biệt kiểu chữ.
=================================================================================================

Lỗi đo lường của chặng 12: khi CÓ đoạn văn, Qwen 7B viết hoa chữ cái đầu ở 89% câu trả lời, nhưng
ứng viên gần như đều viết thường ("sparrow"). Log-xác-suất "có context" vì vậy bị kéo xuống do KIỂU
CHỮ (trung vị -1,54 với ứng viên viết thường, +0,19 với ứng viên viết hoa), và phép kiểm chứng đo nhầm.

Chặng 12b giữ NGUYÊN danh sách ứng viên của chặng 12 (không chạy lại beam search), chỉ chấm lại
log-xác-suất bằng score_candidates(case_insensitive=True): mỗi ứng viên chấm mọi kiểu chữ, lấy kiểu
cao nhất, ở CẢ prompt có và không có đoạn văn.

Notebook vqa-server/kaggle/okvqa_stage12b_rescore.ipynb dùng BA Dataset:
    okvqa-vqa-input (chặng 5)      : eval/ + images/
    okvqa-vqa-stage8 (chặng 8)     : contexts/
    okvqa-stage12b-input (MỚI)     : code/, candidates/ (output chặng 12), stage12b_config.json

Cách chạy (ở thư mục gốc repo, venv vqa-server):
    python vqa-server/tools/export_stage12b_for_kaggle.py
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

SERVICE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SERVICE_DIR))

from app.batch import read_jsonl  # noqa: E402
from app.config import ROOT  # noqa: E402

STAGE12 = ROOT / "data" / "kaggle" / "stage12_output"
OUT = ROOT / "data" / "kaggle" / "stage12b_input"
CODE_FILES = ["__init__.py", "config.py", "prompts.py", "vlm.py", "batch.py", "mock_vlm.py"]
EVAL_CODE = ["vqa_metric.py", "gating.py", "verify_select.py"]

# Chỉ chấm với nguồn adv2 (có rerank): tốt nhất trên val ở chặng 11, và chấm 1 nguồn thì nhanh gấp
# rưỡi so với 2 nguồn. Muốn thêm adv1 thì sửa thành ["adv1", "adv2"].
SOURCES = ["adv2"]
BATCH_SIZE = 8


def sha256(path: Path) -> str:
    """Dấu vân tay của một file code."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    """Kiểm tra output chặng 12, chép code + ứng viên + cấu hình vào data/kaggle/stage12b_input/ rồi nén."""
    meta_path = STAGE12 / "stage12_run_meta.json"
    if not meta_path.exists():
        raise SystemExit(f"LỖI: thiếu {meta_path} (output chặng 12)")
    cfg12 = json.loads(meta_path.read_text(encoding="utf-8"))["config"]
    for split in ("dev100", "val"):
        rows = read_jsonl(STAGE12 / f"candidates_{split}.jsonl")
        n = sum(len(r["candidates"]) for r in rows)
        print(f"ĐẠT  candidates_{split}.jsonl: {len(rows)} câu, {n} ứng viên")

    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "code" / "app").mkdir(parents=True)
    (OUT / "candidates").mkdir()
    for f in CODE_FILES:
        shutil.copy2(SERVICE_DIR / "app" / f, OUT / "code" / "app" / f)
    for f in EVAL_CODE:
        shutil.copy2(ROOT / "evaluation" / "src" / f, OUT / "code" / f)
    for split in ("dev100", "val"):
        shutil.copy2(STAGE12 / f"candidates_{split}.jsonl", OUT / "candidates" / f"candidates_{split}.jsonl")

    config = {"vlm": cfg12["vlm"], "style": cfg12["style"], "ctx_prompt": cfg12["ctx_prompt"],
              "sources": SOURCES, "batch_size": BATCH_SIZE, "laptop_versions": cfg12["laptop_versions"],
              "code_sha256": {f: sha256(SERVICE_DIR / "app" / f) for f in ("prompts.py", "vlm.py", "batch.py")}}
    (OUT / "stage12b_config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    zip_path = shutil.make_archive(str(OUT.parent / "okvqa_stage12b_input"), "zip", OUT)
    print(json.dumps({k: v for k, v in config.items() if k != "code_sha256"}, indent=2, ensure_ascii=False))
    print(f"Đã tạo {zip_path} ({Path(zip_path).stat().st_size / 1e6:.1f} MB)")
    print("Upload lên Kaggle thành Dataset tên okvqa-stage12b-input")


if __name__ == "__main__":
    main()
