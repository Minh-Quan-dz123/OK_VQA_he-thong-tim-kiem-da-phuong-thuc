"""
export_stage12_for_kaggle.py — Đóng gói CODE + ĐÁP ÁN CÓ SẴN cho chặng 12 (sinh ứng viên + kiểm chứng).
====================================================================================================

Chặng 12 đổi vai trò của context: thay vì để VLM đọc đoạn văn rồi TỰ VIẾT đáp án (kiến trúc cũ),
VLM sinh vài ỨNG VIÊN, đoạn văn chỉ dùng để CHỌN giữa chúng (evaluation/src/verify_select.py).

Ứng viên lấy từ 3 nguồn:
    - beam search 5 đáp án của Qwen 7B, không context (sinh trên Kaggle)
    - đáp án Base 1 của 7B (chặng 9)          -> data/kaggle/stage9_output
    - đáp án prompt neo có context (chặng 11) -> data/kaggle/stage11_output
      (giữ lại kiến thức context mang tới, ví dụ "mahout", mà beam không context có thể không nghĩ ra)

Notebook vqa-server/kaggle/okvqa_stage12_verify.ipynb dùng BA Dataset:
    okvqa-vqa-input (chặng 5)       : eval/ + images/
    okvqa-vqa-stage8 (chặng 8)      : contexts/ (adv1, adv2 × dev100, val)
    okvqa-stage12-input (MỚI)       : code/, answers/, stage12_config.json   <- file này tạo

Cách chạy (ở thư mục gốc repo, venv vqa-server):
    python vqa-server/tools/export_stage12_for_kaggle.py
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

SERVICE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SERVICE_DIR))

from app.batch import read_jsonl  # noqa: E402
from app.config import ROOT  # noqa: E402

STAGE9 = ROOT / "data" / "kaggle" / "stage9_output"
STAGE11 = ROOT / "data" / "kaggle" / "stage11_output"
EVAL_DIR = ROOT / "data" / "processed" / "eval"
OUT = ROOT / "data" / "kaggle" / "stage12_input"
CODE_FILES = ["__init__.py", "config.py", "prompts.py", "vlm.py", "batch.py", "mock_vlm.py"]
EVAL_CODE = ["vqa_metric.py", "gating.py", "verify_select.py"]

# Prompt khi CHẤM ứng viên có context: đoạn top-1, context trước câu hỏi, không câu dặn
# (giống chặng 10-11: K=1 thắng ở cả 3B và 7B; câu dặn làm 7B từ chối trả lời)
CTX_PROMPT = {"layout": "context_first", "guard": False, "max_contexts": 1}
N_BEAMS = 5


def safe_version(pkg: str) -> str:
    """Phiên bản thư viện; chưa cài thì trả về 'unknown'."""
    try:
        return version(pkg)
    except PackageNotFoundError:
        return "unknown"


def sha256(path: Path) -> str:
    """Dấu vân tay của một file code."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stage11_files() -> dict:
    """Tên file đáp án prompt neo (chặng 11) cho từng (nguồn, split), theo cấu hình thắng của chặng 11.

    Notebook chặng 11 đặt tên file dev100 theo cấu hình thắng B (nguồn s):
        nguồn s     : dev100_<B>.jsonl
        nguồn khác  : dev100_<nguồn>_<B>.jsonl   (tạo ở cell gating)
    còn val luôn là stage8_<nguồn>_val.jsonl.
    """
    meta = json.loads((STAGE11 / "stage8_run_meta.json").read_text(encoding="utf-8"))
    best = meta["best_config"]
    files = {}
    for src in ("adv1", "adv2"):
        dev_name = f"dev100_{best['name']}.jsonl" if best["source"] == src else f"dev100_{src}_{best['name']}.jsonl"
        files[(src, "dev100")] = STAGE11 / dev_name
        files[(src, "val")] = STAGE11 / f"stage8_{src}_val.jsonl"
    return files


def check(path: Path, split: str) -> None:
    """File đáp án phải tồn tại và phủ đủ mọi câu của split."""
    if not path.exists():
        raise SystemExit(f"LỖI: thiếu {path}")
    ids = {r["question_id"] for r in read_jsonl(EVAL_DIR / f"okvqa_animals_{split}.jsonl")}
    got = {r["question_id"] for r in read_jsonl(path)}
    if got != ids:
        raise SystemExit(f"LỖI: {path.name} có {len(got)} câu, {split} có {len(ids)} câu")
    print(f"ĐẠT  {path.parent.name}/{path.name}")


def main() -> None:
    """Kiểm tra, chép code + đáp án Base 1 + đáp án neo + cấu hình vào data/kaggle/stage12_input/ rồi nén."""
    meta9 = json.loads((STAGE9 / "stage8_run_meta.json").read_text(encoding="utf-8"))
    if "7B" not in meta9.get("model_id", ""):
        raise SystemExit("LỖI: data/kaggle/stage9_output không phải output Qwen 7B")
    base = {"dev100": STAGE9 / "base1_dev100.jsonl", "val": STAGE9 / "base1conf_val.jsonl"}
    anchor = stage11_files()
    for split, p in base.items():
        check(p, split)
    for (src, split), p in anchor.items():
        check(p, split)

    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "code" / "app").mkdir(parents=True)
    (OUT / "answers").mkdir()
    for f in CODE_FILES:
        shutil.copy2(SERVICE_DIR / "app" / f, OUT / "code" / "app" / f)
    for f in EVAL_CODE:
        shutil.copy2(ROOT / "evaluation" / "src" / f, OUT / "code" / f)
    for split, p in base.items():
        shutil.copy2(p, OUT / "answers" / f"base1_{split}.jsonl")
    for (src, split), p in anchor.items():
        shutil.copy2(p, OUT / "answers" / f"anchor_{src}_{split}.jsonl")

    v = meta9["config"]["vlm"]
    config = {
        "vlm": {"model_id": meta9["model_id"], "revision": meta9["revision"], "min_pixels": v["min_pixels"],
                "max_pixels": v["max_pixels"], "max_new_tokens": v["max_new_tokens"],
                "kaggle_dtype": v.get("kaggle_dtype", "float16")},
        "style": "qwen", "ctx_prompt": CTX_PROMPT, "n_beams": N_BEAMS, "sources": ["adv1", "adv2"],
        "laptop_versions": {"transformers": safe_version("transformers"), "torch": safe_version("torch")},
        "code_sha256": {f: sha256(SERVICE_DIR / "app" / f) for f in ("prompts.py", "vlm.py", "batch.py")},
    }
    (OUT / "stage12_config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    zip_path = shutil.make_archive(str(OUT.parent / "okvqa_stage12_input"), "zip", OUT)
    print(json.dumps({k: v for k, v in config.items() if k != "code_sha256"}, indent=2, ensure_ascii=False))
    print(f"Đã tạo {zip_path} ({Path(zip_path).stat().st_size / 1e6:.1f} MB)")
    print("Upload lên Kaggle thành Dataset tên okvqa-stage12-input")


if __name__ == "__main__":
    main()
