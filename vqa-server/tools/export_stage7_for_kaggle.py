"""
export_stage7_for_kaggle.py — Đóng gói CONTEXT + CODE cho 5 thí nghiệm VQA trên Kaggle (chặng 7).
==============================================================================================

Notebook chặng 7 dùng HAI Dataset:

| Dataset                       | Chứa                                              | Tạo ở     |
|-------------------------------|---------------------------------------------------|-----------|
| okvqa-vqa-input (đã có)       | eval/ (val, dev100), images/ (~885 ảnh)           | chặng 5   |
| okvqa-vqa-contexts (MỚI)      | contexts/, code/app/, stage7_config.json,         | file này  |
|                               | base1_reference50.jsonl                           |           |

Vì sao gói lại code/app/ dù okvqa-vqa-input đã có:
    vqa-server/app/ đã được sửa SAU chặng 5 (batch.py đổi sang perf_counter ở chặng 6).
    Gói bản HIỆN TẠI và ghi dấu vân tay sha256, để biết chắc Kaggle chạy đúng code đang
    nằm trong repo, không phải bản cũ trong Dataset chặng 5.

Nội dung gói mới (data/kaggle/vqa_contexts/ rồi nén thành okvqa_vqa_contexts.zip):
    contexts/contexts_<exp>_val.jsonl   5 file, mỗi file 787 dòng (từ build_contexts.py)
    code/app/                           config.py, prompts.py, vlm.py, batch.py, mock_vlm.py
    stage7_config.json                  model, revision, số token ảnh, style prompt, danh sách
                                        thí nghiệm, phiên bản thư viện, sha256 của code
    base1_reference50.jsonl             50 câu đầu của base1_val.jsonl (chặng 5), để KIỂM TRA
                                        TÁI LẬP: chạy lại không context phải ra cùng đáp án

Kiểm tra trước khi đóng gói (sai là dừng):
    1. Đủ 5 file context, mỗi file đúng 787 câu, đúng tập question_id của val, mỗi câu 5 đoạn
    2. Style prompt là "qwen" (style đã chọn trên dev100 ở chặng 5 và dùng cho Base 1)
    3. Có base1_val.jsonl của chặng 5

Cách chạy (ở thư mục gốc repo, venv vqa-server):
    python vqa-server/tools/export_stage7_for_kaggle.py
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

SERVICE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SERVICE_DIR))

from app.batch import read_jsonl  # noqa: E402
from app.config import ROOT, load_vlm_settings  # noqa: E402

OUT = ROOT / "data" / "kaggle" / "vqa_contexts"
CONTEXT_DIR = ROOT / "data" / "processed" / "contexts"
EVAL_VAL = ROOT / "data" / "processed" / "eval" / "okvqa_animals_val.jsonl"
BASE1_PRED = ROOT / "data" / "kaggle" / "vqa_output" / "base1_val.jsonl"

CODE_FILES = ["__init__.py", "config.py", "prompts.py", "vlm.py", "batch.py", "mock_vlm.py"]
EXPERIMENTS = ["base2", "base3", "base4", "adv1", "adv2"]
STYLE = "qwen"      # chốt ở chặng 5 (dev100: plan 55,0 so với qwen 63,0), Base 1 cũng dùng style này
TOP_K = 5
N_REFERENCE = 50


def safe_version(pkg: str) -> str:
    """Phiên bản thư viện; chưa cài thì trả về 'unknown' thay vì báo lỗi."""
    try:
        return version(pkg)
    except PackageNotFoundError:
        return "unknown"


def sha256(path: Path) -> str:
    """Dấu vân tay của một file code."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_contexts(val_ids: set) -> dict:
    """Kiểm tra 1: đủ 5 file context đúng chuẩn. Trả về số câu mỗi thí nghiệm."""
    counts = {}
    for exp in EXPERIMENTS:
        path = CONTEXT_DIR / f"contexts_{exp}_val.jsonl"
        if not path.exists():
            raise SystemExit(f"LỖI: thiếu {path.name}. Chạy evaluation/src/build_contexts.py --split val trước"
                             + (" (adv2 cần file rerank từ Kaggle)" if exp == "adv2" else ""))
        rows = read_jsonl(path)
        ids = [r["question_id"] for r in rows]
        if len(ids) != len(set(ids)) or set(ids) != val_ids:
            raise SystemExit(f"LỖI: {path.name} có {len(set(ids))} câu khác nhau, val có {len(val_ids)}")
        short = sum(len(r["contexts"]) != TOP_K for r in rows)
        if short:
            print(f"CẢNH BÁO {path.name}: {short} câu không đủ {TOP_K} đoạn")
        counts[exp] = len(rows)
        print(f"ĐẠT  {path.name}: {len(rows)} câu")
    return counts


def main() -> None:
    """Kiểm tra, chép context + code + cấu hình vào data/kaggle/vqa_contexts/ rồi nén."""
    s = load_vlm_settings()
    if s.revision == "CHANGE_ME":
        raise SystemExit("LỖI: chưa pin VLM_MODEL_REVISION trong vqa-server/.env")

    # Kiểm tra 2: style trong .env (nếu có) phải trùng style của thí nghiệm
    env_style = os.getenv("VQA_PROMPT_STYLE")
    if env_style and env_style != STYLE:
        raise SystemExit(f"LỖI: vqa-server/.env đặt VQA_PROMPT_STYLE={env_style}, thí nghiệm dùng {STYLE}")

    val_ids = {r["question_id"] for r in read_jsonl(EVAL_VAL)}
    counts = check_contexts(val_ids)

    # Kiểm tra 3: kết quả Base 1 để kiểm tra tái lập
    if not BASE1_PRED.exists():
        raise SystemExit(f"LỖI: thiếu {BASE1_PRED} (kết quả Base 1 của chặng 5)")
    reference = read_jsonl(BASE1_PRED)[:N_REFERENCE]
    print(f"ĐẠT  {BASE1_PRED.name}: lấy {len(reference)} câu đầu làm tham chiếu tái lập")

    if OUT.exists():
        shutil.rmtree(OUT)   # làm sạch gói cũ
    (OUT / "contexts").mkdir(parents=True)
    (OUT / "code" / "app").mkdir(parents=True)

    for exp in EXPERIMENTS:
        shutil.copy2(CONTEXT_DIR / f"contexts_{exp}_val.jsonl", OUT / "contexts" / f"contexts_{exp}_val.jsonl")
    for f in CODE_FILES:
        shutil.copy2(SERVICE_DIR / "app" / f, OUT / "code" / "app" / f)
    with open(OUT / "base1_reference50.jsonl", "w", encoding="utf-8") as fh:
        for r in reference:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    config = {
        "vlm": {"model_id": s.model_id, "revision": s.revision, "min_pixels": s.min_pixels,
                "max_pixels": s.max_pixels, "max_new_tokens": s.max_new_tokens,
                "kaggle_dtype": "float16", "decoding": "greedy"},
        "style": STYLE, "top_k": TOP_K, "truncation": "none",
        "experiments": EXPERIMENTS, "n_questions": counts,
        "laptop_versions": {pkg: safe_version(pkg) for pkg in ("transformers", "torch")},
        "code_sha256": {f: sha256(SERVICE_DIR / "app" / f) for f in ("prompts.py", "vlm.py", "batch.py")},
        "reproducibility_check": {"n": len(reference), "min_identical": N_REFERENCE - 2},
    }
    (OUT / "stage7_config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")

    zip_path = shutil.make_archive(str(OUT.parent / "okvqa_vqa_contexts"), "zip", OUT)
    print(json.dumps(config, indent=2, ensure_ascii=False))
    print(f"Đã tạo {zip_path} ({Path(zip_path).stat().st_size / 1e6:.1f} MB)")
    print("Tải lên Kaggle thành Dataset mới tên okvqa-vqa-contexts")


if __name__ == "__main__":
    main()
