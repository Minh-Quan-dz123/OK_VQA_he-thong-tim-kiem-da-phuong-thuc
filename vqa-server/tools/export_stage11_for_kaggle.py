"""
export_stage11_for_kaggle.py — Đóng gói CODE + ĐÁP ÁN BASE 1 (Qwen 7B) + LƯỚI cho chặng 11.
=========================================================================================

Chặng 11 thử cứu hệ thống KHÔNG cần fine-tune, trên Qwen2.5-VL-7B (Base 1 = 64,90):
    - prompt NEO (layout="anchor"): đưa đáp án Base 1 vào prompt, chỉ đổi khi đoạn văn chứng minh rõ
    - ví dụ mẫu (few-shot): dạy định dạng và mức chi tiết của đáp án OK-VQA
    - luật hậu xử lý (gating.apply_fallback): câu từ chối / câu văn / quá dài -> quay về Base 1

Prompt neo cần đáp án Base 1 của 7B cho từng câu: lấy NGUYÊN từ output chặng 9 (cùng model, cùng
revision), không chạy lại, nên đáp án "neo" chính là đáp án của hệ thống Base 1 đã báo cáo.

Notebook vqa-server/kaggle/okvqa_stage11_anchor.ipynb dùng BA Dataset:

| Dataset                       | Chứa                                             | Tạo ở     |
|-------------------------------|--------------------------------------------------|-----------|
| okvqa-vqa-input (đã có)       | eval/ (val, dev100), images/                      | chặng 5   |
| okvqa-vqa-stage8 (đã có)      | contexts/ (adv1, adv2 × dev100, val)              | chặng 8   |
| okvqa-stage11-input (MỚI)     | code/, base1_7b/, stage11_config.json            | file này  |

Chuẩn bị: output chặng 9 nằm ở data/kaggle/stage9_output/ (base1_dev100.jsonl, base1conf_val.jsonl,
stage8_run_meta.json).

Cách chạy (ở thư mục gốc repo, venv vqa-server):
    python vqa-server/tools/export_stage11_for_kaggle.py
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
from app.prompts import build_prompt  # noqa: E402

STAGE9 = ROOT / "data" / "kaggle" / "stage9_output"
EVAL_DIR = ROOT / "data" / "processed" / "eval"
OUT = ROOT / "data" / "kaggle" / "stage11_input"
CODE_FILES = ["__init__.py", "config.py", "prompts.py", "vlm.py", "batch.py", "mock_vlm.py"]
EVAL_CODE = ["vqa_metric.py", "gating.py"]

# Lưới trên dev100. Mỗi cặp chỉ khác MỘT yếu tố:
#   anchor_k1    vs anchor_fs_k1      : tác dụng của ví dụ mẫu
#   anchor_fs_k1 vs anchor_fs_k2      : 1 hay 2 đoạn văn
#   adv1         vs adv2              : context không rerank / có rerank
# Không dùng câu dặn "guard" của chặng 8 (làm 7B từ chối trả lời, chặng 9).
A = {"layout": "anchor"}
GRID = [
    {"name": "anchor_k1", "source": "adv1", "prompt": {**A, "max_contexts": 1}},
    {"name": "anchor_fs_k1", "source": "adv1", "prompt": {**A, "max_contexts": 1, "fewshot": True}},
    {"name": "anchor_fs_k2", "source": "adv1", "prompt": {**A, "max_contexts": 2, "fewshot": True}},
    {"name": "adv2_anchor_k1", "source": "adv2", "prompt": {**A, "max_contexts": 1}},
    {"name": "adv2_anchor_fs_k1", "source": "adv2", "prompt": {**A, "max_contexts": 1, "fewshot": True}},
]


def safe_version(pkg: str) -> str:
    """Phiên bản thư viện; chưa cài thì trả về 'unknown'."""
    try:
        return version(pkg)
    except PackageNotFoundError:
        return "unknown"


def sha256(path: Path) -> str:
    """Dấu vân tay của một file code."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_base1(name: str, split: str) -> int:
    """Kiểm tra file Base 1 (7B) của chặng 9 phủ đủ mọi câu của split. Trả về số câu có đáp án rỗng."""
    rows = read_jsonl(STAGE9 / name)
    ids = {r["question_id"] for r in read_jsonl(EVAL_DIR / f"okvqa_animals_{split}.jsonl")}
    got = {r["question_id"] for r in rows}
    if got != ids:
        raise SystemExit(f"LỖI: {name} có {len(got)} câu, {split} có {len(ids)} câu")
    empty = sum(not (r.get("prediction") or "").strip() for r in rows)
    print(f"ĐẠT  {name}: {len(rows)} câu, {empty} câu đáp án rỗng (notebook thay bằng 'none')")
    return empty


def main() -> None:
    """Kiểm tra, chép code + Base 1 7B + cấu hình vào data/kaggle/stage11_input/ rồi nén."""
    meta_path = STAGE9 / "stage8_run_meta.json"
    if not meta_path.exists():
        raise SystemExit(f"LỖI: thiếu {meta_path} (output chặng 9)")
    meta9 = json.loads(meta_path.read_text(encoding="utf-8"))
    if "7B" not in meta9.get("model_id", ""):
        raise SystemExit(f"LỖI: {STAGE9} không phải output Qwen 7B (model_id={meta9.get('model_id')})")
    check_base1("base1_dev100.jsonl", "dev100")
    check_base1("base1conf_val.jsonl", "val")

    fake = [{"title": "T", "text": "x y z"}] * 5
    for g in GRID:   # thử tạo prompt cho mọi cấu hình: gõ sai tham số thì báo NGAY trên laptop
        build_prompt("Q?", fake, style="qwen", first_answer="cat", **g["prompt"])

    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "code" / "app").mkdir(parents=True)
    (OUT / "base1_7b").mkdir()
    for f in CODE_FILES:
        shutil.copy2(SERVICE_DIR / "app" / f, OUT / "code" / "app" / f)
    for f in EVAL_CODE:
        shutil.copy2(ROOT / "evaluation" / "src" / f, OUT / "code" / f)
    for f in ("base1_dev100.jsonl", "base1conf_val.jsonl"):
        shutil.copy2(STAGE9 / f, OUT / "base1_7b" / f)

    v = meta9["config"]["vlm"]
    config = {
        "vlm": {"model_id": meta9["model_id"], "revision": meta9["revision"], "min_pixels": v["min_pixels"],
                "max_pixels": v["max_pixels"], "max_new_tokens": v["max_new_tokens"],
                "kaggle_dtype": v.get("kaggle_dtype", "float16")},
        "style": "qwen", "grid": GRID, "sources": ["adv1", "adv2"], "val_sources": ["adv1", "adv2"],
        "stage9_base1": {"dev100": meta9["dev100"]["base1"], "val": meta9["val"]["base1"]},
        "laptop_versions": {"transformers": safe_version("transformers"), "torch": safe_version("torch")},
        "code_sha256": {f: sha256(SERVICE_DIR / "app" / f) for f in ("prompts.py", "vlm.py", "batch.py")},
    }
    (OUT / "stage11_config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    zip_path = shutil.make_archive(str(OUT.parent / "okvqa_stage11_input"), "zip", OUT)
    print(json.dumps({k: v for k, v in config.items() if k not in ("grid", "code_sha256")}, indent=2, ensure_ascii=False))
    print(f"Đã tạo {zip_path} ({Path(zip_path).stat().st_size / 1e6:.1f} MB)")
    print("Upload lên Kaggle thành Dataset tên okvqa-stage11-input")


if __name__ == "__main__":
    main()
