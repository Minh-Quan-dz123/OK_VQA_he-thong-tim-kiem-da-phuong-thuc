"""
export_lora_for_kaggle.py — Đóng gói CONTEXT + CODE + CẤU HÌNH cho chặng 10 (fine-tune LoRA).
===========================================================================================

Notebook vqa-server/kaggle/okvqa_stage10_lora.ipynb dùng BA Dataset:

| Dataset                    | Chứa                                              | Tạo ở                       |
|----------------------------|---------------------------------------------------|-----------------------------|
| okvqa-vqa-input (đã có)    | eval/ (val, dev100), images/ (val + dev100)       | chặng 5                     |
| okvqa-train-input (đã có)  | eval/okvqa_animals_train.jsonl, images/ (train)   | export_train_for_kaggle.py  |
| okvqa-lora-input (MỚI)     | contexts/, code/, lora_config.json                | file này                    |

Nội dung gói mới (data/kaggle/lora_input/ rồi nén thành okvqa_lora_input.zip):
    contexts/contexts_adv1_train.jsonl          context top-5 của câu train (HyDE + Hybrid): để HUẤN LUYỆN
    contexts/contexts_<src>_<split>.jsonl       src = adv1, adv2; split = dev100, val: để ĐÁNH GIÁ
    code/app/                                   code VQA + lora.py
    code/vqa_metric.py, code/gating.py          chấm điểm + gating (evaluation/src)
    lora_config.json                            model, revision, siêu tham số LoRA, prompt, sha256 code

Chuẩn bị trên laptop TRƯỚC khi chạy file này (ở thư mục gốc repo, Docker đang chạy):
    python retrieval-service/tools/run_retrieval.py --split train --tag hyde \
        --queries data/kaggle/hyde_output/hyde_train.jsonl --configs hybrid
    python evaluation/src/build_contexts.py --split train --experiments adv1

Cách chạy (ở thư mục gốc repo, venv vqa-server):
    python vqa-server/tools/export_lora_for_kaggle.py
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
from app.config import ROOT, load_vlm_settings  # noqa: E402
from app.lora import build_examples  # noqa: E402

OUT = ROOT / "data" / "kaggle" / "lora_input"
CONTEXT_DIR = ROOT / "data" / "processed" / "contexts"
EVAL_DIR = ROOT / "data" / "processed" / "eval"
CODE_FILES = ["__init__.py", "config.py", "prompts.py", "vlm.py", "batch.py", "mock_vlm.py", "lora.py"]
EVAL_CODE = ["vqa_metric.py", "gating.py"]

# Prompt khi có context, DÙNG CHUNG cho huấn luyện và đánh giá (phải giống nhau).
#   K = 1: thắng ở cả 3B (chặng 8) lẫn 7B (chặng 9)
#   guard = False: câu dặn "they may be irrelevant" làm 7B từ chối trả lời (chặng 9). Model sau
#   khi huấn luyện tự học được khi nào bỏ qua context, không cần câu dặn.
PROMPT = {"layout": "context_first", "guard": False, "max_contexts": 1}

# Siêu tham số LoRA (giải thích chi tiết trong app/lora.py)
LORA = {"r": 16, "alpha": 32, "dropout": 0.05, "lr": 1e-4, "epochs": 2, "grad_accum": 8,
        "warmup_ratio": 0.05, "seed": 42}

# Đặt tên theo đúng cấu trúc chặng 8 để dùng lại stage8_report.py:
#   "grid" = các cấu hình chấm trên dev100, "val_sources" = nguồn context chạy trên val
GRID = [{"name": "lora_k1", "source": "adv1", "prompt": PROMPT},
        {"name": "adv2_lora_k1", "source": "adv2", "prompt": PROMPT}]

# Phiên bản peft đã chạy thử với transformers 5.24.1 (vqa-server/tests/test_lora_tiny.py)
PEFT_VERSION = "0.22.0"


def safe_version(pkg: str) -> str:
    """Phiên bản thư viện; chưa cài thì trả về 'unknown'."""
    try:
        return version(pkg)
    except PackageNotFoundError:
        return "unknown"


def sha256(path: Path) -> str:
    """Dấu vân tay của một file code."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_train_contexts() -> int:
    """Kiểm tra context của câu train: đủ câu, mỗi câu có đoạn văn. Trả về số câu có context.

    Cho phép thiếu tối đa 2% câu (ví dụ HyDE lỗi một câu): câu thiếu context vẫn được dùng để
    huấn luyện ở dạng "không context" (xem build_examples).
    """
    train = read_jsonl(EVAL_DIR / "okvqa_animals_train.jsonl")
    path = CONTEXT_DIR / "contexts_adv1_train.jsonl"
    if not path.exists():
        raise SystemExit(f"LỖI: thiếu {path.name}. Chạy run_retrieval.py --split train rồi "
                         "build_contexts.py --split train --experiments adv1 (xem đầu file)")
    ctx = {r["question_id"]: r["contexts"] for r in read_jsonl(path) if r.get("contexts")}
    covered = sum(r["question_id"] in ctx for r in train)
    if covered < 0.98 * len(train):
        raise SystemExit(f"LỖI: chỉ {covered}/{len(train)} câu train có context")
    dev_ids = {r["question_id"] for r in read_jsonl(EVAL_DIR / "okvqa_animals_dev100.jsonl")}
    n_ex = len(build_examples(train, ctx, PROMPT, exclude_ids=dev_ids))
    print(f"ĐẠT  context train: {covered}/{len(train)} câu | {n_ex} ví dụ huấn luyện (đã loại dev100)")
    return covered


def main() -> None:
    """Kiểm tra, chép context + code + cấu hình vào data/kaggle/lora_input/ rồi nén."""
    s = load_vlm_settings()
    if s.revision == "CHANGE_ME":
        raise SystemExit("LỖI: chưa pin VLM_MODEL_REVISION trong vqa-server/.env")
    covered = check_train_contexts()
    eval_ctx = [f"contexts_{src}_{split}.jsonl" for src in ("adv1", "adv2") for split in ("dev100", "val")]
    for name in eval_ctx:
        if not (CONTEXT_DIR / name).exists():
            raise SystemExit(f"LỖI: thiếu {name} (đã tạo ở chặng 7-8)")

    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "contexts").mkdir(parents=True)
    (OUT / "code" / "app").mkdir(parents=True)
    for name in ["contexts_adv1_train.jsonl", *eval_ctx]:
        shutil.copy2(CONTEXT_DIR / name, OUT / "contexts" / name)
    for f in CODE_FILES:
        shutil.copy2(SERVICE_DIR / "app" / f, OUT / "code" / "app" / f)
    for f in EVAL_CODE:
        shutil.copy2(ROOT / "evaluation" / "src" / f, OUT / "code" / f)

    config = {
        "vlm": {"model_id": s.model_id, "revision": s.revision, "min_pixels": s.min_pixels,
                "max_pixels": s.max_pixels, "max_new_tokens": s.max_new_tokens,
                "kaggle_dtype": "float16", "decoding": "greedy"},
        "style": "qwen", "prompt": PROMPT, "lora": LORA, "grid": GRID,
        "sources": ["adv1", "adv2"], "val_sources": ["adv1", "adv2"],
        "n_train_with_context": covered,
        "laptop_versions": {"transformers": safe_version("transformers"), "torch": safe_version("torch")},
        "peft_version": PEFT_VERSION,
        "code_sha256": {f: sha256(SERVICE_DIR / "app" / f) for f in ("prompts.py", "vlm.py", "batch.py", "lora.py")},
    }
    (OUT / "lora_config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    zip_path = shutil.make_archive(str(OUT.parent / "okvqa_lora_input"), "zip", OUT)
    print(json.dumps({k: v for k, v in config.items() if k not in ("grid", "code_sha256")}, indent=2, ensure_ascii=False))
    print(f"Đã tạo {zip_path} ({Path(zip_path).stat().st_size / 1e6:.1f} MB)")
    print("Upload lên Kaggle thành Dataset tên okvqa-lora-input")


if __name__ == "__main__":
    main()
