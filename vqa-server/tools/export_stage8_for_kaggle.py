"""
export_stage8_for_kaggle.py — Đóng gói CONTEXT + CODE + LƯỚI CẤU HÌNH cho chặng 8 trên Kaggle.
==============================================================================================

Chặng 8 = "làm cho context có ích". Chặng 7 cho thấy mọi thí nghiệm có context đều THUA Base 1
(60,69): Adv 2 chỉ được 38,32. Chặng 8 thử hai cách sửa, trên Kaggle trong MỘT phiên:

    Phần A (dev100, 100 câu lấy từ train) : thử LƯỚI cấu hình prompt, chọn cấu hình tốt nhất
    Phần B (val, 787 câu)                 : chạy cấu hình đã chọn + Base 1 có ĐỘ TỰ TIN
                                            (để mô phỏng "chỉ dùng context khi Base 1 không chắc")

Quy tắc giữ nguyên từ chặng 5: CHỈNH trên dev100, BÁO CÁO trên val. Notebook tự chọn cấu hình
bằng điểm dev100, không nhìn điểm val, nên kết quả val vẫn trung thực.

Notebook dùng HAI Dataset:

| Dataset                       | Chứa                                              | Tạo ở     |
|-------------------------------|---------------------------------------------------|-----------|
| okvqa-vqa-input (đã có)       | eval/ (val, dev100), images/, code/vqa_metric.py   | chặng 5   |
| okvqa-vqa-stage8 (MỚI)        | contexts/, code/app/, stage8_config.json,         | file này  |
|                               | base1_dev100_reference.jsonl                      |           |

Nội dung gói mới (data/kaggle/vqa_stage8/ rồi nén thành okvqa_vqa_stage8.zip):
    contexts/contexts_<src>_<split>.jsonl  src = adv1, adv2; split = dev100, val (4 file)
    code/app/                              code VQA hiện tại (prompts.py, vlm.py, batch.py đã sửa ở chặng 8)
    code/vqa_metric.py                     cách chấm điểm, để notebook tự chấm dev100
    code/gating.py                         "chỉ dùng context khi Base 1 không chắc" (evaluation/src)
    stage8_config.json                     model, revision, lưới cấu hình, sha256 của code
    base1_dev100_reference.jsonl           Base 1 trên dev100 của chặng 5 (style qwen), để KIỂM TRA
                                           TÁI LẬP: code mới (có đo độ tự tin) phải ra cùng đáp án

Chuẩn bị trên laptop TRƯỚC khi chạy file này (ở thư mục gốc repo):
    python evaluation/src/build_contexts.py --split dev100 --experiments adv1,adv2
    (context val của adv1, adv2 đã có từ chặng 7)

Cách chạy (ở thư mục gốc repo, venv vqa-server):
    python vqa-server/tools/export_stage8_for_kaggle.py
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
from app.prompts import build_prompt  # noqa: E402

OUT = ROOT / "data" / "kaggle" / "vqa_stage8"
CONTEXT_DIR = ROOT / "data" / "processed" / "contexts"
EVAL_DIR = ROOT / "data" / "processed" / "eval"
# Base 1 trên dev100 của chặng 5 (notebook base1 ghi dev100_<style>.jsonl, style đã chọn là qwen)
BASE1_DEV100 = ROOT / "data" / "kaggle" / "vqa_output" / "dev100_qwen.jsonl"
VQA_METRIC = ROOT / "evaluation" / "src" / "vqa_metric.py"
GATING = ROOT / "evaluation" / "src" / "gating.py"          # chọn Base 1 / context theo độ tự tin

CODE_FILES = ["__init__.py", "config.py", "prompts.py", "vlm.py", "batch.py", "mock_vlm.py"]
SOURCES = ["adv1", "adv2"]          # nguồn context: HyDE + Hybrid, có và không có Rerank
SPLITS = ["dev100", "val"]
STYLE = "qwen"                      # giữ đúng style của Base 1 (chặng 5) cho bố cục cũ
TOP_K = 5

# -----------------------------------------------------------------------------
# LƯỚI CẤU HÌNH thử trên dev100. Mỗi cấu hình = nguồn context + tham số cho build_prompt.
# -----------------------------------------------------------------------------
# Thiết kế để mỗi cặp cấu hình chỉ khác MỘT yếu tố, nhờ vậy biết được yếu tố nào có tác dụng:
#   old_k5      vs cf_k5           : tác dụng của BỐ CỤC mới (context trước, câu hỏi sau) + guard
#   cf_k1..cf_k5                   : tác dụng của SỐ ĐOẠN K
#   cf_k3       vs cf_k3_noguard   : tác dụng của CÂU DẶN chống nhiễu
#   cf_k3       vs cf_k3_notitle   : giả thuyết "model chép tiêu đề bài"
#   cf_k3       vs cf_k3_w100      : cắt ngắn mỗi đoạn còn 100 từ
#   cf_k1/k3    vs adv2_cf_k1/k3   : context có rerank so với không rerank
CF = {"layout": "context_first", "guard": True}
GRID = [
    {"name": "old_k5", "source": "adv1", "prompt": {"max_contexts": 5}},   # tái hiện chặng 7 trên dev100
    {"name": "cf_k1", "source": "adv1", "prompt": {**CF, "max_contexts": 1}},
    {"name": "cf_k2", "source": "adv1", "prompt": {**CF, "max_contexts": 2}},
    {"name": "cf_k3", "source": "adv1", "prompt": {**CF, "max_contexts": 3}},
    {"name": "cf_k5", "source": "adv1", "prompt": {**CF, "max_contexts": 5}},
    {"name": "cf_k3_noguard", "source": "adv1", "prompt": {**CF, "guard": False, "max_contexts": 3}},
    {"name": "cf_k3_notitle", "source": "adv1", "prompt": {**CF, "show_titles": False, "max_contexts": 3}},
    {"name": "cf_k3_w100", "source": "adv1", "prompt": {**CF, "max_contexts": 3, "max_words_per_context": 100}},
    {"name": "adv2_cf_k1", "source": "adv2", "prompt": {**CF, "max_contexts": 1}},
    {"name": "adv2_cf_k3", "source": "adv2", "prompt": {**CF, "max_contexts": 3}},
]


def safe_version(pkg: str) -> str:
    """Phiên bản thư viện; chưa cài thì trả về 'unknown' thay vì báo lỗi."""
    try:
        return version(pkg)
    except PackageNotFoundError:
        return "unknown"


def sha256(path: Path) -> str:
    """Dấu vân tay của một file code."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_grid() -> None:
    """Kiểm tra lưới: tên không trùng, nguồn hợp lệ, và mọi cấu hình đều tạo được prompt.

    Gọi thử build_prompt với một câu hỏi giả: nếu một tham số gõ sai tên (ví dụ "max_context")
    thì báo lỗi NGAY trên laptop, thay vì sau 20 phút chờ trên Kaggle.
    """
    names = [g["name"] for g in GRID]
    if len(names) != len(set(names)):
        raise SystemExit("LỖI: tên cấu hình trong GRID bị trùng")
    fake = [{"title": "T", "text": "x y z"}] * TOP_K
    for g in GRID:
        if g["source"] not in SOURCES:
            raise SystemExit(f"LỖI: {g['name']} dùng nguồn {g['source']}, chỉ có {SOURCES}")
        try:
            build_prompt("Q?", fake, style=STYLE, **g["prompt"])
        except (TypeError, ValueError) as e:
            raise SystemExit(f"LỖI: cấu hình {g['name']} không hợp lệ: {e}") from e
    print(f"ĐẠT  lưới {len(GRID)} cấu hình: {', '.join(names)}")


def check_contexts() -> dict:
    """Kiểm tra đủ 4 file context (2 nguồn × 2 split), khớp đúng tập câu hỏi. Trả về số câu."""
    counts = {}
    for split in SPLITS:
        ids = {r["question_id"] for r in read_jsonl(EVAL_DIR / f"okvqa_animals_{split}.jsonl")}
        if not ids:
            raise SystemExit(f"LỖI: không đọc được {EVAL_DIR / f'okvqa_animals_{split}.jsonl'}")
        for src in SOURCES:
            path = CONTEXT_DIR / f"contexts_{src}_{split}.jsonl"
            if not path.exists():
                raise SystemExit(f"LỖI: thiếu {path.name}. Chạy: python evaluation/src/build_contexts.py "
                                 f"--split {split} --experiments {','.join(SOURCES)}")
            rows = read_jsonl(path)
            got = [r["question_id"] for r in rows]
            if len(got) != len(set(got)) or set(got) != ids:
                raise SystemExit(f"LỖI: {path.name} có {len(set(got))} câu, {split} có {len(ids)} câu")
            short = sum(len(r["contexts"]) < TOP_K for r in rows)
            if short:
                print(f"CẢNH BÁO {path.name}: {short} câu có ít hơn {TOP_K} đoạn")
            counts[f"{src}_{split}"] = len(rows)
            print(f"ĐẠT  {path.name}: {len(rows)} câu")
    return counts


def main() -> None:
    """Kiểm tra, chép context + code + cấu hình vào data/kaggle/vqa_stage8/ rồi nén."""
    s = load_vlm_settings()
    if s.revision == "CHANGE_ME":
        raise SystemExit("LỖI: chưa pin VLM_MODEL_REVISION trong vqa-server/.env")
    check_grid()
    counts = check_contexts()

    if not BASE1_DEV100.exists():
        raise SystemExit(f"LỖI: thiếu {BASE1_DEV100} (Base 1 trên dev100 của chặng 5, style qwen)")
    reference = read_jsonl(BASE1_DEV100)
    print(f"ĐẠT  {BASE1_DEV100.name}: {len(reference)} câu làm tham chiếu tái lập")
    for f in (VQA_METRIC, GATING):
        if not f.exists():
            raise SystemExit(f"LỖI: thiếu {f}")

    if OUT.exists():
        shutil.rmtree(OUT)   # làm sạch gói cũ
    (OUT / "contexts").mkdir(parents=True)
    (OUT / "code" / "app").mkdir(parents=True)
    for split in SPLITS:
        for src in SOURCES:
            name = f"contexts_{src}_{split}.jsonl"
            shutil.copy2(CONTEXT_DIR / name, OUT / "contexts" / name)
    for f in CODE_FILES:
        shutil.copy2(SERVICE_DIR / "app" / f, OUT / "code" / "app" / f)
    shutil.copy2(VQA_METRIC, OUT / "code" / "vqa_metric.py")
    shutil.copy2(GATING, OUT / "code" / "gating.py")
    shutil.copy2(BASE1_DEV100, OUT / "base1_dev100_reference.jsonl")

    config = {
        "vlm": {"model_id": s.model_id, "revision": s.revision, "min_pixels": s.min_pixels,
                "max_pixels": s.max_pixels, "max_new_tokens": s.max_new_tokens,
                "kaggle_dtype": "float16", "decoding": "greedy"},
        "style": STYLE, "sources": SOURCES, "grid": GRID, "n_questions": counts,
        # Phần B: cấu hình thắng ở dev100 chạy trên val với CẢ HAI nguồn context
        # (để báo cáo đủ Adv 1 và Adv 2 theo cùng một prompt)
        "val_sources": SOURCES,
        "laptop_versions": {pkg: safe_version(pkg) for pkg in ("transformers", "torch")},
        "code_sha256": {f: sha256(SERVICE_DIR / "app" / f) for f in ("prompts.py", "vlm.py", "batch.py")},
        # Chặng 7 cho phép lệch 2/50 câu; ở đây 3/100 vì fp16 đôi khi làm tròn khác
        "reproducibility_check": {"n": len(reference), "min_identical": len(reference) - 3},
    }
    (OUT / "stage8_config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")

    zip_path = shutil.make_archive(str(OUT.parent / "okvqa_vqa_stage8"), "zip", OUT)
    print(json.dumps({k: v for k, v in config.items() if k != "grid"}, indent=2, ensure_ascii=False))
    print(f"Đã tạo {zip_path} ({Path(zip_path).stat().st_size / 1e6:.1f} MB)")
    print("Tải lên Kaggle thành Dataset mới tên okvqa-vqa-stage8")


if __name__ == "__main__":
    main()
