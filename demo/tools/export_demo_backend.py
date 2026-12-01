"""
export_demo_backend.py — Đóng gói CODE + CẤU HÌNH của GPU backend để chạy trên Kaggle.
====================================================================================

Gói này nhỏ (vài trăm KB): model tải từ Hugging Face trên Kaggle, đúng revision đã dùng khi chạy
thí nghiệm. Nội dung (data/kaggle/demo_backend/, nén thành okvqa_demo_backend.zip):

    code/app/            vqa-server/app (prompts, vlm, ...)
    code/hyde_app/       hyde-server/app (hyde_prompt, embedding, ...), đổi tên để không trùng `app`
    code/*.py            verify_select, gating, vqa_metric (evaluation/src)
    code/demo_backend/   engine, server, loader, mock (demo/backend)
    demo_backend_config.json
    bge_m3_selftest.npy  "mẫu vân tay" BGE-M3 của chặng 3 (kiểm tra vector khớp Qdrant)
    base1_dev100.jsonl   đáp án Base 1 chặng 9 (kiểm tra 7B trên Kaggle tái lập đúng)

Cấu hình lấy từ các gói đã chạy, không gõ tay (gõ tay dễ lệch với cái đã báo cáo):
    - Qwen 7B          : data/kaggle/stage12_input/stage12_config.json   (chặng 12)
    - prompt neo        : trường prompt_cfg trong data/kaggle/stage11_output/stage8_adv2_val.jsonl
    - Qwen 3B + BGE-M3  : data/kaggle/hyde_code/hyde_config.json          (chặng 6)

Cách chạy (ở thư mục gốc repo):
    python demo/tools/export_demo_backend.py
Rồi upload okvqa_demo_backend.zip lên Kaggle thành Dataset tên okvqa-demo-backend.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KAGGLE = ROOT / "data" / "kaggle"
OUT = KAGGLE / "demo_backend"

STAGE12_CFG = KAGGLE / "stage12_input" / "stage12_config.json"
STAGE11_ADV2 = KAGGLE / "stage11_output" / "stage8_adv2_val.jsonl"
HYDE_DIR = KAGGLE / "hyde_code"
STAGE9_BASE1 = KAGGLE / "stage9_output" / "base1_dev100.jsonl"
SELFTEST = ROOT / "data" / "indexes" / "bge_m3_selftest.npy"

# Chia bộ nhớ trên 2 GPU T4 (~14.7GiB mỗi GPU):
#   GPU 0: Qwen 3B (~7GiB)  + phần đầu Qwen 7B (tối đa 5.5GiB)
#   GPU 1: phần còn lại Qwen 7B (~10GiB) + BGE-M3 (~2.2GiB) + bộ nhớ tạm khi chấm ứng viên
MAX_MEMORY_7B = {"0": "5.5GiB", "1": "10.5GiB"}
# Chấm 4 chuỗi mỗi lần (chặng 12b dùng 8 khi chỉ có 7B trên máy): ít bộ nhớ tạm hơn, kết quả y hệt
BATCH_SIZE = 4


def need(path: Path, hint: str) -> Path:
    """Dừng với hướng dẫn rõ ràng nếu thiếu file đầu vào."""
    if not path.exists():
        raise SystemExit(f"LỖI: thiếu {path}\n  -> {hint}")
    return path


def copy_py(src_dir: Path, dst_dir: Path, names: list[str] | None = None) -> int:
    """Chép file .py (tất cả, hoặc theo danh sách) từ src_dir sang dst_dir; trả về số file đã chép."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    files = [src_dir / n for n in names] if names else sorted(src_dir.glob("*.py"))
    for f in files:
        shutil.copy2(f, dst_dir / f.name)
    return len(files)


def anchor_prompt() -> dict:
    """Cấu hình prompt neo đã dùng để sinh đáp án neo của chặng 11 (đọc từ chính file kết quả)."""
    with need(STAGE11_ADV2, "tải output chặng 11 về data/kaggle/stage11_output/").open(encoding="utf-8") as f:
        row = json.loads(f.readline())
    cfg = row.get("prompt_cfg")
    if not cfg or cfg.get("layout") != "anchor":
        raise SystemExit(f"LỖI: {STAGE11_ADV2.name} không có prompt_cfg layout=anchor (prompt_cfg={cfg})")
    return cfg


def main() -> None:
    cfg12 = json.loads(need(STAGE12_CFG, "chạy python vqa-server/tools/export_stage12_for_kaggle.py").read_text("utf-8"))
    hyde = json.loads(need(HYDE_DIR / "hyde_config.json",
                           "chạy python hyde-server/tools/export_for_kaggle.py").read_text("utf-8"))
    need(STAGE9_BASE1, "tải output chặng 9 (Qwen 7B) về data/kaggle/stage9_output/")
    need(SELFTEST, "file của chặng 3 (data/indexes/bge_m3_selftest.npy)")

    vqa_vlm = ROOT / "vqa-server" / "app" / "vlm.py"
    if vqa_vlm.read_bytes() != (ROOT / "hyde-server" / "app" / "vlm.py").read_bytes():
        raise SystemExit("LỖI: hyde-server/app/vlm.py khác vqa-server/app/vlm.py: chép lại cho giống hệt")

    if OUT.exists():
        shutil.rmtree(OUT)
    code = OUT / "code"
    n = copy_py(ROOT / "vqa-server" / "app", code / "app")
    n += copy_py(ROOT / "hyde-server" / "app", code / "hyde_app")
    n += copy_py(ROOT / "evaluation" / "src", code, ["vqa_metric.py", "gating.py", "verify_select.py"])
    n += copy_py(ROOT / "demo" / "backend", code / "demo_backend")
    shutil.copy2(SELFTEST, OUT / "bge_m3_selftest.npy")
    shutil.copy2(STAGE9_BASE1, OUT / "base1_dev100.jsonl")

    config = {
        "vlm_7b": cfg12["vlm"],
        "vlm_3b": hyde["vlm"],
        "embed": hyde["embed"],
        "selftest_text": hyde["selftest_text"],
        "max_memory_7b": MAX_MEMORY_7B,
        "engine": {
            "style": cfg12["style"], "n_beams": cfg12["n_beams"], "anchor_sources": ["adv1", "adv2"],
            "anchor_prompt": anchor_prompt(), "ctx_prompt": cfg12["ctx_prompt"], "score_sources": ["adv2"],
            "batch_size": BATCH_SIZE, "final": {"source": "adv2", "lam": 0.1, "agg": "sum"},
        },
        "laptop_versions": {"transformers": cfg12["laptop_versions"].get("transformers"),
                            "FlagEmbedding": hyde["laptop_versions"].get("FlagEmbedding")},
    }
    (OUT / "demo_backend_config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    zip_path = shutil.make_archive(str(KAGGLE / "okvqa_demo_backend"), "zip", root_dir=OUT)
    print(json.dumps({k: config[k] for k in ("vlm_7b", "vlm_3b", "engine")}, indent=2, ensure_ascii=False))
    print(f"Đã chép {n} file code")
    print(f"Đã tạo {zip_path} ({Path(zip_path).stat().st_size / 1e3:.0f} KB)")
    print("Upload file zip này lên Kaggle thành Dataset tên okvqa-demo-backend")


if __name__ == "__main__":
    sys.exit(main())
