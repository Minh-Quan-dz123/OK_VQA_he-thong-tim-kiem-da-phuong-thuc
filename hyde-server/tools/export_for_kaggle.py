"""
export_for_kaggle.py — Đóng gói CODE + CẤU HÌNH HyDE để chạy trên Kaggle.
========================================================================

Gói này NHỎ (vài chục KB), vì ảnh và bộ câu hỏi ĐÃ CÓ trong Dataset "okvqa-vqa-input" của
chặng 5. Trên Kaggle gắn CẢ HAI Dataset vào notebook:

| Dataset                  | Chứa                                          | Tạo ở     |
|--------------------------|-----------------------------------------------|-----------|
| okvqa-vqa-input (đã có)  | eval/ (val, dev100), images/ (~885 ảnh)       | chặng 5   |
| okvqa-hyde-code (MỚI)    | code/app/, hyde_config.json, bge_m3_selftest.npy | buổi 6 này |

Nội dung gói mới (data/kaggle/hyde_code/ rồi nén thành okvqa_hyde_code.zip):
    code/app/              toàn bộ hyde-server/app/: hyde_prompt, embedding, vlm (bản sao), hyde_batch, config
    hyde_config.json       cấu hình VLM (từ hyde-server/.env) + BGE-M3 (từ file meta chặng 3)
                           + phiên bản thư viện trên laptop + câu mẫu kiểm thử tương thích
    bge_m3_selftest.npy    "mẫu vân tay" của chặng 3, để kiểm tra BGE-M3 trên GPU khớp chặng 3

Script KIỂM TRA trước khi đóng gói:
    - VLM_MODEL_REVISION trong hyde-server/.env phải TRÙNG vqa-server/.env (cùng một model)
    - hyde-server/app/vlm.py phải GIỐNG HỆT vqa-server/app/vlm.py (dấu giáp lai)

Cách chạy (ở thư mục gốc repo, venv hyde-server):
    python hyde-server/tools/export_for_kaggle.py
"""
from __future__ import annotations

import json
import shutil
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from dotenv import dotenv_values

SERVICE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SERVICE_DIR))

from app.config import ROOT, load_embed_settings, load_vlm_settings  # noqa: E402

OUT = ROOT / "data" / "kaggle" / "hyde_code"


def safe_version(pkg: str) -> str:
    try:
        return version(pkg)
    except PackageNotFoundError:
        return "unknown"


def main() -> None:
    vlm, emb = load_vlm_settings(), load_embed_settings()

    # ---- Kiểm tra 1: cùng revision VLM với VQA Server ----
    if vlm.revision == "CHANGE_ME":
        raise SystemExit("Chưa đặt VLM_MODEL_REVISION trong hyde-server/.env (copy từ vqa-server/.env)")
    vqa_rev = dotenv_values(ROOT / "vqa-server" / ".env").get("VLM_MODEL_REVISION")
    if vqa_rev and vqa_rev != vlm.revision:
        raise SystemExit(f"LỖI: revision VLM của HyDE ({vlm.revision[:10]}) khác VQA ({vqa_rev[:10]})")

    # ---- Kiểm tra 2: dấu giáp lai vlm.py ----
    src = ROOT / "vqa-server" / "app" / "vlm.py"
    if src.exists() and src.read_bytes() != (SERVICE_DIR / "app" / "vlm.py").read_bytes():
        raise SystemExit("LỖI: hyde-server/app/vlm.py khác vqa-server/app/vlm.py. "
                         "Chạy: Copy-Item vqa-server/app/vlm.py hyde-server/app/vlm.py")

    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "code" / "app").mkdir(parents=True)
    for f in (SERVICE_DIR / "app").glob("*.py"):
        shutil.copy2(f, OUT / "code" / "app" / f.name)

    selftest = json.loads((ROOT / "data" / "indexes" / "bge_m3_selftest.json").read_text(encoding="utf-8"))
    shutil.copy2(ROOT / "data" / "indexes" / "bge_m3_selftest.npy", OUT / "bge_m3_selftest.npy")

    config = {
        "vlm": {"model_id": vlm.model_id, "revision": vlm.revision, "min_pixels": vlm.min_pixels,
                "max_pixels": vlm.max_pixels, "max_new_tokens": vlm.max_new_tokens},
        "embed": {"model_id": emb.model_id, "revision": emb.revision, "max_length": emb.max_length, "dim": emb.dim},
        "laptop_versions": {p: safe_version(p) for p in ("transformers", "FlagEmbedding", "torch")},
        "selftest_text": selftest["selftest_text"],
    }
    (OUT / "hyde_config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")

    zip_path = shutil.make_archive(str(OUT.parent / "okvqa_hyde_code"), "zip", root_dir=OUT)
    n_files = len(list((OUT / "code" / "app").glob("*.py")))
    print(f"Kiểm tra revision VLM và vlm.py: ĐẠT")
    print(f"Code: {n_files} file | VLM {vlm.revision[:10]}... | BGE-M3 {emb.revision[:10]}...")
    print(f"Đã tạo {zip_path} ({Path(zip_path).stat().st_size / 1e3:.0f} KB)")
    print("Upload file zip này lên Kaggle thành Dataset MỚI (ví dụ: okvqa-hyde-code).")


if __name__ == "__main__":
    main()
