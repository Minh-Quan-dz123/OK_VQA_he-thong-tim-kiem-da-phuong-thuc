"""
pin_vlm.py — "Đóng đinh" phiên bản Qwen2.5-VL-3B-Instruct và tải model về cache.
=================================================================================

Giống pin_model.py (chặng 3) và pin_reranker.py (chặng 4):
    1. Hỏi HuggingFace commit hash mới nhất
    2. Tải model đúng revision đó: ~7,5GB, vào D:\\cache\\huggingface (theo HF_HOME của máy bạn)
    3. In dòng VLM_MODEL_REVISION=... để dán vào vqa-server/.env

Script CHỈ tải, không nạp model vào RAM. Chạy thử trả lời câu hỏi là việc của try_vqa.py.
Mạng chập chờn thì cứ chạy lại: snapshot_download tải tiếp phần còn thiếu.

Cách chạy (ở thư mục gốc repo, venv vqa-server đang bật):
    python vqa-server/tools/pin_vlm.py
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import load_vlm_settings  # noqa: E402


def main() -> None:
    from huggingface_hub import HfApi, snapshot_download

    s = load_vlm_settings()
    rev = s.revision if s.revision != "CHANGE_ME" else HfApi().model_info(s.model_id).sha
    print(f"Model: {s.model_id}\nRevision: {rev}\nĐang tải (~7,5GB, lần đầu mất khá lâu)...")
    t0 = time.time()
    local = snapshot_download(s.model_id, revision=rev)
    size = sum(f.stat().st_size for f in Path(local).rglob("*") if f.is_file()) / 1e9
    print(f"Xong sau {time.time() - t0:.0f} giây | {size:.1f} GB tại {local}")
    print(f"HF_HOME = {os.getenv('HF_HOME', '(mặc định)')}")
    print(f"\n==> Dán vào vqa-server/.env:\nVLM_MODEL_REVISION={rev}")


if __name__ == "__main__":
    main()
