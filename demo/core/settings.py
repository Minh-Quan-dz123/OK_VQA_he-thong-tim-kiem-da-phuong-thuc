"""
settings.py — Cấu hình chung của bản demo: đường dẫn dữ liệu và cấu hình hệ thống cuối cùng.
============================================================================================

Hệ thống cuối (chặng 12b), chọn bằng kiểm định chéo 5 phần trên val + dev100:

    1. Qwen2.5-VL-7B sinh ứng viên KHÔNG đọc đoạn văn: đáp án Base 1 + 5 đáp án beam search
    2. Thêm đáp án "prompt neo" có đoạn văn (adv1, adv2) của chặng 11
    3. Chấm mỗi ứng viên c bằng log-xác-suất (cộng dồn các token, không phân biệt hoa thường):
            score(c) = noctx(c) + λ · (ctx_adv2(c) − noctx(c)),   λ = 0.1
    4. Chọn ứng viên điểm cao nhất (bằng điểm thì ưu tiên ứng viên đứng trước, tức Base 1)

Giống một giám khảo chấm thi: điểm chính là "model tự tin cỡ nào khi chỉ nhìn ảnh" (noctx),
đoạn văn Wikipedia chỉ được cộng/trừ một phần nhỏ (λ = 0.1) để phá thế phân vân.

Mọi đường dẫn tính từ thư mục gốc repo và đổi được bằng biến môi trường (xem README của demo).
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# Cấu hình hệ thống cuối (chặng 12b). Đổi ở đây là đổi cả chế độ xem lại lẫn chế độ chạy thật.
FINAL_SOURCE = "adv2"      # nguồn đoạn văn dùng để chấm: HyDE + Hybrid + Rerank
FINAL_LAMBDA = 0.1         # trọng số của đoạn văn
FINAL_AGG = "sum"          # gộp log-xác-suất các token bằng tổng

# Con số đã báo cáo (val, 787 câu), để giao diện hiển thị cạnh con số tính lại từ file
REPORTED = {
    "val": {"base1": 64.90, "final": 67.09, "ci95": (0.66, 3.58), "oracle": 86.12},
}

# Tham số gọi Retrieval Service ở chế độ chạy thật: giống lúc chạy thí nghiệm
# (run_retrieval.py: K1 = 50, giữ 20 sau RRF; build_contexts.py: lấy top 5)
RETRIEVAL_PARAMS = {"top_k_retrieval": 50, "top_k_fusion": 20, "top_k_rerank": 5, "mode": "hybrid"}

SPLITS = ("val", "dev100")


def _path(env: str, default: str) -> Path:
    """Đọc đường dẫn từ biến môi trường (nếu có), không thì dùng mặc định; đường dẫn tương đối
    được tính từ gốc repo (để chạy app từ thư mục nào cũng được)."""
    p = Path(os.getenv(env, default))
    return p if p.is_absolute() else ROOT / p


def data_paths() -> dict[str, Path]:
    """Các thư mục dữ liệu mà chế độ xem lại cần.

    eval       : okvqa_animals_<split>.jsonl (câu hỏi, đáp án đúng, đường dẫn ảnh)
    candidates : candidates_rescored_<split>.jsonl (output chặng 12b tải từ Kaggle)
    contexts   : contexts_<nguồn>_<split>.jsonl (đoạn văn đã truy hồi, chặng 7)
    hyde       : hyde_<split>.jsonl (đoạn văn giả định P_hypo, chặng 6). Không bắt buộc.
    images_root: gốc để ghép với trường image_path của mỗi câu (mặc định là gốc repo)
    """
    return {
        "eval": _path("DEMO_EVAL_DIR", "data/processed/eval"),
        "candidates": _path("DEMO_CANDIDATES_DIR", "data/kaggle/stage12b_output"),
        "contexts": _path("DEMO_CONTEXTS_DIR", "data/processed/contexts"),
        "hyde": _path("DEMO_HYDE_DIR", "data/kaggle/hyde_output"),
        "images_root": _path("DEMO_IMAGES_ROOT", "."),
    }
