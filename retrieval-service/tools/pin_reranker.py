"""
pin_reranker.py — "Đóng đinh" phiên bản BGE-Reranker và chạy thử.
=================================================================

Giống pin_model.py của chặng 3, nhưng cho reranker:
    1. Hỏi HuggingFace commit hash mới nhất của BAAI/bge-reranker-base
    2. Tải model đúng revision đó (~1,1GB, bỏ qua bản ONNX)
    3. Chấm thử 3 cặp để kiểm tra model hoạt động hợp lý
    4. In ra dòng RERANKER_MODEL_REVISION=... để dán vào retrieval-service/.env

Vì sao chọn bge-reranker-BASE (không phải large hay v2-m3)?
    - Kế hoạch dự án đã chọn BGE-Reranker-Base cho bản nguyên mẫu.
    - ~278 triệu tham số, nhỏ hơn BGE-M3 khoảng 2 lần, nên chạy CPU chấp nhận được:
      20 cặp mỗi câu hỏi mất khoảng vài giây.

Cách chạy (ở thư mục gốc repo, venv của retrieval-service đang bật):
    python retrieval-service/tools/pin_reranker.py
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

# Cho phép "from app..." khi chạy file này trực tiếp: thêm thư mục retrieval-service/ vào đường tìm module
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.reranker import Reranker  # noqa: E402  (import sau khi chỉnh sys.path là cố ý)

MODEL_ID = os.getenv("RERANKER_MODEL_ID", "BAAI/bge-reranker-base")

# Câu truy vấn kiểu P_hypo và 3 đoạn văn có mức liên quan giảm dần.
# Model hoạt động đúng thì điểm phải giảm dần theo đúng thứ tự này.
QUERY = "Giant pandas eat almost nothing but bamboo, spending up to 14 hours a day feeding."
PASSAGES = [
    "Giant panda\nThe giant panda's diet is over 99% bamboo; it eats shoots and leaves.",   # rất liên quan
    "Red panda\nThe red panda also feeds mainly on bamboo but is not closely related.",     # hơi liên quan
    "Polar bear\nPolar bears hunt seals from the edge of the Arctic sea ice.",              # không liên quan
]


def main() -> None:
    from huggingface_hub import HfApi

    rev = os.getenv("RERANKER_MODEL_REVISION", "")
    if not rev or rev == "CHANGE_ME":
        rev = HfApi().model_info(MODEL_ID).sha   # commit mới nhất, dài 40 ký tự
    print(f"Model: {MODEL_ID}\nRevision: {rev}")

    t0 = time.time()
    rr = Reranker(MODEL_ID, rev, max_length=512, batch_size=8)
    print(f"Nạp model mất {time.time() - t0:.1f} giây")

    t0 = time.time()
    scores = rr.score(QUERY, PASSAGES)
    print(f"Chấm 3 cặp mất {time.time() - t0:.2f} giây")
    for s, p in zip(scores, PASSAGES):
        print(f"  {s:.4f}  {p.splitlines()[0]}")

    if not (scores[0] > scores[1] > scores[2]):
        print("⚠️ Thứ tự điểm không như kỳ vọng: gửi kết quả này để kiểm tra")
    else:
        print("✅ Điểm giảm dần đúng thứ tự liên quan")
    print(f"\n==> Dán vào retrieval-service/.env:\nRERANKER_MODEL_REVISION={rev}")


if __name__ == "__main__":
    main()
