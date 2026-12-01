"""
settings.py — Cấu hình hệ thống cuối cùng dùng trong bản demo.
=============================================================

Hệ thống cuối (chặng 12b), chọn bằng kiểm định chéo 5 phần trên val + dev100:

    1. Qwen2.5-VL-7B sinh ứng viên KHÔNG đọc đoạn văn: đáp án Base 1 + 5 đáp án beam search
    2. Thêm đáp án "prompt neo" có đoạn văn (adv1, adv2) của chặng 11
    3. Chấm mỗi ứng viên c bằng log-xác-suất (cộng dồn các token, không phân biệt hoa thường):
            score(c) = noctx(c) + λ · (ctx_adv2(c) − noctx(c)),   λ = 0.1
    4. Chọn ứng viên điểm cao nhất (bằng điểm thì ưu tiên ứng viên đứng trước, tức Base 1)

Giống một giám khảo chấm thi: điểm chính là "model tự tin cỡ nào khi chỉ nhìn ảnh" (noctx),
đoạn văn Wikipedia chỉ được cộng/trừ một phần nhỏ (λ = 0.1) để phá thế phân vân.
"""
from __future__ import annotations

# Cấu hình hệ thống cuối (chặng 12b)
FINAL_SOURCE = "adv2"      # nguồn đoạn văn dùng để chấm: HyDE + Hybrid + Rerank
FINAL_LAMBDA = 0.1         # trọng số của đoạn văn
FINAL_AGG = "sum"          # gộp log-xác-suất các token bằng tổng

# Tham số gọi Retrieval Service ở chế độ chạy thật: giống lúc chạy thí nghiệm
# (run_retrieval.py: K1 = 50, giữ 20 sau RRF; build_contexts.py: lấy top 5)
RETRIEVAL_PARAMS = {"top_k_retrieval": 50, "top_k_fusion": 20, "top_k_rerank": 5, "mode": "hybrid"}
