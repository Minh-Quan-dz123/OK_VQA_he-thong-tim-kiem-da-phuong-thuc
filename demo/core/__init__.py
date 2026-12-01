"""
Lõi của bản demo (không phụ thuộc Gradio, nên test được bằng pytest).

    settings.py : đường dẫn dữ liệu + cấu hình hệ thống cuối (λ = 0.1, tổng log-xác-suất, adv2)
    scoring.py  : xếp hạng ứng viên + chấm VQA Accuracy, DÙNG CHUNG cho cả 2 chế độ
    replay.py   : chế độ xem lại (đọc kết quả có sẵn của 887 câu, không cần GPU)
    live.py     : chế độ chạy thật (gọi GPU backend + Retrieval Service)

Thêm evaluation/src vào sys.path để dùng lại ĐÚNG code đã dùng khi chấm điểm
(verify_select.py, vqa_metric.py): demo và báo cáo không thể lệch nhau.
"""
import sys
from pathlib import Path

_EVAL_SRC = Path(__file__).resolve().parents[2] / "evaluation" / "src"
if str(_EVAL_SRC) not in sys.path:
    sys.path.insert(0, str(_EVAL_SRC))
