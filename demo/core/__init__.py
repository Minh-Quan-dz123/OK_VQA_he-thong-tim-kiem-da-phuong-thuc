"""
Lõi của bản demo (không phụ thuộc Gradio, nên test được bằng pytest).

    settings.py : cấu hình hệ thống cuối (λ = 0.1, tổng log-xác-suất, adv2)
    scoring.py  : xếp hạng ứng viên + chấm VQA Accuracy
    live.py     : gọi GPU backend + Retrieval Service để trả lời một câu hỏi

Thêm evaluation/src vào sys.path để dùng lại ĐÚNG code đã dùng khi chấm điểm
(verify_select.py, vqa_metric.py): demo và báo cáo không thể lệch nhau.
"""
import sys
from pathlib import Path

_EVAL_SRC = Path(__file__).resolve().parents[2] / "evaluation" / "src"
if str(_EVAL_SRC) not in sys.path:
    sys.path.insert(0, str(_EVAL_SRC))
