"""
app.py — Giao diện đơn giản: tải ảnh lên, nhập câu hỏi, model trả lời.
=====================================================================

Phía sau giao diện là toàn bộ hệ thống cuối (chặng 12b):
    HyDE (Kaggle) -> Retrieval Service (laptop) -> Qwen 7B sinh + chấm ứng viên (Kaggle) -> đáp án

Chạy (ở thư mục gốc repo):
    $env:DEMO_BACKEND_URL="https://....trycloudflare.com"   # notebook Kaggle in ra
    $env:DEMO_BACKEND_TOKEN="...."                           # notebook Kaggle in ra
    python demo/app.py                                       # mở http://127.0.0.1:7860

DEMO_RETRIEVAL_URL mặc định http://127.0.0.1:8002 (Retrieval Service trên laptop).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import gradio as gr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from demo.core.live import LiveClient, LiveError  # noqa: E402

BACKEND_URL = os.getenv("DEMO_BACKEND_URL", "")
BACKEND_TOKEN = os.getenv("DEMO_BACKEND_TOKEN", "")
RETRIEVAL_URL = os.getenv("DEMO_RETRIEVAL_URL", "http://127.0.0.1:8002")


def answer(image, question: str) -> str:
    """Gửi ảnh + câu hỏi qua hệ thống, trả về đáp án (hoặc thông báo lỗi dễ hiểu)."""
    if image is None:
        return "Chưa chọn ảnh"
    if not (question or "").strip():
        return "Chưa nhập câu hỏi"
    if not BACKEND_URL:
        return "Chưa đặt DEMO_BACKEND_URL (địa chỉ notebook Kaggle in ra ở cell 4)"
    client = LiveClient(BACKEND_URL, RETRIEVAL_URL, BACKEND_TOKEN)
    try:
        return client.run(image, question)["answer"]["chosen"]
    except LiveError as e:
        return f"Lỗi: {e}"
    finally:
        client.http.close()


demo = gr.Interface(
    fn=answer,
    inputs=[gr.Image(type="pil", label="Ảnh"),
            gr.Textbox(label="Câu hỏi (tiếng Anh)", placeholder="What is this animal known for?")],
    outputs=gr.Textbox(label="Trả lời"),
    title="OK-VQA: hỏi đáp về ảnh động vật",
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
