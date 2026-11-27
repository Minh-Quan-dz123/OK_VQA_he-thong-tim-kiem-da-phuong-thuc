"""
pin_model.py — BƯỚC 01/08: "Đóng đinh" phiên bản BGE-M3 và tự kiểm tra encoder.
===============================================================================

Vì sao phải pin revision?
    Trên HuggingFace, "BAAI/bge-m3" giống một kho Git: tác giả có thể cập nhật
    trọng số bất kỳ lúc nào. Nếu hôm nay encode Wikipedia bằng bản A, tháng sau
    HyDE encode câu hỏi bằng bản B, hai bên nằm ở hai "hệ tọa độ" khác nhau.
    Cosine giữa chúng trở nên vô nghĩa, dù cùng tên model và cùng 1024 chiều.

    Revision (commit hash) giống số khung số máy của xe: chỉ đúng một chiếc.

Script này:
    1. Hỏi HuggingFace commit hash MỚI NHẤT của BGE-M3 (nếu .env chưa có)
    2. Tải model đúng revision đó (bỏ bản ONNX, đỡ ~2GB)
    3. Encode một câu mẫu, kiểm tra ra đúng 1024 chiều và độ dài vector = 1
    4. Lưu vector mẫu. Sau này HyDE encode lại cùng câu và so sánh (BƯỚC 10)

Các hàm load_encoder(), encode(), library_versions() cũng được
build_dense_index.py import lại, để hai nơi chắc chắn encode giống hệt nhau.

Cách chạy (ở thư mục gốc repo):
    python data-indexing/src/pin_model.py
    -> copy dòng EMBEDDING_MODEL_REVISION=... in ra, dán vào data-indexing/.env
"""
from __future__ import annotations

import json
import os

import numpy as np

from common import DENSE_DIM, ROOT, env

# Các file trong repo model KHÔNG cần tải:
#   onnx/*  : bản ONNX của model (~2,2GB), mình dùng bản PyTorch nên bỏ qua
#   imgs/*  : ảnh minh họa trong README của model
IGNORE = ["onnx/*", "*.onnx", "*.onnx_data", "imgs/*"]

# Câu mẫu cố định để kiểm tra tính tương thích giữa các module.
# Có dạng "tiêu đề\nnội dung" giống index_text() để mô phỏng đúng đầu vào thật.
SELFTEST_TEXT = "Giraffe\nThe okapi is the closest living relative of the giraffe."


def resolve_revision(model_id: str) -> str:
    """Trả về commit hash sẽ dùng.

    - .env đã có EMBEDDING_MODEL_REVISION (khác "CHANGE_ME") -> dùng giá trị đó (đã pin)
    - Chưa có -> hỏi HuggingFace commit mới nhất (chỉ xảy ra ở LẦN ĐẦU chạy pin_model.py)

    model_info(...).sha là mã commit dài 40 ký tự, ví dụ "5617a9f61b..."
    """
    rev = os.getenv("EMBEDDING_MODEL_REVISION", "")
    if rev and rev != "CHANGE_ME":
        return rev
    from huggingface_hub import HfApi

    return HfApi().model_info(model_id).sha


def load_encoder():
    """Tải (lần đầu) và khởi tạo BGE-M3 đúng revision đã pin.

    snapshot_download:
        - Lần đầu: tải model về cache (C:\\Users\\<bạn>\\.cache\\huggingface), khoảng 2,3GB
        - Các lần sau: thấy có sẵn trong cache thì dùng luôn, không tải lại
        - Trả về đường dẫn thư mục model trên máy

    BGEM3FlagModel(..., use_fp16=False):
        fp16 = số thực 16 bit, chỉ chạy nhanh trên GPU. Máy bạn chạy CPU nên
        phải dùng fp32 (mặc định); bật fp16 trên CPU sẽ chậm hơn hoặc lỗi.
        Không có GPU NVIDIA nên thư viện tự chọn CPU.

    Trả về: (model, model_id, revision)
    """
    from huggingface_hub import snapshot_download
    from FlagEmbedding import BGEM3FlagModel

    model_id = env("EMBEDDING_MODEL_ID", "BAAI/bge-m3")
    rev = resolve_revision(model_id)
    local = snapshot_download(model_id, revision=rev, ignore_patterns=IGNORE)
    model = BGEM3FlagModel(local, use_fp16=False)
    return model, model_id, rev


def encode(model, texts: list[str]) -> np.ndarray:
    """Biến một danh sách văn bản thành ma trận vector dense, kích thước (số văn bản, 1024).

    BGE-M3 có thể sinh 3 loại đầu ra; hợp đồng 00.2 chỉ dùng loại dense:
        return_dense=True          : 1 vector 1024 chiều / văn bản   <- DÙNG
        return_sparse=False        : trọng số từng từ (kiểu BM25 học được)
        return_colbert_vecs=False  : 1 vector cho MỖI token (rất tốn bộ nhớ)

    batch_size : số văn bản đưa vào model cùng lúc. Lớn hơn thì nhanh hơn nhưng tốn RAM.
                 8 là mức an toàn cho laptop.
    max_length : số token tối đa; dài hơn thì cắt bớt. Chunk 200 từ ≈ 260–320 token,
                 nên 512 là đủ, không bị cắt.

    Chuẩn hóa L2 (mỗi vector chia cho độ dài của nó):

        v̂ = v / ‖v‖₂      =>   ‖v̂‖₂ = 1

    Khi mọi vector dài bằng 1 thì cosine(a, b) = a · b (tích vô hướng), tính rất nhanh.
    BGE-M3 vốn đã chuẩn hóa sẵn; làm lại một lần nữa không đổi kết quả mà an toàn hơn.

    float32: kiểu dữ liệu hợp đồng quy định, 1024 × 4 byte = 4KB mỗi vector.
    """
    out = model.encode(
        texts,
        batch_size=int(env("EMBEDDING_BATCH_SIZE", "8")),
        max_length=int(env("EMBEDDING_MAX_LENGTH", "512")),
        return_dense=True, return_sparse=False, return_colbert_vecs=False,
    )
    vecs = np.asarray(out["dense_vecs"], dtype=np.float32)
    # axis=1: tính độ dài theo từng HÀNG (mỗi hàng là 1 vector)
    # keepdims=True: giữ kích thước (n, 1) để chia được cho ma trận (n, 1024)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    return vecs


def library_versions() -> dict:
    """Ghi lại phiên bản các thư viện ảnh hưởng tới vector.

    Khác phiên bản FlagEmbedding/transformers có thể làm vector lệch chút ít.
    Lưu lại để HyDE cài đúng phiên bản giống vậy.
    """
    from importlib.metadata import version

    out = {}
    for pkg in ("FlagEmbedding", "torch", "transformers"):
        try:
            out[pkg] = version(pkg)
        except Exception:
            out[pkg] = "unknown"
    return out


if __name__ == "__main__":
    model, model_id, rev = load_encoder()

    # Encode câu mẫu, v có kích thước (1, 1024)
    v = encode(model, [SELFTEST_TEXT])
    # assert: kiểm tra điều kiện; sai thì dừng kèm thông báo
    assert v.shape == (1, DENSE_DIM), f"Sai số chiều: {v.shape}"

    out_dir = ROOT / "data" / "indexes"
    out_dir.mkdir(parents=True, exist_ok=True)
    # .npy là định dạng nhị phân của numpy: lưu đúng từng bit, đọc lại bằng np.load
    np.save(out_dir / "bge_m3_selftest.npy", v)

    info = {"model_id": model_id, "revision": rev, "selftest_text": SELFTEST_TEXT,
            "norm": float(np.linalg.norm(v)),   # phải ≈ 1.0
            **library_versions()}               # ** = "trải" dict con vào dict lớn
    (out_dir / "bge_m3_selftest.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))
    print(f"\n==> Dán vào data-indexing/.env:\nEMBEDDING_MODEL_REVISION={rev}")