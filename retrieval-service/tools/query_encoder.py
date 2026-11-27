"""
query_encoder.py — Encode văn bản thành V_query bằng BGE-M3, ĐÚNG cấu hình chặng 3.
==================================================================================

Vì sao Retrieval Service cần file này?
    Theo thiết kế, V_query do HyDE Server (chặng 6) tạo rồi gửi sang. Nhưng chặng 6
    chưa làm, nên để THỬ service ngay bây giờ, ta tự encode câu truy vấn ở đây.
    Kế hoạch dự án cho phép điều này: "Retrieval Service có thể nhận P_hypo và
    vector mẫu mà không cần HyDE Server".

Đây cũng là BẢN MẪU cho HyDE Server sau này: HyDE phải encode y hệt như file này.

Cấu hình KHÔNG gõ tay mà đọc từ data/indexes/wikipedia_chunks_v1.meta.json, file
mà chặng 3 ghi lại khi build dense index. Nhờ vậy vector câu hỏi chắc chắn nằm
cùng không gian với vector Wikipedia: cùng model, cùng revision, cùng max_length,
cùng chuẩn hóa L2.
"""
from __future__ import annotations

import json

import numpy as np

from app.config import ROOT

IGNORE = ["onnx/*", "*.onnx", "*.onnx_data", "imgs/*"]


class QueryEncoder:
    """Nạp BGE-M3 một lần, encode nhiều lần."""

    def __init__(self, collection: str = "wikipedia_chunks_v1"):
        """Đọc file meta của dense index rồi nạp đúng model + revision.

        Nạp BGE-M3 trên CPU mất khoảng 30 giây – 1 phút và chiếm ~2,3GB RAM.
        Model đã có trong cache (D:\\cache\\huggingface) nên không tải lại.
        """
        meta_path = ROOT / "data" / "indexes" / f"{collection}.meta.json"
        if not meta_path.exists():
            raise SystemExit(f"Không thấy {meta_path}: hãy hoàn thành chặng 3 trước")
        self.meta = json.loads(meta_path.read_text(encoding="utf-8"))

        from huggingface_hub import snapshot_download
        from FlagEmbedding import BGEM3FlagModel

        local = snapshot_download(self.meta["model_id"], revision=self.meta["revision"], ignore_patterns=IGNORE)
        self.model = BGEM3FlagModel(local, use_fp16=False)

    def encode(self, text: str) -> list[float]:
        """Encode MỘT văn bản thành list 1024 số đã chuẩn hóa L2.

        Các tham số y hệt hàm encode() của chặng 3 (pin_model.py):
            chỉ lấy dense, max_length từ file meta, float32, chuẩn hóa L2.
        Trả về list (không phải numpy array) vì đây là dạng gửi qua JSON/HTTP.
        """
        out = self.model.encode(
            [text], batch_size=1, max_length=int(self.meta["max_length"]),
            return_dense=True, return_sparse=False, return_colbert_vecs=False,
        )
        v = np.asarray(out["dense_vecs"], dtype=np.float32)[0]
        return (v / np.linalg.norm(v)).tolist()
