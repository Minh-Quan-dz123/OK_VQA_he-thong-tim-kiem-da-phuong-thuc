"""
embedding.py — Encode P_hypo thành V_query bằng BGE-M3, GIỐNG HỆT chặng 3.
=========================================================================

Đây là nửa thứ hai của Multimodal HyDE:

    ảnh + câu hỏi ──► Qwen2.5-VL ──► P_hypo ──► [BGE-M3: FILE NÀY] ──► V_query (1024 số) ──► Qdrant

Hợp đồng 00.2 (chặng 3) yêu cầu HyDE và Data Indexing dùng CÙNG:
    model_id, revision, đầu ra dense_vecs, max_length, chuẩn hóa L2, float32, không thêm prefix.
Lệch BẤT KỲ thông số nào thì V_query và vector Wikipedia nằm ở hai "hệ tọa độ" khác nhau:
cosine vẫn tính ra con số, nhưng con số đó vô nghĩa. Giống đo nhiệt độ một nơi bằng °C,
nơi kia bằng °F rồi đem so: số nào cũng có, nhưng so với nhau thì sai.

File này lặp lại ĐÚNG các bước của pin_model.encode() (chặng 3) và query_encoder.py (chặng 4).
tools/check_compat.py dùng "mẫu vân tay" của chặng 3 để CHỨNG MINH điều đó.
"""
from __future__ import annotations

import numpy as np

from .config import EmbedSettings

IGNORE = ["onnx/*", "*.onnx", "*.onnx_data", "imgs/*"]


class HydeEncoder:
    """Nạp BGE-M3 một lần, encode nhiều lần."""

    def __init__(self, s: EmbedSettings):
        """Tải (lần đầu) đúng revision của chặng 3 và nạp model lên thiết bị trong cấu hình.

        use_fp16=False: tính bằng float32 GIỐNG chặng 3 (kể cả khi chạy GPU). Ở chặng 3,
        encode trên GPU Kaggle bằng fp32 cho kết quả khớp laptop tới 1e-7, nên giữ nguyên.
        """
        from huggingface_hub import snapshot_download
        from FlagEmbedding import BGEM3FlagModel

        self.s = s
        local = snapshot_download(s.model_id, revision=s.revision, ignore_patterns=IGNORE)
        try:
            # devices=[...]: chỉ định ĐÚNG một thiết bị. Trên Kaggle là "cuda:1" (GPU thứ 2),
            # để không giành GPU 1 với Qwen2.5-VL. Một thiết bị thì FlagEmbedding cũng không
            # bật chế độ đa tiến trình (hay bị treo trong notebook, xem chặng 3).
            self.model = BGEM3FlagModel(local, use_fp16=False, devices=[s.device])
        except TypeError:
            # Bản FlagEmbedding cũ không có tham số devices: để thư viện tự chọn thiết bị
            self.model = BGEM3FlagModel(local, use_fp16=False)

    def encode(self, texts: list[str]) -> np.ndarray:
        """Encode nhiều văn bản, trả về ma trận (len(texts), 1024) float32 đã chuẩn hóa L2.

        Y hệt pin_model.encode() của chặng 3:
            return_dense=True, return_sparse=False, return_colbert_vecs=False,
            max_length theo file meta, ép float32, chia cho độ dài để ‖v‖ = 1.
        """
        out = self.model.encode(
            texts, batch_size=self.s.batch_size, max_length=self.s.max_length,
            return_dense=True, return_sparse=False, return_colbert_vecs=False,
        )
        v = np.asarray(out["dense_vecs"], dtype=np.float32)
        if v.ndim == 1:                 # một văn bản thì một số bản FlagEmbedding trả về mảng 1 chiều
            v = v[None, :]
        if v.shape[1] != self.s.dim:
            raise RuntimeError(f"BGE-M3 trả về {v.shape[1]} chiều, hợp đồng yêu cầu {self.s.dim}")
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    def encode_one(self, text: str) -> list[float]:
        """Encode MỘT văn bản, trả về list số (dạng gửi được qua JSON cho Retrieval Service)."""
        return self.encode([text])[0].tolist()


def compare_vectors(a: np.ndarray, b: np.ndarray) -> dict:
    """So hai vector (đã chuẩn hóa): cosine và sai khác lớn nhất trên từng chiều.

    cosine        : 1,0 nghĩa là CÙNG HƯỚNG tuyệt đối
    max_abs_diff  : sai khác lớn nhất ở một chiều bất kỳ; cùng máy, cùng phiên bản thì kỳ vọng ~0
    """
    a = np.asarray(a, dtype=np.float32).ravel()
    b = np.asarray(b, dtype=np.float32).ravel()
    if a.shape != b.shape:
        raise ValueError(f"Hai vector khác số chiều: {a.shape} và {b.shape}")
    cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    return {"cosine": cos, "max_abs_diff": float(np.abs(a - b).max())}
