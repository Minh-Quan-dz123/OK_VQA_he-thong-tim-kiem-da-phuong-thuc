"""
reranker.py — Tái xếp hạng bằng Cross-Encoder (BGE-Reranker).
============================================================

So sánh Bi-encoder (BGE-M3, chặng 3) và Cross-encoder (reranker, ở đây):

| | Bi-encoder (BGE-M3) | Cross-encoder (BGE-Reranker) |
|---|---|---|
| Cách làm | Encode câu hỏi và đoạn văn RIÊNG, rồi so 2 vector | Đọc câu hỏi và đoạn văn CÙNG LÚC trong một lượt |
| Ví dụ đời thường | So 2 bản tóm tắt viết sẵn | Một người đọc kỹ cả câu hỏi lẫn bài rồi chấm điểm |
| Tốc độ | Rất nhanh (vector đoạn văn tính sẵn từ trước) | Chậm (phải chạy model cho TỪNG cặp) |
| Độ chính xác | Khá | Cao hơn: thấy được từng từ trong câu hỏi khớp với từ nào trong đoạn |
| Dùng cho | Lọc nhanh 27k xuống 50 | Chấm kỹ 20 ứng viên, lấy ra 5 |

Đây là chiến lược "lọc thô rồi lọc tinh", giống tuyển dụng: vòng hồ sơ lọc
nhanh hàng nghìn người (BM25 + Dense), vòng phỏng vấn kỹ chỉ 20 người (reranker).

Điểm đầu ra: normalize=True đưa điểm thô (logit) qua hàm sigmoid
    σ(x) = 1 / (1 + e^(−x))   ∈ (0, 1)
nên điểm dễ đọc như xác suất "đoạn này liên quan tới câu hỏi".
"""
from __future__ import annotations

IGNORE = ["onnx/*", "*.onnx", "*.onnx_data", "imgs/*"]


class Reranker:
    """Bọc FlagReranker của FlagEmbedding, tải đúng revision đã pin."""

    def __init__(self, model_id: str, revision: str, max_length: int, batch_size: int):
        """Tải (lần đầu) và nạp model reranker vào RAM.

        Pin revision vì cùng lý do như BGE-M3: model trên HuggingFace có thể được
        cập nhật, mà kết quả thí nghiệm phải tái lập được.
        use_fp16=False: máy chạy CPU nên dùng fp32 (fp16 chỉ có lợi trên GPU).
        """
        if not revision or revision == "CHANGE_ME":
            raise SystemExit("Chưa pin RERANKER_MODEL_REVISION: chạy python retrieval-service/tools/pin_reranker.py")
        from huggingface_hub import snapshot_download
        from FlagEmbedding import FlagReranker

        local = snapshot_download(model_id, revision=revision, ignore_patterns=IGNORE)
        self.model = FlagReranker(local, use_fp16=False)
        self.model_id, self.revision = model_id, revision
        self.max_length, self.batch_size = max_length, batch_size

    def score(self, query: str, passages: list[str]) -> list[float]:
        """Chấm điểm mức liên quan của từng đoạn văn với query.

        Tham số:
            query    : P_hypo (theo kế hoạch dự án) hoặc câu hỏi gốc
            passages : danh sách văn bản đoạn văn ("tiêu đề\\nnội dung")

        Trả về: danh sách điểm trong (0, 1), CÙNG THỨ TỰ với passages.

        max_length: cặp (query + đoạn văn) dài hơn thì bị cắt bớt phần đuôi.
        Đoạn văn khoảng 300 token, P_hypo khoảng 100 token, nên 512 là vừa đủ.
        """
        if not passages:
            return []
        pairs = [[query, p] for p in passages]
        scores = self.model.compute_score(
            pairs, batch_size=self.batch_size, max_length=self.max_length, normalize=True
        )
        # Khi chỉ có 1 cặp, FlagEmbedding trả về 1 số thay vì danh sách nên phải gói lại
        if isinstance(scores, (int, float)):
            scores = [scores]
        return [float(s) for s in scores]
