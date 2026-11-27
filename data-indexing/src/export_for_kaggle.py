"""
export_for_kaggle.py — BƯỚC 08 (Cách A, phần 1/3): Chuẩn bị dữ liệu mang lên Kaggle.
===================================================================================

Vì sao cần bước này?
    Laptop encode BGE-M3 chỉ được ~0,5 chunk/s, 26.948 chunk mất ~14 giờ.
    GPU miễn phí của Kaggle encode xong trong ~10–30 phút.
    Nhưng Kaggle KHÔNG có PostgreSQL, Qdrant hay code của project, nên ta "đóng gói"
    sẵn những gì Kaggle cần vào một thư mục, rồi upload lên làm Kaggle Dataset.

Script tạo thư mục data/indexes/kaggle_input/ gồm 3 file:

| File                   | Nội dung                                           | Kaggle dùng để      |
|------------------------|----------------------------------------------------|---------------------|
| dense_input_v1.jsonl   | Mỗi dòng {"chunk_id", "text"}; text = index_text() | Encode              |
| kaggle_config.json     | model_id, revision, max_length, câu selftest       | Dùng ĐÚNG cấu hình  |
| bge_m3_selftest.npy    | Vector câu mẫu do LAPTOP encode (sinh ở Bước 3.2)  | So khớp laptop–GPU  |

Điểm quan trọng: văn bản "tiêu đề\\nnội dung" được ghép SẴN ở đây bằng chính
common.index_text(). Kaggle chỉ việc encode nguyên văn, không tự ghép lại, nên
không thể lệch so với BM25 hay so với cách làm trên laptop.

Cách chạy (ở thư mục gốc repo):
    python data-indexing/src/export_for_kaggle.py
"""
from __future__ import annotations

import json
import shutil

from common import ROOT, check_ids, env, index_text, iter_chunks


def main() -> None:
    """Ghi 3 file vào data/indexes/kaggle_input/ và in hướng dẫn upload."""
    out_dir = ROOT / "data" / "indexes" / "kaggle_input"
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- 1. Văn bản cần encode ---------------------------------------------
    # Thứ tự dòng = thứ tự vector Kaggle trả về. Nhờ vậy chỉ cần lưu danh sách
    # chunk_id theo đúng thứ tự là ghép lại được "vector thứ i thuộc chunk nào".
    n, seen = 0, set()
    with (out_dir / "dense_input_v1.jsonl").open("w", encoding="utf-8") as f:
        for rec in iter_chunks():
            check_ids(rec)
            if rec["chunk_id"] in seen:          # chặn trùng ngay từ đầu
                raise ValueError(f"chunk_id trùng: {rec['chunk_id']}")
            seen.add(rec["chunk_id"])
            f.write(json.dumps({"chunk_id": rec["chunk_id"], "text": index_text(rec)}, ensure_ascii=False) + "\n")
            n += 1

    # --- 2. Cấu hình encode: lấy từ .env và từ kết quả selftest ở Bước 3.2 ---
    rev = env("EMBEDDING_MODEL_REVISION")
    if rev == "CHANGE_ME":
        raise SystemExit("Chưa pin revision: chạy pin_model.py và điền EMBEDDING_MODEL_REVISION vào .env trước.")

    selftest_json = ROOT / "data" / "indexes" / "bge_m3_selftest.json"
    selftest_npy = ROOT / "data" / "indexes" / "bge_m3_selftest.npy"
    if not (selftest_json.exists() and selftest_npy.exists()):
        raise SystemExit("Thiếu bge_m3_selftest.*: chạy lại python data-indexing/src/pin_model.py")
    selftest = json.loads(selftest_json.read_text(encoding="utf-8"))
    if selftest["revision"] != rev:
        # Vector mẫu được tạo bằng revision khác thì không dùng làm chuẩn so sánh được
        raise SystemExit("Revision trong .env khác revision của selftest: chạy lại pin_model.py")

    config = {
        "model_id": env("EMBEDDING_MODEL_ID", "BAAI/bge-m3"),
        "revision": rev,
        "max_length": int(env("EMBEDDING_MAX_LENGTH", "512")),
        "selftest_text": selftest["selftest_text"],
        # Phiên bản thư viện trên laptop: Kaggle sẽ cài đúng các bản này
        "laptop_versions": {k: selftest.get(k) for k in ("FlagEmbedding", "transformers", "torch")},
        "num_chunks": n,
    }
    (out_dir / "kaggle_config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")

    # --- 3. Vector chuẩn của laptop -----------------------------------------
    shutil.copy2(selftest_npy, out_dir / "bge_m3_selftest.npy")

    size_mb = sum(p.stat().st_size for p in out_dir.iterdir()) / 1e6
    print(f"Đã xuất {n} chunks -> {out_dir}  (tổng {size_mb:.1f} MB)")
    print("Upload CẢ 3 file trong thư mục này lên Kaggle thành MỘT Dataset.")


if __name__ == "__main__":
    main()