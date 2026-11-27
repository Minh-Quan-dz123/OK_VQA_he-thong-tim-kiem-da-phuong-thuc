"""
import_dense_vectors.py — BƯỚC 08 (Cách A, phần 3/3): Nạp vector encode trên Kaggle vào Qdrant.
==============================================================================================

Đầu vào: 3 file tải về từ Output của notebook Kaggle, đặt vào data/indexes/kaggle_output/
    embeddings_v1.npy   ma trận (số chunk × 1024), float32; hàng i là vector của chunk_ids[i]
    chunk_ids_v1.json   danh sách chunk_id theo ĐÚNG thứ tự các hàng
    kaggle_meta.json    thông tin lần encode trên Kaggle (GPU, phiên bản, kết quả selftest)

Trước khi ghi vào Qdrant, script KIỂM TRA KỸ, giống kiểm hàng nhập khẩu trước khi cho vào kho:

| # | Kiểm tra                                               | Bắt được lỗi gì                       |
|---|--------------------------------------------------------|---------------------------------------|
| 1 | Số hàng vector = số chunk_id, mỗi vector 1024 chiều    | File tải về bị thiếu hoặc hỏng         |
| 2 | Không có NaN/vô cùng; độ dài mỗi vector ≈ 1            | Encode lỗi, quên chuẩn hóa             |
| 3 | Tập chunk_id khớp ĐÚNG với chunks.jsonl hiện tại       | Encode nhầm bản corpus cũ              |
| 4 | Encode lại vài chunk bằng LAPTOP rồi so với vector GPU | Kaggle dùng model/revision khác        |

Kiểm tra số 4 là "bằng chứng" quan trọng nhất. Nó chứng minh vector làm trên GPU
nằm cùng không gian với vector HyDE sẽ tạo trên laptop sau này:

    cos(v_laptop, v_kaggle) ≥ 0.999   =>   coi như giống hệt

Sau đó upsert vào Qdrant. Dùng cùng UUIDv5, nên 200 điểm làm thử trước đó
chỉ bị ghi đè, không sinh điểm trùng.

Cách chạy (ở thư mục gốc repo, Docker đang chạy):
    python data-indexing/src/import_dense_vectors.py
    python data-indexing/src/import_dense_vectors.py --verify 5     # so khớp 5 chunk thay vì 3
"""
from __future__ import annotations

import argparse
import json
import random
import time

import numpy as np
from qdrant_client import models

from build_dense_index import client, ensure_collection, search, upsert_with_retry
from common import DENSE_DIM, ROOT, check_ids, chunk_uuid, env, index_text, iter_chunks
from pin_model import encode, library_versions, load_encoder

PAYLOAD_FIELDS = ("chunk_id", "document_id", "title", "domain", "source")


def load_kaggle_output(in_dir):
    """Đọc 3 file kết quả từ Kaggle và chạy kiểm tra số 1 và số 2.

    np.load(..., mmap_mode="r"): ánh xạ file vào bộ nhớ thay vì đọc hết một lần.
    Ma trận 26.948 × 1024 × 4 byte ≈ 110MB vẫn nhỏ, nhưng cách này giúp script
    không tốn RAM gấp đôi khi cắt lô.

    Trả về: (vecs, ids, meta)
    """
    vec_path = in_dir / "embeddings_v1.npy"
    ids_path = in_dir / "chunk_ids_v1.json"
    meta_path = in_dir / "kaggle_meta.json"
    for p in (vec_path, ids_path, meta_path):
        if not p.exists():
            raise SystemExit(f"Thiếu file {p}. Tải đủ 3 file từ Output của notebook Kaggle về thư mục này.")

    vecs = np.load(vec_path, mmap_mode="r")
    ids = json.loads(ids_path.read_text(encoding="utf-8"))
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    # --- Kiểm tra 1: kích thước ---
    if vecs.ndim != 2 or vecs.shape[1] != DENSE_DIM:
        raise SystemExit(f"Sai kích thước ma trận: {vecs.shape}, cần (N, {DENSE_DIM})")
    if vecs.shape[0] != len(ids):
        raise SystemExit(f"Số vector ({vecs.shape[0]}) khác số chunk_id ({len(ids)})")
    if len(set(ids)) != len(ids):
        raise SystemExit("chunk_ids_v1.json có ID trùng")
    if vecs.dtype != np.float32:
        raise SystemExit(f"Kiểu dữ liệu {vecs.dtype}, hợp đồng yêu cầu float32")

    # --- Kiểm tra 2: giá trị hợp lệ và đã chuẩn hóa ---
    # Tính theo lô 4096 hàng để không phải nạp cả ma trận một lần
    for i in range(0, len(ids), 4096):
        block = np.asarray(vecs[i:i + 4096])
        if not np.isfinite(block).all():
            raise SystemExit(f"Có NaN/vô cùng trong các hàng {i}–{i + len(block)}")
        norms = np.linalg.norm(block, axis=1)
        if np.abs(norms - 1).max() > 1e-3:
            raise SystemExit(f"Vector chưa chuẩn hóa L2 (các hàng {i}–{i + len(block)})")

    print(f"Đọc {len(ids)} vector {DENSE_DIM} chiều từ Kaggle: kích thước, giá trị, chuẩn hóa đều ✅")
    st = meta.get("selftest", {})
    print(f"Selftest trên Kaggle: cos(laptop, GPU) = {st.get('cosine')}  | max lệch = {st.get('max_abs_diff')}")
    return vecs, ids, meta


def match_chunks(ids):
    """Kiểm tra 3: tập chunk_id từ Kaggle phải trùng KHÍT với chunks.jsonl hiện tại.

    Phép toán trên tập hợp:
        thiếu = chunks.jsonl \\ Kaggle   (có trong corpus nhưng chưa được encode)
        thừa  = Kaggle \\ chunks.jsonl   (encode từ một bản corpus cũ/khác)

    Trả về: dict chunk_id -> bản ghi chunk (để lấy payload và text khi so khớp)
    """
    recs = {}
    for rec in iter_chunks():
        check_ids(rec)
        recs[rec["chunk_id"]] = rec
    kaggle = set(ids)
    missing = set(recs) - kaggle
    extra = kaggle - set(recs)
    if missing or extra:
        raise SystemExit(f"Kaggle lệch corpus: thiếu {len(missing)}, thừa {len(extra)}. "
                         "Chạy lại export_for_kaggle.py rồi encode lại.")
    print(f"Tập chunk_id khớp đúng chunks.jsonl ({len(recs)} chunk) ✅")
    return recs


def verify_on_laptop(vecs, ids, recs, n: int):
    """Kiểm tra 4: encode lại n chunk NGẪU NHIÊN bằng laptop rồi so với vector GPU.

    Vì cả hai vector đều đã chuẩn hóa, cosine chính là tích vô hướng:
        cos = v_laptop · v_kaggle

    Ngưỡng 0.999: GPU và CPU cộng số thực theo thứ tự khác nhau nên lệch nhau rất
    nhỏ (cỡ 1e-6), cosine thực tế thường ≈ 0.99999+. Dưới 0.999 nghĩa là khác
    model, khác revision, hoặc khác văn bản đầu vào: dừng, không nạp.

    Mỗi chunk encode trên laptop mất ~2 giây, nên n = 3 mất khoảng 10 giây (chưa
    tính thời gian nạp model).

    Trả về: model đã nạp (dùng lại cho phần tìm thử), và danh sách cosine.
    """
    model, _, _ = load_encoder()
    picks = random.sample(range(len(ids)), min(n, len(ids)))
    texts = [index_text(recs[ids[i]]) for i in picks]
    local = encode(model, texts)
    cosines = []
    for row, i in enumerate(picks):
        c = float(np.dot(local[row], np.asarray(vecs[i])))
        cosines.append(c)
        print(f"  {ids[i]}  cos(laptop, Kaggle) = {c:.6f}")
    if min(cosines) < 0.999:
        raise SystemExit("Vector Kaggle KHÔNG khớp laptop (cos < 0.999). Kiểm tra revision/phiên bản trên Kaggle.")
    print("Vector GPU và laptop khớp nhau ✅")
    return model, cosines


def upload(qc, name, vecs, ids, recs, step: int) -> None:
    """Ghi toàn bộ vector vào Qdrant theo lô, kèm payload và UUIDv5.

    Vì sao không bỏ qua các điểm đã có (như build_dense_index.py)?
        Ở đây vector đã có sẵn, không tốn công encode. Ghi đè toàn bộ vừa đơn
        giản vừa đảm bảo mọi điểm đều là vector của Kaggle (đồng nhất một nguồn).
        Upsert theo UUID nên ghi đè, không bao giờ nhân đôi.

    step = 256: mỗi lô 256 × 4KB ≈ 1MB, vừa vặn cho một yêu cầu HTTP.
    """
    t0 = time.time()
    for i in range(0, len(ids), step):
        batch_ids = ids[i:i + step]
        block = np.asarray(vecs[i:i + step])
        points = [
            models.PointStruct(
                id=chunk_uuid(cid),
                vector=v.tolist(),
                payload={k: recs[cid][k] for k in PAYLOAD_FIELDS},
            )
            for cid, v in zip(batch_ids, block)
        ]
        upsert_with_retry(qc, name, points)
        done = i + len(batch_ids)
        print(f"  {done}/{len(ids)}  ({done / (time.time() - t0):.0f} điểm/s)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Nạp vector BGE-M3 encode trên Kaggle vào Qdrant")
    ap.add_argument("--dir", default="data/indexes/kaggle_output", help="thư mục chứa 3 file từ Kaggle")
    ap.add_argument("--verify", type=int, default=3, help="số chunk encode lại trên laptop để so khớp")
    ap.add_argument("--step", type=int, default=256, help="số điểm mỗi lần upsert")
    args = ap.parse_args()

    in_dir = ROOT / args.dir
    vecs, ids, kmeta = load_kaggle_output(in_dir)
    recs = match_chunks(ids)
    model, cosines = verify_on_laptop(vecs, ids, recs, args.verify)

    name = env("QDRANT_COLLECTION", "wikipedia_chunks_v1")
    qc = client()
    ensure_collection(qc, name)
    upload(qc, name, vecs, ids, recs, args.step)
    count = qc.count(name, exact=True).count
    print(f"Qdrant hiện có {count} điểm")
    if count != len(ids):
        print("CẢNH BÁO: số điểm khác số chunk; chạy validate_indexes.py để xem chi tiết.")

    # Ghi "giấy khai sinh" của dense index, giống build_dense_index.py,
    # thêm phần ghi rõ vector được encode ở đâu và kết quả so khớp.
    meta = {
        "collection": name, "dim": DENSE_DIM, "distance": "Cosine",
        "model_id": kmeta.get("model_id"), "revision": kmeta.get("revision"),
        "output": "dense_vecs (FlagEmbedding BGEM3FlagModel)",
        "normalize": "L2", "dtype": "float32", "use_fp16": False,
        "max_length": kmeta.get("max_length"),
        "input_text": "title + '\\n' + text",
        "point_id": "uuid5(NAMESPACE_URL, 'okvqa-data-indexing:wikipedia_chunks_v1:<chunk_id>')",
        "points_in_collection": count,
        "encoded_on": {"where": "Kaggle", **{k: kmeta.get(k) for k in ("gpu", "versions", "selftest", "seconds")}},
        "laptop_verify_cosines": cosines,
        "laptop_versions": library_versions(),
        "imported_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    meta_path = ROOT / "data" / "indexes" / f"{name}.meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Ghi cấu hình -> {meta_path}")

    # Tìm thử: câu hỏi encode trên LAPTOP, tài liệu encode trên GPU.
    # Kết quả hợp lý chính là bằng chứng hai bên dùng chung một không gian vector.
    search(qc, name, model, [
        "The okapi is the closest living relative of the giraffe.",
        "African elephants can live up to 70 years in the wild.",
        "Giant pandas feed almost entirely on bamboo.",
    ])