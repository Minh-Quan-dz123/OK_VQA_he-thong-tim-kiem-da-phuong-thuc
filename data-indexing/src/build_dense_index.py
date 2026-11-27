"""
build_dense_index.py — BƯỚC 08: Encode chunks bằng BGE-M3 rồi lưu vào Qdrant.
=============================================================================

Dense index giống một THỦ THƯ HIỂU Ý: đọc từng trang và ghi "ý chính" thành
một tọa độ trong không gian 1024 chiều. Các trang có ý gần nhau thì tọa độ gần nhau:

    "Okapi is related to giraffe"     ●──● gần nhau (cosine ≈ 0.8)
    "Giraffes have long necks"        ●
                                                  ● xa (cosine ≈ 0.2)
                                    "Penguins live in Antarctica"

Khi có câu hỏi, encode câu hỏi thành tọa độ rồi tìm các trang ở GẦN nhất.

    cos(q, d) = (q · d) / (‖q‖ · ‖d‖)  = q · d   (vì đã chuẩn hóa, ‖q‖ = ‖d‖ = 1)

Qdrant là cơ sở dữ liệu chuyên lưu vector và tìm "hàng xóm gần nhất" nhanh
(dùng đồ thị HNSW, không phải so với từng vector một).

Mỗi "point" trong Qdrant gồm 3 phần:
    id      : UUIDv5 sinh từ chunk_id (common.chunk_uuid)
    vector  : 1024 số float32
    payload : thông tin kèm theo (chunk_id, document_id, title, domain, source)

Đặc điểm quan trọng: CÓ THỂ DỪNG VÀ CHẠY TIẾP.
    Encode bằng CPU mất hàng giờ. Bạn có thể Ctrl+C rồi chạy lại: script hỏi
    Qdrant những điểm đã có, chỉ encode phần còn thiếu. Giống đánh dấu trang khi đọc sách.

Cách chạy (ở thư mục gốc repo):
    python data-indexing/src/build_dense_index.py --limit 200    # chạy thử, xem tốc độ
    python data-indexing/src/build_dense_index.py                # chạy hết
    python data-indexing/src/build_dense_index.py --search-only --query "what do pandas eat"
"""
from __future__ import annotations

import argparse
import json
import os
import time

from qdrant_client import QdrantClient, models   # models: các lớp cấu hình (VectorParams, PointStruct...)

from common import DENSE_DIM, ROOT, check_ids, chunk_uuid, env, index_text, iter_chunks
# Dùng CHUNG encoder với pin_model.py, để chắc chắn encode giống hệt nhau
from pin_model import encode, library_versions, load_encoder

DEFAULT_QUERIES = ["The okapi is the closest living relative of the giraffe."]


def client() -> QdrantClient:
    """Tạo kết nối tới Qdrant (mặc định http://localhost:6333, chính là hộp Docker).

    api_key : chỉ cần khi dùng Qdrant Cloud; chạy local thì để trống (None)
    timeout : chờ tối đa 60 giây mỗi yêu cầu (upsert lô lớn có thể hơi lâu)
    """
    return QdrantClient(url=env("QDRANT_URL", "http://localhost:6333"),
                        api_key=os.getenv("QDRANT_API_KEY") or None, timeout=60)


def ensure_collection(qc: QdrantClient, name: str) -> None:
    """Đảm bảo collection tồn tại với ĐÚNG cấu hình hợp đồng 00.4 (1024 chiều, Cosine).

    Collection trong Qdrant giống một BẢNG trong SQL.

    - Chưa có: tạo mới, kèm "payload index" cho chunk_id và document_id.
      Payload index giống INDEX trong SQL: giúp lọc nhanh theo trường đó.
      KEYWORD = so khớp chính xác cả chuỗi.
    - Đã có nhưng sai cấu hình (ví dụ 768 chiều do lỡ dùng model khác): DỪNG,
      không ghi đè, để bạn tự kiểm tra lại.
    - Đã có và đúng: không làm gì.
    """
    if qc.collection_exists(name):
        vp = qc.get_collection(name).config.params.vectors
        if vp.size != DENSE_DIM or vp.distance != models.Distance.COSINE:
            raise SystemExit(f"Collection {name} đã tồn tại nhưng sai cấu hình: {vp}")
        return
    qc.create_collection(name, vectors_config=models.VectorParams(size=DENSE_DIM, distance=models.Distance.COSINE))
    for field in ("chunk_id", "document_id"):
        qc.create_payload_index(name, field_name=field, field_schema=models.PayloadSchemaType.KEYWORD)
    print(f"Đã tạo collection {name} (1024, Cosine)")


def existing_ids(qc: QdrantClient, name: str) -> set[str]:
    """Lấy tập tất cả point ID đang có trong collection. Đây là "đánh dấu trang" để chạy tiếp.

    scroll() giống lật từng trang danh bạ: mỗi lần lấy 2000 điểm, kèm "offset"
    là vị trí trang kế tiếp. offset = None nghĩa là đã lật hết.

    with_payload=False, with_vectors=False: chỉ lấy ID, không kéo 4KB vector
    về mỗi điểm, nên rất nhanh (50.000 ID chỉ mất vài giây).
    """
    ids, offset = set(), None
    while True:
        pts, offset = qc.scroll(name, limit=2000, offset=offset, with_payload=False, with_vectors=False)
        ids.update(str(p.id) for p in pts)
        if offset is None:
            return ids


def upsert_with_retry(qc, name, points, tries=3):
    """Ghi một lô điểm vào Qdrant; lỗi thì thử lại tối đa `tries` lần.

    upsert = có rồi thì ghi đè, chưa có thì thêm (giống UPSERT trong database.py).
    wait=True: chờ Qdrant xác nhận đã ghi xong rồi mới chạy tiếp. Nhờ vậy, nếu
    Ctrl+C ngay sau đó, lô vừa ghi chắc chắn đã được lưu.

    Vì sao thử lại? Docker trên Windows đôi khi chập chờn một nhịp (máy ngủ,
    mạng ảo khởi động lại). Một lỗi thoáng qua không nên làm hỏng cả buổi encode.
    Chờ 3 giây giữa các lần thử.
    """
    for i in range(tries):
        try:
            qc.upsert(name, points=points, wait=True)
            return
        except Exception as e:
            if i == tries - 1:     # lần cuối vẫn lỗi thì báo lỗi thật
                raise
            print(f"  upsert lỗi ({e}); thử lại...")
            time.sleep(3)


def build(qc, name, model, limit: int | None, step: int) -> int:
    """Vòng lặp chính: encode các chunk CHƯA có trong Qdrant rồi ghi vào.

    Các bước:
        1. Lấy tập ID đã có (existing_ids)
        2. Duyệt chunks.jsonl, giữ lại chunk có UUID CHƯA nằm trong tập đó
        3. Cắt theo --limit nếu đang chạy thử
        4. Mỗi lần lấy `step` chunk:
             encode -> đóng gói PointStruct -> upsert -> in tiến độ

    Tham số:
        limit : chỉ xử lý N chunk (None = tất cả)
        step  : số chunk mỗi lần upsert (mặc định 64). Lô nhỏ thì Ctrl+C mất ít
                công hơn; lô quá nhỏ thì tốn thời gian gọi qua lại với Qdrant.

    Tiến độ in ra:
        rate = số chunk đã xong / số giây đã chạy             (chunk/s)
        eta  = (số chunk còn lại / rate) / 60                  (phút)

    Trả về: số chunk đã encode trong lần chạy này.
    """
    done = existing_ids(qc, name)
    pending = []
    for rec in iter_chunks():
        check_ids(rec)
        if chunk_uuid(rec["chunk_id"]) not in done:
            pending.append(rec)
    if limit:
        pending = pending[:limit]
    print(f"Đã có trong Qdrant: {len(done)} | cần encode: {len(pending)}")

    t0, n = time.time(), 0
    # range(0, len, step): 0, 64, 128, ... là chỉ số bắt đầu của từng lô
    for i in range(0, len(pending), step):
        batch = pending[i:i + step]
        # Phần tốn thời gian nhất: model chạy trên CPU
        vecs = encode(model, [index_text(r) for r in batch])
        points = [
            models.PointStruct(
                id=chunk_uuid(r["chunk_id"]),
                vector=v.tolist(),          # numpy array -> list số Python để gửi qua HTTP
                # payload chỉ chứa các trường hợp đồng yêu cầu; text gốc lấy từ PostgreSQL
                payload={k: r[k] for k in ("chunk_id", "document_id", "title", "domain", "source")},
            )
            for r, v in zip(batch, vecs)    # zip ghép từng chunk với vector tương ứng
        ]
        upsert_with_retry(qc, name, points)
        n += len(batch)
        rate = n / (time.time() - t0)
        eta = (len(pending) - n) / rate / 60 if rate else 0
        # flush=True: in ra màn hình ngay, không đợi bộ đệm đầy
        print(f"  {n}/{len(pending)}  {rate:.2f} chunk/s  còn ~{eta:.0f} phút", flush=True)
    return n


def search(qc, name, model, queries, k=5) -> None:
    """Chạy thử Dense Search: encode câu truy vấn rồi tìm k điểm gần nhất.

    Đây là bản thu nhỏ của "Dense Retrieval" ở chặng 4. Khác biệt duy nhất:
    ở chặng 4, câu truy vấn là P_hypo do HyDE sinh ra.

    query_points trả về danh sách điểm, mỗi điểm có:
        p.score   : cosine, nằm trong [-1, 1], càng gần 1 càng giống
        p.payload : chunk_id, title...
    """
    for q in queries:
        v = encode(model, [q])[0]      # [0]: lấy vector đầu tiên (chỉ có 1 câu)
        res = qc.query_points(name, query=v.tolist(), limit=k, with_payload=True).points
        print(f"\nQ: {q}")
        for rank, p in enumerate(res, 1):
            print(f"  {rank}. {p.payload['chunk_id']}  cos={p.score:.3f}  | {p.payload['title']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Encode chunks bằng BGE-M3 và lưu vào Qdrant")
    ap.add_argument("--limit", type=int, help="chỉ encode N chunk chưa có (để chạy thử)")
    ap.add_argument("--step", type=int, default=64, help="số chunk mỗi lần upsert")
    ap.add_argument("--search-only", action="store_true", help="bỏ qua encode, chỉ tìm thử")
    ap.add_argument("--query", action="append", help="câu tìm thử; có thể ghi nhiều lần")
    args = ap.parse_args()

    name = env("QDRANT_COLLECTION", "wikipedia_chunks_v1")
    qc = client()
    ensure_collection(qc, name)
    model, model_id, rev = load_encoder()   # mất ~30 giây – 1 phút để nạp model vào RAM

    if not args.search_only:
        build(qc, name, model, args.limit, args.step)

        # File meta = "giấy khai sinh" của dense index. HyDE server (chặng 6) PHẢI
        # đọc file này và dùng y hệt model_id, revision, max_length, normalize.
        meta = {
            "collection": name, "dim": DENSE_DIM, "distance": "Cosine",
            "model_id": model_id, "revision": rev, "output": "dense_vecs (FlagEmbedding BGEM3FlagModel)",
            "normalize": "L2", "dtype": "float32", "use_fp16": False,
            "max_length": int(env("EMBEDDING_MAX_LENGTH", "512")),
            "input_text": "title + '\\n' + text",
            "point_id": "uuid5(NAMESPACE_URL, 'okvqa-data-indexing:wikipedia_chunks_v1:<chunk_id>')",
            "points_in_collection": qc.count(name, exact=True).count,
            **library_versions(), "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        meta_path = ROOT / "data" / "indexes" / f"{name}.meta.json"
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"Ghi cấu hình -> {meta_path}")

    search(qc, name, model, args.query or DEFAULT_QUERIES)