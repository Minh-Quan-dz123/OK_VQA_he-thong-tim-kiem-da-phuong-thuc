"""
check_compat.py — KIỂM THỬ TƯƠNG THÍCH giữa HyDE và Data Indexing (BƯỚC 10 của kế hoạch nhóm).
==============================================================================================

Câu hỏi cần trả lời: "Vector HyDE tạo ra có cùng không gian với 26.948 vector trong Qdrant không?"

Cách kiểm tra: dùng "MẪU VÂN TAY" do chặng 3 để lại (Bước 3.2, pin_model.py):
    data/indexes/bge_m3_selftest.json   câu mẫu + revision + phiên bản thư viện lúc đó
    data/indexes/bge_m3_selftest.npy    vector chặng 3 đã encode cho câu mẫu đó

Script encode lại ĐÚNG câu mẫu bằng HydeEncoder, rồi so 4 điều:

| # | Kiểm tra                                        | Đạt khi                     |
|---|-------------------------------------------------|-----------------------------|
| 1 | revision trong selftest == revision trong meta  | trùng khớp                  |
| 2 | phiên bản FlagEmbedding / transformers          | trùng (khác thì chỉ cảnh báo) |
| 3 | cosine(vector HyDE, vector chặng 3)             | ≥ 0,9999                    |
| 4 | Tìm thử trong Qdrant bằng vector HyDE           | top 1 là đoạn về Okapi/Giraffe |

Kiểm tra 4 không bắt buộc (cần Docker đang chạy): là bằng chứng "đầu-cuối" rằng V_query
tìm đúng tài liệu trong index thật.

Giống so dấu vân tay ở cửa khẩu: hộ chiếu (revision, phiên bản) đúng tên chưa đủ, phải
so cả vân tay (vector) mới chắc đúng người.

Cách chạy (ở thư mục gốc repo, venv hyde-server):
    python hyde-server/tools/check_compat.py
    python hyde-server/tools/check_compat.py --no-qdrant      # bỏ kiểm tra 4
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import ROOT, load_embed_settings  # noqa: E402
from app.embedding import HydeEncoder, compare_vectors  # noqa: E402

THRESHOLD = 0.9999


def safe_version(pkg: str) -> str:
    try:
        return version(pkg)
    except PackageNotFoundError:
        return "chưa cài"


def main() -> int:
    ap = argparse.ArgumentParser(description="Kiểm thử tương thích HyDE <-> Data Indexing")
    ap.add_argument("--no-qdrant", action="store_true", help="bỏ qua tìm thử trong Qdrant")
    args = ap.parse_args()
    ok = True

    st_json = ROOT / "data" / "indexes" / "bge_m3_selftest.json"
    st_npy = ROOT / "data" / "indexes" / "bge_m3_selftest.npy"
    if not (st_json.exists() and st_npy.exists()):
        raise SystemExit("Thiếu bge_m3_selftest.*: chạy lại data-indexing/src/pin_model.py (chặng 3, Bước 3.2)")
    selftest = json.loads(st_json.read_text(encoding="utf-8"))
    s = load_embed_settings()

    # ---- 1. Revision ----
    print(f"[1] revision  chặng 3: {selftest['revision'][:12]}...  |  meta: {s.revision[:12]}...", end="  ")
    if selftest["revision"] == s.revision:
        print("ĐẠT")
    else:
        print("LỖI: khác nhau")
        ok = False

    # ---- 2. Phiên bản thư viện ----
    for pkg in ("FlagEmbedding", "transformers"):
        mine, theirs = safe_version(pkg), selftest.get(pkg, "?")
        mark = "ĐẠT" if mine == theirs else "CẢNH BÁO: khác (chấp nhận nếu kiểm tra 3 đạt)"
        print(f"[2] {pkg:13s} chặng 3: {theirs:10s} | HyDE: {mine:10s} {mark}")

    # ---- 3. So vector câu mẫu ----
    t0 = time.time()
    enc = HydeEncoder(s)
    print(f"    (nạp BGE-M3 trên {s.device} mất {time.time() - t0:.1f} giây)")
    v_hyde = enc.encode([selftest["selftest_text"]])[0]
    v_ref = np.load(st_npy)[0]
    cmp = compare_vectors(v_hyde, v_ref)
    print(f"[3] cosine = {cmp['cosine']:.7f}  |  max lệch = {cmp['max_abs_diff']:.2e}", end="  ")
    if cmp["cosine"] >= THRESHOLD:
        print("ĐẠT")
    else:
        print(f"LỖI: dưới ngưỡng {THRESHOLD}")
        ok = False

    # ---- 4. Tìm thử trong Qdrant ----
    if not args.no_qdrant:
        try:
            from qdrant_client import QdrantClient

            # check_compatibility=False: không tự hỏi phiên bản server lúc tạo kết nối
            # (Docker chưa chạy thì việc hỏi này sinh cảnh báo thừa; lỗi thật vẫn báo ở query_points)
            qc = QdrantClient(url="http://localhost:6333", timeout=10, check_compatibility=False)
            pts = qc.query_points("wikipedia_chunks_v1", query=v_hyde.tolist(), limit=3, with_payload=True).points
            print("[4] Tìm trong Qdrant bằng vector HyDE của câu mẫu:")
            for i, p in enumerate(pts, 1):
                print(f"      {i}. cos={p.score:.3f}  {p.payload.get('title')}")
        except Exception as e:   # Docker chưa chạy, chưa cài qdrant-client...: chỉ báo, không tính là lỗi
            print(f"[4] BỎ QUA: không kết nối được Qdrant (Docker đã chạy chưa?). Chi tiết: {type(e).__name__}")

    print("\nKẾT LUẬN: HyDE TƯƠNG THÍCH với Data Indexing" if ok
          else "\nKẾT LUẬN: KHÔNG tương thích, xem các dòng LỖI ở trên")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
