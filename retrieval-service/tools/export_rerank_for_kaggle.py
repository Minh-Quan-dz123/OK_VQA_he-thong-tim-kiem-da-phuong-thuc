"""
export_rerank_for_kaggle.py — Đóng gói đầu vào để RERANK trên GPU Kaggle (chặng 7).
=================================================================================

Nội dung gói (data/kaggle/rerank_input/ rồi nén thành okvqa_rerank_input.zip):

| File trong gói                                  | Lấy từ                                        |
|-------------------------------------------------|-----------------------------------------------|
| rerank_config.json                              | retrieval-service/.env (model, revision,      |
|                                                 | max_length, batch_size) + phiên bản thư viện  |
| code/reranker.py                                | BẢN SAO NGUYÊN VẸN của app/reranker.py        |
| code/rerank_offline.py                          | tools/rerank_offline.py                       |
| data/hyde_hybrid_dev100.jsonl                   | top 20 Hybrid của HyDE (do service tạo)       |
| data/hyde_hybrid_val.jsonl                      | như trên, cho val                             |
| data/hyde_hybrid_rerank_dev100.reference.jsonl  | kết quả rerank của SERVICE THẬT ở chặng 6,    |
|                                                 | dùng để đối chiếu                             |

Trên Kaggle dùng LẠI CHÍNH class Reranker của service (chứ không viết lại), nên mọi
chi tiết chấm điểm (normalize=True, max_length, batch_size) tự động giống laptop.

Trước khi đóng gói, script KIỂM TRA (sai một điều là dừng, không tạo gói):
    1. Số dòng mỗi file hybrid = số câu của split (dev100: 100, val: 787), không trùng id
    2. Mỗi dòng có 20 đoạn, đoạn nào cũng có title/text/rrf_score
    3. Trường `query` của file hybrid TRÙNG hypothetical_document trong file HyDE
       (đảm bảo reranker nhận đúng P_hypo, không phải câu hỏi gốc)
    4. File tham chiếu dev100 có đủ 100 câu và có rerank_score

Cách chạy (ở thư mục gốc repo, venv retrieval-service):
    python retrieval-service/tools/export_rerank_for_kaggle.py
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

SERVICE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SERVICE_DIR))

from app.config import ROOT, load_settings  # noqa: E402
from tools.rerank_offline import read_jsonl  # noqa: E402

RETRIEVAL_DIR = ROOT / "data" / "processed" / "retrieval"
EVAL_DIR = ROOT / "data" / "processed" / "eval"
HYDE_DIR = ROOT / "data" / "kaggle" / "hyde_output"
OUT = ROOT / "data" / "kaggle" / "rerank_input"
SPLITS = ("dev100", "val")
N_CANDIDATES = 20   # top_k_fusion của service: số ứng viên sau RRF đưa vào reranker


def safe_version(pkg: str) -> str:
    """Phiên bản thư viện đang cài trong venv; không có thì ghi 'unknown'."""
    try:
        return version(pkg)
    except PackageNotFoundError:
        return "unknown"


def sha256(path: Path) -> str:
    """Dấu vân tay của file, ghi vào cấu hình để biết Kaggle chạy đúng bản code nào."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_hybrid(split: str) -> list[dict]:
    """Kiểm tra 1-3 cho file hybrid của một split. Trả về các dòng nếu ĐẠT, dừng nếu LỖI."""
    path = RETRIEVAL_DIR / f"hyde_hybrid_{split}.jsonl"
    if not path.exists():
        raise SystemExit(f"LỖI: thiếu {path}. Chạy run_retrieval.py --tag hyde --configs hybrid trước")
    rows = read_jsonl(path)
    eval_ids = {r["question_id"] for r in read_jsonl(EVAL_DIR / f"okvqa_animals_{split}.jsonl")}
    ids = [r["question_id"] for r in rows]

    # Kiểm tra 1: đủ câu, không thừa, không trùng
    if len(ids) != len(set(ids)):
        raise SystemExit(f"LỖI: {path.name} có question_id bị trùng")
    if set(ids) != eval_ids:
        raise SystemExit(f"LỖI: {path.name} có {len(set(ids))} câu, split {split} có {len(eval_ids)} câu "
                         f"(thiếu {len(eval_ids - set(ids))}, thừa {len(set(ids) - eval_ids)})")

    # Kiểm tra 2: đủ 20 đoạn, đủ trường
    for r in rows:
        if len(r["passages"]) != N_CANDIDATES:
            raise SystemExit(f"LỖI: câu {r['question_id']} có {len(r['passages'])} đoạn, cần {N_CANDIDATES}")
        for p in r["passages"]:
            if not p.get("text") or "rrf_score" not in p or "chunk_id" not in p:
                raise SystemExit(f"LỖI: câu {r['question_id']} có đoạn thiếu text/rrf_score/chunk_id")

    # Kiểm tra 3: query chính là P_hypo
    hyde = {h["question_id"]: h["hypothetical_document"]
            for h in read_jsonl(HYDE_DIR / f"hyde_{split}.jsonl")}
    wrong = [r["question_id"] for r in rows if r["query"] != hyde.get(r["question_id"])]
    if wrong:
        raise SystemExit(f"LỖI: {len(wrong)} câu có query KHÁC P_hypo trong hyde_{split}.jsonl, "
                         f"ví dụ {wrong[:3]}")
    print(f"ĐẠT  {path.name}: {len(rows)} câu x {N_CANDIDATES} đoạn, query = P_hypo")
    return rows


def check_reference() -> Path:
    """Kiểm tra 4: file rerank của service trên dev100."""
    path = RETRIEVAL_DIR / "hyde_hybrid_rerank_dev100.jsonl"
    if not path.exists():
        raise SystemExit(f"LỖI: thiếu {path} (tạo ở chặng 6 bằng run_retrieval.py --configs hybrid_rerank)")
    rows = read_jsonl(path)
    if len(rows) != 100 or any(p.get("rerank_score") is None for r in rows for p in r["passages"][:5]):
        raise SystemExit(f"LỖI: {path.name} phải có 100 câu, top 5 phải có rerank_score")
    print(f"ĐẠT  {path.name}: 100 câu, có rerank_score (dùng làm tham chiếu)")
    return path


def main() -> None:
    """Kiểm tra, rồi chép code + dữ liệu + cấu hình vào data/kaggle/rerank_input/ và nén lại."""
    s = load_settings()
    if not s.reranker_revision or s.reranker_revision == "CHANGE_ME":
        raise SystemExit("LỖI: chưa pin RERANKER_MODEL_REVISION trong retrieval-service/.env")

    for split in SPLITS:
        check_hybrid(split)
    ref = check_reference()

    if OUT.exists():
        shutil.rmtree(OUT)   # làm sạch gói cũ để không lẫn file của lần trước
    (OUT / "code").mkdir(parents=True)
    (OUT / "data").mkdir()

    reranker_src = SERVICE_DIR / "app" / "reranker.py"
    shutil.copy2(reranker_src, OUT / "code" / "reranker.py")
    shutil.copy2(SERVICE_DIR / "tools" / "rerank_offline.py", OUT / "code" / "rerank_offline.py")
    for split in SPLITS:
        shutil.copy2(RETRIEVAL_DIR / f"hyde_hybrid_{split}.jsonl", OUT / "data" / f"hyde_hybrid_{split}.jsonl")
    shutil.copy2(ref, OUT / "data" / "hyde_hybrid_rerank_dev100.reference.jsonl")

    cfg = {
        "reranker": {"model_id": s.reranker_model_id, "revision": s.reranker_revision,
                     "max_length": s.rerank_max_length, "batch_size": s.rerank_batch_size,
                     "use_fp16": False},
        "n_candidates": N_CANDIDATES,
        "sort_rule": "rerank_score giảm dần, bằng điểm thì rrf_score giảm dần (service.py)",
        "laptop_versions": {pkg: safe_version(pkg) for pkg in ("torch", "transformers", "FlagEmbedding")},
        "reranker_py_sha256": sha256(reranker_src),
        "compare": {"k": 5, "tol": 1e-3},
    }
    (OUT / "rerank_config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")

    zip_path = shutil.make_archive(str(OUT.parent / "okvqa_rerank_input"), "zip", OUT)
    size = Path(zip_path).stat().st_size / 1e6
    print(json.dumps(cfg, indent=2, ensure_ascii=False))
    print(f"Đã tạo {zip_path} ({size:.1f} MB)")
    print("Tải file zip này lên Kaggle thành Dataset mới tên okvqa-rerank-input")


if __name__ == "__main__":
    main()
