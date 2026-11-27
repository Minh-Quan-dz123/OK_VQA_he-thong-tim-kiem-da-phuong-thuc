"""
hyde_batch.py — Chạy Multimodal HyDE HÀNG LOẠT: ảnh + câu hỏi -> P_hypo -> V_query, chạy tiếp được.
==================================================================================================

Với MỖI câu hỏi:
    1. build_hyde_prompt(câu hỏi)                       (hyde_prompt.py, kiểu B)
    2. VLM nhìn ảnh, viết đoạn văn                      (vlm.py, max_new_tokens = 160)
    3. clean_hypothetical(đoạn văn) -> P_hypo           (bỏ câu dạo đầu, markdown, "in the image")
    4. BGE-M3 encode P_hypo -> V_query (1024 số)        (embedding.py, giống hệt chặng 3)
    5. Ghi NGAY một dòng vào file kết quả

Đầu ra: file JSONL, mỗi dòng
    {"question_id": ..., "question": "...", "raw_output": "nguyên văn VLM",
     "hypothetical_document": "P_hypo đã làm sạch", "query_vector": [1024 số],
     "used_fallback": false, "n_words": 72, "gen_seconds": 4.1}
Hai trường hypothetical_document + query_vector đúng tên trong request của Retrieval
Service, và đúng định dạng mà run_retrieval.py --queries (chặng 6, buổi 3) đọc.

used_fallback = true: VLM không viết được gì dùng được, nên P_hypo = câu hỏi gốc
(xem clean_hypothetical, bước 6). Đếm trường này để biết "phao cứu sinh" phải dùng bao nhiêu lần.

CHẠY TIẾP: giống batch.py của VQA Server, câu đã có trong file thì bỏ qua.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

from .hyde_prompt import build_hyde_prompt, clean_hypothetical


def read_jsonl(path: str | Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def run_hyde(vlm, encoder, records: list[dict], image_dir: str | Path, out_path: str | Path,
             log_every: int = 10) -> list[dict]:
    """Sinh P_hypo + V_query cho mọi câu trong records, ghi dần vào out_path.

    Tham số:
        vlm       : QwenVLM (thật) hoặc bản giả khi test; có .generate(image, prompt)
        encoder   : HydeEncoder (thật) hoặc bản giả; có .encode_one(text) -> list 1024 số
        records   : các dòng của bộ đánh giá chuẩn (có question_id, question, image_file)
        image_dir : thư mục ảnh; ảnh = image_dir / record["image_file"]
        out_path  : file JSONL kết quả

    Trả về: TOÀN BỘ kết quả trong file (cả phần có từ trước).
    """
    out_path, image_dir = Path(out_path), Path(image_dir)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = {r["question_id"] for r in read_jsonl(out_path)}
    todo = [r for r in records if r["question_id"] not in done]
    print(f"[{out_path.name}] đã có {len(done)} | cần chạy {len(todo)}", flush=True)

    t0 = time.perf_counter()
    with out_path.open("a", encoding="utf-8") as f:
        for i, r in enumerate(todo, 1):
            out = vlm.generate(image_dir / r["image_file"], build_hyde_prompt(r["question"]))
            p_hypo = clean_hypothetical(out["raw_output"], question=r["question"])
            row = {
                "question_id": r["question_id"], "question": r["question"],
                "raw_output": out["raw_output"], "hypothetical_document": p_hypo,
                "query_vector": encoder.encode_one(p_hypo),
                "used_fallback": p_hypo == r["question"].strip(),
                "n_words": len(p_hypo.split()), "gen_seconds": out["seconds"],
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            if i % log_every == 0 or i == len(todo):
                rate = i / max(time.perf_counter() - t0, 1e-9)
                print(f"  {i}/{len(todo)}  {rate:.2f} câu/s  còn ~{(len(todo) - i) / rate / 60:.1f} phút", flush=True)
    return read_jsonl(out_path)


_IMAGE_WORDS = re.compile(r"\b(image|photo|picture)\b", re.IGNORECASE)


def hyde_stats(rows: list[dict]) -> dict:
    """Thống kê nhanh chất lượng P_hypo, để phát hiện vấn đề TRƯỚC khi đem đi tìm kiếm.

    | Chỉ số                 | Kỳ vọng      | Nếu lệch                                    |
    |------------------------|--------------|---------------------------------------------|
    | avg_words              | ~60–100      | quá ngắn: thiếu chữ cho BM25; quá dài: loãng ý |
    | fallback_rate          | ~0%          | cao: VLM không làm theo yêu cầu, xem raw_output |
    | mentions_image_rate    | thấp         | cao: VLM bỏ qua câu "Do not refer to the image" |
    """
    if not rows:
        return {"n": 0}
    n = len(rows)
    return {
        "n": n,
        "avg_words": round(sum(r["n_words"] for r in rows) / n, 1),
        "min_words": min(r["n_words"] for r in rows),
        "max_words": max(r["n_words"] for r in rows),
        "fallback_rate": round(100 * sum(r["used_fallback"] for r in rows) / n, 1),
        "mentions_image_rate": round(100 * sum(bool(_IMAGE_WORDS.search(r["hypothetical_document"]))
                                               for r in rows) / n, 1),
        "avg_gen_seconds": round(sum(r["gen_seconds"] for r in rows) / n, 2),
    }
