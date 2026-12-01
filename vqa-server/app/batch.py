"""
batch.py — Chạy VLM HÀNG LOẠT trên một bộ câu hỏi, ghi kết quả từng câu, CHẠY TIẾP được.
========================================================================================

Dùng ở notebook Kaggle (buổi 7) và cả trên laptop (vài câu). Tách ra file riêng thay vì
viết thẳng trong notebook vì:
    - Test được trên máy không có GPU, bằng MockVLM (tests/test_batch.py)
    - Notebook chỉ còn vài dòng gọi hàm, khó viết sai
    - Chặng 7 (có context) dùng lại đúng hàm này

Đầu ra: file JSONL, mỗi dòng một câu
    {"question_id": 949225, "prediction": "mouth", "raw_output": "Mouth.", "style": "plan",
     "n_input_tokens": 300, "n_image_tokens": 247, "seconds": 0.62}
Trường question_id + prediction là định dạng mà evaluation/src/evaluate_vqa.py đọc.

CHẠY TIẾP: mỗi câu xong là GHI NGAY một dòng (không đợi xong cả bộ). Phiên Kaggle bị
ngắt thì chạy lại: các question_id đã có trong file được BỎ QUA. Giống cơ chế "đánh
dấu trang" của build_dense_index.py ở chặng 3.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

from .prompts import build_prompt, extract_answer


def read_jsonl(path: str | Path) -> list[dict]:
    """Đọc file JSONL (bỏ dòng trống). File chưa tồn tại thì trả về []."""
    path = Path(path)
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# Các trường độ tự tin mà QwenVLM trả về (chặng 8). MockVLM không có: khi đó không ghi.
CONFIDENCE_FIELDS = ("answer_logprob_mean", "answer_prob_first", "n_answer_tokens")


def run_split(vlm, records: list[dict], image_dir: str | Path, out_path: str | Path,
              style: str = "plan", contexts_by_qid: dict | None = None, log_every: int = 20,
              prompt_kwargs: dict | None = None, anchor_by_qid: dict | None = None) -> list[dict]:
    """Cho VLM trả lời mọi câu trong records, ghi dần vào out_path.

    Tham số:
        vlm             : QwenVLM (thật) hoặc MockVLM (test), có .generate(image, prompt)
        records         : các dòng của bộ đánh giá chuẩn (prepare_eval.py)
        image_dir       : thư mục chứa ảnh; ảnh = image_dir / record["image_file"]
        out_path        : file JSONL kết quả (ghi nối thêm, chạy tiếp được)
        style           : kiểu câu lệnh prompt ("plan" | "qwen")
        contexts_by_qid : question_id -> list đoạn văn (chặng 7). None = Base 1, không context
        log_every       : cứ bao nhiêu câu thì in tiến độ một lần
        prompt_kwargs   : tham số THÊM cho build_prompt (chặng 8), ví dụ
                          {"layout": "context_first", "guard": True, "max_contexts": 3}.
                          None = prompt y hệt chặng 5-7. Được ghi vào mỗi dòng kết quả (trường
                          "prompt_cfg") để sau này nhìn file là biết chạy bằng cấu hình nào.

        anchor_by_qid   : question_id -> đáp án Base 1 (chặng 11, layout="anchor"). Mỗi câu được
                          truyền đáp án của CHÍNH nó vào build_prompt(first_answer=...), và được ghi
                          vào dòng kết quả (trường "first_answer") để phân tích model có đổi đáp án không.

    Trả về: TOÀN BỘ kết quả trong file (cả phần đã có từ trước lẫn phần mới chạy).
    """
    prompt_kwargs = dict(prompt_kwargs or {})
    out_path, image_dir = Path(out_path), Path(image_dir)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = {r["question_id"] for r in read_jsonl(out_path)}
    todo = [r for r in records if r["question_id"] not in done]
    print(f"[{out_path.name}] đã có {len(done)} | cần chạy {len(todo)} | style={style}")

    # perf_counter: đồng hồ chuyên đo KHOẢNG thời gian, chính xác trên mọi hệ điều hành.
    # (time.time() trên Windows chỉ nhảy theo bước ~15,6 ms: chạy quá nhanh thì đo ra 0.)
    t0 = time.perf_counter()
    # mode "a" (append): ghi NỐI THÊM vào cuối file, không xóa kết quả cũ
    with out_path.open("a", encoding="utf-8") as f:
        for i, r in enumerate(todo, 1):
            contexts = (contexts_by_qid or {}).get(r["question_id"])
            extra = {}
            if anchor_by_qid is not None:
                extra["first_answer"] = anchor_by_qid.get(r["question_id"])
            prompt = build_prompt(r["question"], contexts, style=style, **prompt_kwargs, **extra)
            out = vlm.generate(image_dir / r["image_file"], prompt)
            # Số đoạn THỰC SỰ đưa vào prompt (sau khi cắt còn max_contexts đoạn)
            k = prompt_kwargs.get("max_contexts")
            n_used = len(contexts or []) if k is None else min(k, len(contexts or []))
            row = {"question_id": r["question_id"], "prediction": extract_answer(out["raw_output"]),
                   "raw_output": out["raw_output"], "style": style,
                   "n_contexts": n_used, "n_input_tokens": out["n_input_tokens"],
                   "n_image_tokens": out["n_image_tokens"], "seconds": out["seconds"]}
            if prompt_kwargs:
                row["prompt_cfg"] = prompt_kwargs
            if extra:
                row["first_answer"] = extra["first_answer"]
            row.update({key: out[key] for key in CONFIDENCE_FIELDS if key in out})
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()   # đẩy ngay xuống đĩa: phiên bị ngắt cũng không mất câu vừa xong
            if i % log_every == 0 or i == len(todo):
                rate = i / max(time.perf_counter() - t0, 1e-9)   # max(...): không bao giờ chia cho 0
                print(f"  {i}/{len(todo)}  {rate:.2f} câu/s  còn ~{(len(todo) - i) / rate / 60:.1f} phút", flush=True)
    return read_jsonl(out_path)


_HAS_WORD = re.compile(r"[A-Za-z0-9]")


def garbage_rate(rows: list[dict]) -> float:
    """Tỉ lệ câu trả lời "rác": rỗng, hoặc không có chữ cái/chữ số nào (ví dụ "!!!!!!").

    Vì sao cần? Chạy fp16 trên GPU T4, một số model bị TRÀN SỐ (số vượt giới hạn của fp16),
    và khi đó thường sinh ra chuỗi vô nghĩa như "!!!!!!". Đo tỉ lệ này ngay sau vài câu đầu
    để phát hiện sớm, không phí công chạy cả trăm câu ra toàn rác.
    """
    if not rows:
        return 0.0
    bad = sum(1 for r in rows if not _HAS_WORD.search(r.get("raw_output") or ""))
    return bad / len(rows)