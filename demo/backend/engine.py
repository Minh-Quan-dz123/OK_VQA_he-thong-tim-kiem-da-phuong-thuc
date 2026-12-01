"""
engine.py — Bộ máy chạy thật của hệ thống cuối cho MỘT câu hỏi (chạy trên GPU Kaggle).
=====================================================================================

Hai bước, tách ra vì ở giữa phải gọi Retrieval Service trên laptop:

    hyde(ảnh, câu hỏi)                    -> P_hypo + V_query        (Qwen 3B viết, BGE-M3 encode)
          ... laptop gọi Retrieval Service: adv1 (Hybrid) + adv2 (Hybrid + Rerank) ...
    answer(ảnh, câu hỏi, đoạn văn)        -> ứng viên + điểm + đáp án cuối (Qwen 7B)

Bước answer() làm ĐÚNG như chặng 11 + 12 + 12b gộp lại, cho một câu:

    1. Base 1      : prompt không đoạn văn, sinh đáp án greedy           (như chặng 9)
    2. Beam search : 5 đáp án khác nhau, cùng prompt không đoạn văn       (chặng 12)
    3. Prompt neo  : đưa Base 1 + đoạn văn top-1 vào prompt, cho model sửa (chặng 11), mỗi nguồn
    4. Gộp ứng viên: verify_select.build_candidates (bỏ trùng, loại câu văn / câu từ chối)
    5. Chấm        : log-xác-suất mỗi ứng viên KHÔNG và CÓ đoạn văn, không phân biệt hoa thường (12b)
    6. Chọn        : verify_select.select với cấu hình cuối (adv2, tổng, λ = 0.1)

Dùng lại nguyên các hàm đã chạy thí nghiệm (build_prompt, extract_answer, generate_candidates,
score_candidates, build_candidates, select): kết quả chạy thật trùng với kết quả đã báo cáo
nếu cùng ảnh, cùng câu hỏi, cùng đoạn văn.

Import `app.*`, `hyde_app.*`, `verify_select` đặt trong hàm: phải gọi loader.setup() trước.
"""
from __future__ import annotations

import time

DEFAULT_CONFIG = {
    "style": "qwen",                                      # prompt Base 1 (chặng 9)
    "n_beams": 5,
    "anchor_sources": ["adv1", "adv2"],                   # nguồn có đáp án neo (chặng 12 dùng cả 2)
    "anchor_prompt": {"layout": "anchor", "max_contexts": 1},
    "ctx_prompt": {"layout": "context_first", "guard": False, "max_contexts": 1},
    "score_sources": ["adv2"],                            # chỉ cần chấm nguồn của cấu hình cuối
    "batch_size": 8,
    "final": {"source": "adv2", "lam": 0.1, "agg": "sum"},
}


class DemoEngine:
    """Giữ các model đã nạp, xử lý từng câu hỏi."""

    def __init__(self, vlm, hyde_vlm, encoder, config: dict | None = None):
        """Tham số:
            vlm      : QwenVLM 7B (trả lời + chấm ứng viên)
            hyde_vlm : QwenVLM 3B viết P_hypo (có thể là chính vlm nếu muốn tiết kiệm bộ nhớ)
            encoder  : HydeEncoder BGE-M3 (P_hypo -> vector 1024 chiều)
            config   : cấu hình (thiếu khóa nào thì lấy DEFAULT_CONFIG)
        """
        self.vlm, self.hyde_vlm, self.encoder = vlm, hyde_vlm, encoder
        self.cfg = {**DEFAULT_CONFIG, **(config or {})}

    # ------------------------------------------------------------------ bước 1: HyDE
    def hyde(self, image, question: str) -> dict:
        """Ảnh + câu hỏi -> đoạn văn giả định P_hypo và vector V_query (giống POST /api/v1/hyde).

        Trả về: {"hypothetical_document", "query_vector", "raw_output", "used_fallback",
                 "gen_seconds", "embed_seconds"}
        """
        from hyde_app.hyde_prompt import build_hyde_prompt, clean_hypothetical

        out = self.hyde_vlm.generate(image, build_hyde_prompt(question))
        p_hypo = clean_hypothetical(out["raw_output"], question=question)
        t0 = time.perf_counter()
        vector = self.encoder.encode_one(p_hypo)
        return {"hypothetical_document": p_hypo, "query_vector": list(map(float, vector)),
                "raw_output": out["raw_output"], "used_fallback": p_hypo == question.strip(),
                "gen_seconds": out.get("seconds"), "embed_seconds": round(time.perf_counter() - t0, 3)}

    # ------------------------------------------------------------------ bước 2: trả lời
    def answer(self, image, question: str, contexts: dict[str, list[dict]] | None = None) -> dict:
        """Ảnh + câu hỏi + đoạn văn của từng nguồn -> ứng viên có điểm + đáp án cuối.

        Tham số:
            contexts : {"adv1": [{"title", "text", ...}, ...], "adv2": [...]}; nguồn thiếu hoặc rỗng
                       thì bỏ đáp án neo của nguồn đó, và điểm "có đoạn văn" = điểm "không đoạn văn"
                       (giống cách xử lý câu không có context ở chặng 12)

        Trả về: {"base1", "base1_raw", "beams", "anchors", "candidates", "chosen", "timings", "config"}
                "candidates" đúng định dạng file candidates_rescored của chặng 12b.
        """
        import verify_select as vs
        from app.prompts import build_prompt, extract_answer

        cfg, contexts = self.cfg, contexts or {}
        timings, t = {}, time.perf_counter()

        def lap(name: str) -> None:
            """Ghi thời gian của bước vừa xong (giây)."""
            nonlocal t
            now = time.perf_counter()
            timings[name] = round(now - t, 3)
            t = now

        if hasattr(image, "convert"):
            image = image.convert("RGB")
        base_prompt = build_prompt(question, None, style=cfg["style"])
        out = self.vlm.generate(image, base_prompt)
        base1 = extract_answer(out["raw_output"])
        lap("base1")

        beams = self.vlm.generate_candidates(image, base_prompt, n=cfg["n_beams"])
        lap("beams")

        anchors = {}
        for src in cfg["anchor_sources"]:
            ctx = contexts.get(src)
            if ctx:
                p = build_prompt(question, ctx, style=cfg["style"], first_answer=(base1 or "").strip() or "none",
                                 **cfg["anchor_prompt"])
                anchors[src] = extract_answer(self.vlm.generate(image, p)["raw_output"])
        lap("anchors")

        cands = vs.build_candidates(base1, beams, anchors)
        answers = [c["answer"] for c in cands]
        noctx = self.vlm.score_candidates(image, base_prompt, answers, case_insensitive=True,
                                          batch_size=cfg["batch_size"])
        for c, s in zip(cands, noctx):
            c["noctx"] = {"logprob_sum": s["logprob_sum"], "logprob_mean": s["logprob_mean"], "variant": s["variant"]}
        for src in cfg["score_sources"]:
            ctx = contexts.get(src)
            if ctx:
                p = build_prompt(question, ctx, style=cfg["style"], **cfg["ctx_prompt"])
                scored = self.vlm.score_candidates(image, p, answers, case_insensitive=True,
                                                   batch_size=cfg["batch_size"])
                for c, s in zip(cands, scored):
                    c[f"ctx_{src}"] = {"logprob_sum": s["logprob_sum"], "logprob_mean": s["logprob_mean"],
                                       "variant": s["variant"]}
            else:
                for c in cands:
                    c[f"ctx_{src}"] = dict(c["noctx"])
        lap("scoring")

        row = {"base1": base1, "beams": beams, "candidates": cands}
        f = cfg["final"]
        chosen = vs.select(row, f["source"], f["lam"], f["agg"])
        return {**row, "base1_raw": out["raw_output"], "anchors": anchors, "chosen": chosen,
                "timings": timings, "config": f}
