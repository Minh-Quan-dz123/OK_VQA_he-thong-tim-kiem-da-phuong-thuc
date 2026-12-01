"""
vlm.py — Nạp Qwen2.5-VL và sinh câu trả lời cho (ảnh, prompt).
==============================================================

Quy trình MỘT câu hỏi (khớp sơ đồ 3 bộ phận ở buổi 1):

    ảnh (PIL) ─┐
               ├─► processor ──► input_ids + pixel_values ──► model.generate ──► token mới ──► decode ──► chuỗi
    prompt  ───┘   (1) chèn token ảnh vào chat template          (2) ViT + LLM       (3) bỏ phần prompt

Các bước trong processor:
    1. apply_chat_template: bọc prompt theo định dạng hội thoại Qwen đã học lúc huấn luyện
           <|im_start|>system ... <|im_end|>
           <|im_start|>user <|vision_start|><|image_pad|>...<|vision_end|>Question: ...<|im_end|>
           <|im_start|>assistant            <- model viết tiếp từ đây
       Thiếu định dạng này, model "Instruct" không nhận ra đâu là câu hỏi, đâu là chỗ cần trả lời.
    2. Thu nhỏ/phóng ảnh theo MIN/MAX_PIXELS, cắt thành ô 14×14, tính số token ảnh,
       rồi nhân bản <|image_pad|> đúng bằng số token đó.

Greedy decoding (do_sample=False): mỗi bước chọn token xác suất cao nhất, nên cùng
đầu vào thì LUÔN ra cùng đáp án, đúng yêu cầu tái lập thí nghiệm.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

from PIL import Image

from .config import VLMSettings


def answer_confidence(step_logits, new_tokens, stop_ids: set[int]) -> dict:
    """Đo độ TỰ TIN của model với câu trả lời vừa sinh (chặng 8).

    Ý tưởng: ở mỗi bước sinh, model cho một phân phối xác suất trên toàn bộ từ vựng.
    Greedy chọn token xác suất cao nhất. Nếu token đó có xác suất 0,95 thì model rất chắc;
    nếu chỉ 0,30 (phân vân giữa "collie", "sheepdog", "border") thì model không chắc.

    Dùng để làm gì? Chặng 7 cho thấy context làm hỏng nhiều câu Base 1 vốn đúng. Nếu Base 1
    tự tin cao thì nên GIỮ đáp án Base 1; chỉ khi Base 1 không chắc mới nhờ tới context
    (adaptive retrieval). Ngưỡng tự tin được chọn trên dev100, rồi áp dụng cho val.

    Tham số:
        step_logits : list/tuple các tensor [1, vocab], một tensor cho mỗi token đã sinh
                      (out.logits hoặc out.scores của model.generate)
        new_tokens  : tensor 1 chiều, các token model đã sinh (đã bỏ phần prompt)
        stop_ids    : tập id token kết thúc (<|im_end|>, <|endoftext|>...): dừng đếm tại đây,
                      vì xác suất của token kết thúc không nói gì về NỘI DUNG câu trả lời

    Trả về:
        answer_logprob_mean : trung bình log-xác-suất các token của câu trả lời (≤ 0; càng gần 0 càng chắc)
        answer_prob_first   : xác suất của token ĐẦU TIÊN (thường quyết định đáp án là gì), 0..1
        n_answer_tokens     : số token được tính (không tính token kết thúc)
    Câu trả lời rỗng (model sinh ngay token kết thúc) thì trả về None cho hai chỉ số đầu.
    """
    import torch

    logprobs = []
    for i, tok in enumerate(new_tokens.tolist()):
        if tok in stop_ids or i >= len(step_logits):
            break
        # float(): logits trên GPU là float16; đổi sang float32 trước khi tính log_softmax
        # để tránh sai số làm tròn khi xác suất rất nhỏ
        lp = torch.log_softmax(step_logits[i][0].float(), dim=-1)[tok]
        logprobs.append(float(lp))
    if not logprobs:
        return {"answer_logprob_mean": None, "answer_prob_first": None, "n_answer_tokens": 0}
    return {"answer_logprob_mean": round(sum(logprobs) / len(logprobs), 5),
            "answer_prob_first": round(math.exp(logprobs[0]), 5),
            "n_answer_tokens": len(logprobs)}


class QwenVLM:
    """Bọc Qwen2.5-VL: nạp một lần, trả lời nhiều lần."""

    def __init__(self, s: VLMSettings):
        """Tải (lần đầu) đúng revision, nạp processor và model.

        Các import nặng (torch, transformers) đặt trong hàm: file vẫn import được
        để đọc/test các phần khác mà không cần cài torch.
        """
        if not s.revision or s.revision == "CHANGE_ME":
            raise SystemExit("Chưa pin VLM_MODEL_REVISION: chạy python vqa-server/tools/pin_vlm.py")
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoProcessor

        try:   # tên lớp chuyên biệt của Qwen2.5-VL
            from transformers import Qwen2_5_VLForConditionalGeneration as ModelClass
        except ImportError:   # bản transformers khác: dùng lớp tổng quát cho model ảnh + chữ
            from transformers import AutoModelForImageTextToText as ModelClass

        self.s = s
        self.torch = torch
        local = snapshot_download(s.model_id, revision=s.revision)

        # Số pixel tối thiểu/tối đa quyết định số token ảnh (xem config.py).
        #
        # Dùng min_pixels/max_pixels: đã KIỂM CHỨNG thực tế trên transformers 5.24.1 (ảnh 640×427
        # ra 247 token, đúng giới hạn 256). Transformers báo FutureWarning "sắp bỏ" và gợi ý dùng
        # size={"shortest_edge", "longest_edge"}, nhưng thử cách đó thì giới hạn bị BỎ QUA (ra 345
        # token, tức ảnh giữ nguyên kích thước gốc). Vì vậy giữ cách cũ và tắt đúng cảnh báo này.
        # Khi nâng cấp transformers: chạy try_vqa.py và kiểm tra số token ảnh ≤ giới hạn.
        import warnings
        warnings.filterwarnings("ignore", message=".*min_pixels.*max_pixels.*", category=FutureWarning)
        self.processor = AutoProcessor.from_pretrained(local, min_pixels=s.min_pixels, max_pixels=s.max_pixels)
        self.max_image_tokens = s.max_pixels // (28 * 28)   # 200704 // 784 = 256
        # getattr(torch, "bfloat16") -> torch.bfloat16 (đổi chuỗi trong .env thành kiểu của torch)
        dtype = getattr(torch, s.dtype)
        if s.device == "auto":
            # device_map="auto": CHIA model ra nhiều GPU (ví dụ 2 GPU T4 trên Kaggle).
            # Chỉ cần khi model quá lớn cho một GPU, ví dụ chạy float32 (~15GB) trên T4 16GB.
            # max_memory (không bắt buộc, ví dụ {0: "5GiB", 1: "11GiB"}): giới hạn phần model đặt lên
            # từng GPU, để chừa chỗ cho model khác trên cùng máy (bản demo chạy thật: 7B + 3B + BGE-M3).
            extra = {}
            if getattr(s, "max_memory", None):
                extra["max_memory"] = s.max_memory
            self.model = ModelClass.from_pretrained(local, dtype=dtype, device_map="auto", **extra)
        else:
            self.model = ModelClass.from_pretrained(local, dtype=dtype).to(s.device)
        # Thiết bị chứa lớp ĐẦU TIÊN của model: dữ liệu đầu vào phải được đưa tới đây
        self.input_device = self.model.device
        self.model.eval()   # chế độ suy luận: tắt dropout, kết quả ổn định
        self.image_token_id = getattr(self.model.config, "image_token_id", None)
        self.stop_ids = self._collect_stop_ids()

    def _collect_stop_ids(self) -> set[int]:
        """Gom mọi id token kết thúc mà model có thể dùng để dừng câu trả lời.

        eos_token_id trong generation_config có thể là MỘT số hoặc một LIST (Qwen dùng cả
        <|im_end|> lẫn <|endoftext|>), nên chuẩn hóa về một tập hợp. Thêm pad_token_id vì
        sau khi dừng, generate có thể đệm token pad vào cuối.
        """
        ids = set()
        gen_cfg = getattr(self.model, "generation_config", None)
        tok = getattr(self.processor, "tokenizer", None)
        for value in (getattr(gen_cfg, "eos_token_id", None), getattr(gen_cfg, "pad_token_id", None),
                      getattr(tok, "eos_token_id", None), getattr(tok, "pad_token_id", None)):
            if isinstance(value, int):
                ids.add(value)
            elif isinstance(value, (list, tuple)):
                ids.update(int(v) for v in value)
        return ids

    def _generate(self, inputs: dict):
        """Gọi model.generate, xin trả về thêm logits của từng bước để đo độ tự tin.

        return_dict_in_generate=True : kết quả là object có .sequences (token) và .logits/.scores
        output_logits=True           : logits GỐC của model. Khác với .scores là logits đã qua các
                                       bộ xử lý như repetition_penalty (generation_config của Qwen
                                       có repetition_penalty=1.05). Đo độ tự tin nên dùng logits gốc.

        Greedy vẫn chọn token như cũ: các tham số này chỉ yêu cầu TRẢ VỀ thêm thông tin, không
        đổi cách chọn token. Kiểm tra tái lập ở notebook chặng 8 xác nhận điều này.

        Bản transformers cũ không có output_logits: thử lại chỉ với output_scores.
        """
        common = dict(max_new_tokens=self.s.max_new_tokens, do_sample=False, return_dict_in_generate=True)
        try:
            out = self.model.generate(**inputs, **common, output_logits=True, output_scores=True)
        except (TypeError, ValueError):
            out = self.model.generate(**inputs, **common, output_scores=True)
        step_logits = getattr(out, "logits", None) or out.scores
        return out.sequences, step_logits

    def generate(self, image: str | Path | Image.Image, prompt: str) -> dict:
        """Trả lời MỘT câu hỏi.

        Tham số:
            image  : đường dẫn file ảnh (try_vqa.py, Kaggle) HOẶC ảnh PIL đã mở sẵn
                     (server: ảnh upload qua HTTP nằm trong bộ nhớ, không có đường dẫn)
            prompt : chuỗi từ prompts.build_prompt()

        Trả về:
            {"raw_output": chuỗi model sinh ra,
             "n_input_tokens": tổng số token đầu vào (ảnh + chữ),
             "n_image_tokens": số token hình ảnh,
             "seconds": thời gian sinh}
        """
        torch = self.torch
        if isinstance(image, (str, Path)):
            image = Image.open(image)
        # convert("RGB"): một số ảnh COCO là ảnh xám (1 kênh), ảnh PNG có thể có kênh trong suốt
        # (4 kênh). Model cần đúng 3 kênh màu.
        image = image.convert("RGB")
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=[image], return_tensors="pt").to(self.input_device)

        # CHỐT CHẶN: số token ảnh phải ≤ giới hạn cấu hình. Nếu processor âm thầm bỏ qua
        # max_pixels (như lần thử size=... trước đây), báo lỗi NGAY thay vì chạy sai mà không ai biết.
        n_img = int((inputs["input_ids"] == self.image_token_id).sum()) if self.image_token_id is not None else None
        if n_img is not None and n_img > self.max_image_tokens:
            raise RuntimeError(f"Ảnh tạo {n_img} token, vượt giới hạn {self.max_image_tokens}: "
                               "processor không áp dụng VLM_MAX_PIXELS, kiểm tra lại cách khai báo trong vlm.py")

        t0 = time.perf_counter()
        # inference_mode: không lưu thông tin để tính đạo hàm (chỉ cần khi huấn luyện),
        # nên tiết kiệm RAM và chạy nhanh hơn
        with torch.inference_mode():
            sequences, step_logits = self._generate(inputs)
        seconds = time.perf_counter() - t0

        # sequences chứa CẢ prompt lẫn phần mới sinh; cắt bỏ phần prompt, chỉ giữ token mới
        n_in = inputs["input_ids"].shape[1]
        new_tokens = sequences[0, n_in:]
        raw = self.processor.decode(new_tokens, skip_special_tokens=True)
        return {"raw_output": raw, "n_input_tokens": int(n_in), "n_image_tokens": n_img,
                "seconds": round(seconds, 2), **answer_confidence(step_logits, new_tokens, self.stop_ids)}

    # -------------------------------------------------------------------------
    # Chặng 12: SINH ỨNG VIÊN + KIỂM CHỨNG (context làm "trọng tài", không làm "người viết")
    # -------------------------------------------------------------------------
    def _encode(self, image, prompt: str, answer: str | None = None) -> dict:
        """Mã hóa ảnh + prompt (và đáp án nếu có) theo ĐÚNG chat template lúc suy luận.

        answer=None : văn bản dừng ở "<|im_start|>assistant\\n" (để model sinh tiếp)
        answer="x"  : văn bản có thêm lượt assistant "x<|im_end|>" (để chấm xác suất của "x")
        """
        user = {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}
        if answer is None:
            text = self.processor.apply_chat_template([user], tokenize=False, add_generation_prompt=True)
        else:
            reply = {"role": "assistant", "content": [{"type": "text", "text": answer}]}
            text = self.processor.apply_chat_template([user, reply], tokenize=False, add_generation_prompt=False)
        return self.processor(text=[text], images=[image], return_tensors="pt").to(self.input_device)

    def generate_candidates(self, image, prompt: str, n: int = 5) -> list[str]:
        """Sinh n đáp án ỨNG VIÊN khác nhau bằng beam search (không ngẫu nhiên, chạy lại ra y hệt).

        Beam search giữ n "nhánh" có xác suất cao nhất trong lúc sinh, thay vì chỉ 1 nhánh như greedy.
        Kết quả: n cách trả lời mà model thấy hợp lý nhất, xếp từ cao xuống thấp, ví dụ với ảnh
        người cưỡi voi: ["elephant trainer", "trainer", "rider", "mahout", "keeper"].
        Các ứng viên đều là cách nói của CHÍNH model (từ thông dụng), không phải chữ chép từ Wikipedia.

        Trả về: list ứng viên đã qua extract_answer, bỏ trùng (giữ thứ tự), bỏ chuỗi rỗng.
        """
        from .prompts import extract_answer
        torch = self.torch
        if isinstance(image, (str, Path)):
            image = Image.open(image)
        inputs = self._encode(image.convert("RGB"), prompt)
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=self.s.max_new_tokens, do_sample=False,
                                      num_beams=n, num_return_sequences=n, early_stopping=True)
        n_in = inputs["input_ids"].shape[1]
        seen, cands = set(), []
        for seq in out:
            ans = extract_answer(self.processor.decode(seq[n_in:], skip_special_tokens=True))
            key = ans.strip().lower()
            if key and key not in seen:
                seen.add(key)
                cands.append(ans.strip())
        return cands

    def _score_batch(self, image, prompt: str, candidates: list[str]) -> list[dict]:
        """(Dùng bên trong score_candidates) Chấm MỘT nhóm chuỗi đáp án trong một lần chạy model.

        Model gán bao nhiêu xác suất cho TỪNG ứng viên làm câu trả lời của prompt này?

        Với mỗi ứng viên c, đưa vào model chuỗi [prompt][assistant: c <|im_end|>] (teacher forcing) và
        đọc log-xác-suất model gán cho từng token của c, kể cả token kết thúc. Tính token kết thúc để
        phân biệt "Border" (chưa nói xong) với "Border Collie".

        Đây là cách "hỏi" model: "nếu phải trả lời là c thì em thấy hợp lý đến đâu?". Chạy 2 lần,
        có và không có đoạn văn, là biết đoạn văn làm ứng viên nào hợp lý hơn (verify_select.py).

        Trả về: list {"answer", "logprob_sum", "logprob_mean", "n_tokens"} theo thứ tự candidates.
            logprob_sum  : tổng log-xác-suất (≤ 0); ưu tiên đáp án NGẮN (ít token thì ít số âm cộng vào)
            logprob_mean : trung bình theo token; không thiên vị độ dài
        """
        torch = self.torch
        if isinstance(image, (str, Path)):
            image = Image.open(image)
        image = image.convert("RGB")
        if not candidates:
            return []
        n_prompt = self._encode(image, prompt)["input_ids"].shape[1]
        user = {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}
        texts = [self.processor.apply_chat_template(
            [user, {"role": "assistant", "content": [{"type": "text", "text": c}]}],
            tokenize=False, add_generation_prompt=False) for c in candidates]

        # Chấm CẢ NHÓM ứng viên trong một lần chạy (batch): nhanh gấp nhiều lần so với từng cái.
        # Đệm (padding) bên PHẢI để phần prompt của mọi ứng viên nằm ở cùng vị trí 0..n_prompt-1.
        tok = self.processor.tokenizer
        old_side = tok.padding_side
        tok.padding_side = "right"
        try:
            batch = self.processor(text=texts, images=[image] * len(texts), return_tensors="pt",
                                   padding=True).to(self.input_device)
        finally:
            tok.padding_side = old_side
        with torch.inference_mode():
            logits = self.model(**batch).logits
        # Chỉ giữ logits của phần ĐÁP ÁN rồi mới đổi sang float32: logits cả chuỗi (vài trăm token
        # × 152.000 từ vựng × số ứng viên) quá lớn cho bộ nhớ GPU.
        logprobs = torch.log_softmax(logits[:, n_prompt - 1:-1].float(), dim=-1)
        targets = batch["input_ids"][:, n_prompt:]
        mask = batch["attention_mask"][:, n_prompt:]
        per_tok = logprobs.gather(2, targets.unsqueeze(2)).squeeze(2)

        results = []
        for i, cand in enumerate(candidates):
            vals = []
            for tok_id, lp, m in zip(targets[i].tolist(), per_tok[i].tolist(), mask[i].tolist()):
                if not m:
                    break                       # hết chuỗi thật, phần sau là đệm
                vals.append(lp)
                if tok_id in self.stop_ids:
                    break                       # dừng sau token kết thúc (bỏ "\n" chat template thêm vào)
            results.append({"answer": cand, "logprob_sum": round(sum(vals), 5),
                            "logprob_mean": round(sum(vals) / max(1, len(vals)), 5), "n_tokens": len(vals)})
        return results

    @staticmethod
    def case_variants(answer: str) -> list[str]:
        """Các cách viết hoa / thường của một đáp án: nguyên gốc, viết thường hết, hoa chữ cái đầu.

        Vì sao cần (chặng 12b)? Khi CÓ đoạn văn, Qwen 7B viết hoa chữ cái đầu ở 89% câu trả lời
        ("Sparrow"), còn khi KHÔNG có đoạn văn chỉ 2% ("sparrow"). Nếu chỉ chấm "sparrow", model bị
        "phạt" khi có đoạn văn chỉ vì kiểu chữ, và phép kiểm chứng đo nhầm kiểu chữ thay vì nội dung.
        Cách chấm VQA Accuracy chuyển hết về chữ thường, nên kiểu chữ không làm đổi điểm.
        """
        a = answer.strip()
        variants = [a, a.lower(), a[:1].upper() + a[1:].lower() if a else a]
        out = []
        for v in variants:
            if v and v not in out:
                out.append(v)
        return out

    def score_candidates(self, image, prompt: str, candidates: list[str], case_insensitive: bool = False,
                         batch_size: int = 8) -> list[dict]:
        """Chấm log-xác-suất của từng ứng viên (xem _score_batch), có thể bỏ qua khác biệt kiểu chữ.

        Tham số:
            case_insensitive : True -> chấm mọi kiểu chữ của ứng viên (case_variants), lấy kiểu có
                               tổng log-xác-suất CAO NHẤT. Tức là hỏi model: "em có tin đáp án này
                               không, viết hoa hay thường tùy em?"
            batch_size       : số chuỗi tối đa mỗi lần chạy model. Mỗi chuỗi chứa lại ~250 token ảnh,
                               nên nhóm quá lớn dễ hết bộ nhớ GPU với model 7B.

        Trả về: list {"answer", "logprob_sum", "logprob_mean", "n_tokens", "variant"} theo thứ tự candidates;
                "variant" là kiểu chữ được chọn.
        """
        if not candidates:
            return []
        groups = [self.case_variants(c) if case_insensitive else [c] for c in candidates]
        flat = [v for g in groups for v in g]
        scored = []
        for i in range(0, len(flat), batch_size):
            scored.extend(self._score_batch(image, prompt, flat[i:i + batch_size]))
        results, k = [], 0
        for cand, g in zip(candidates, groups):
            part = scored[k:k + len(g)]
            k += len(g)
            best = max(part, key=lambda x: x["logprob_sum"])
            results.append({**best, "answer": cand, "variant": best["answer"]})
        return results
