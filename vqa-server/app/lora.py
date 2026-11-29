"""
lora.py — Fine-tune LoRA cho Qwen2.5-VL để HỌC CÁCH DÙNG CONTEXT (chặng 10).
=============================================================================

Vì sao cần? Chặng 7-9 cho thấy Qwen (cả 3B lẫn 7B) dùng nguyên bản thì context Wikipedia làm
HẠI nhiều hơn lợi, vì hai lý do mà prompt không sửa được:
    - Lệch ĐỊNH DẠNG : model trả lời bằng câu văn, hoặc từ chối ("The image does not provide...")
    - Lệch MỨC CHI TIẾT: model chép thuật ngữ Wikipedia ("Felis catus") thay vì cách người thường
                         trả lời ("cat") như đáp án OK-VQA
LoRA dạy model trực tiếp từ đáp án OK-VQA của tập train, với chính context mà hệ thống tìm ra.

LoRA là gì (nói ngắn)? Thay vì sửa toàn bộ ~3 tỉ tham số, ta GIỮ NGUYÊN model gốc và gắn thêm vào
mỗi lớp tuyến tính một "miếng vá" nhỏ: W' = W + (alpha / r) · B·A, với A (r × d) và B (d × r),
r = 16 nhỏ hơn rất nhiều so với d = 2048. Chỉ A, B được học (~0,5% số tham số), nên:
    - vừa bộ nhớ một GPU T4 (không cần lưu trạng thái optimizer cho 3 tỉ tham số)
    - khó "quên" kiến thức gốc, vì model gốc không đổi
Giống dán ghi chú lên sách giáo khoa thay vì in lại cả cuốn sách.

Thiết kế dữ liệu: mỗi câu train tạo HAI ví dụ có CÙNG đáp án đích:
    1. có context (đoạn top-1 do HyDE + Hybrid tìm ra, prompt giống lúc đánh giá)
    2. không context (đúng prompt Base 1)
Nhờ vậy model học: câu trả lời phải giống nhau dù context giúp hay nhiễu. Context đúng thì dùng
(mahout, toxoplasmosis), context sai hoặc quá chi tiết thì bỏ qua (cat, không phải Felis catus).

Hàm trong file:
    choose_target   : chọn MỘT đáp án đích từ 10 đáp án của người gán nhãn
    build_examples  : tạo danh sách ví dụ huấn luyện (có / không context)
    encode_example  : biến một ví dụ thành tensor cho model, CHE (mask) phần prompt khỏi hàm mất mát
    apply_lora      : gắn LoRA vào phần NGÔN NGỮ của model (không đụng phần thị giác)
    train_lora      : vòng huấn luyện (fp16 + GradScaler, tích lũy gradient, warmup)
Phần nặng (torch, peft) chỉ import bên trong hàm, nên file vẫn import được để test các phần khác.
"""
from __future__ import annotations

import math
import random
import time
from collections import Counter
from pathlib import Path

from .prompts import build_prompt

IGNORE_INDEX = -100      # giá trị nhãn mà hàm cross-entropy của PyTorch bỏ qua (không tính lỗi)

# Các lớp tuyến tính của phần NGÔN NGỮ trong Qwen2.5 (attention + MLP).
# Phần thị giác (visual) cũng có lớp tên gate_proj/up_proj/down_proj, nên biểu thức chính quy
# loại mọi tên có chữ "visual": chỉ dạy cách ĐỌC và TRẢ LỜI, không dạy lại cách NHÌN ảnh.
LORA_TARGET_REGEX = r"^(?!.*visual).*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"


def choose_target(record: dict) -> str:
    """Chọn MỘT đáp án đích để dạy model, từ 10 đáp án của người gán nhãn.

    Cách chọn: đáp án xuất hiện NHIỀU NHẤT trong record["answers"] (đã chuẩn hóa ở prepare_eval.py).
    Lý do: cách chấm VQA Accuracy cho điểm tối đa khi đáp án trùng ít nhất 3/10 người, nên đáp án
    đa số là đáp án "an toàn" nhất. Ví dụ ["robin" × 4, "cardinal" × 2, "sparrow" × 2, ...] -> "robin".

    Bằng số lần thì chọn đáp án NGẮN hơn (ít từ hơn), rồi theo thứ tự chữ cái để kết quả luôn
    giống nhau giữa các lần chạy. Ưu tiên ngắn vì đáp án OK-VQA ngắn gọn ("cat" hơn "house cat").
    """
    counts = Counter(a.strip() for a in record["answers"] if a and a.strip())
    if not counts:
        raise ValueError(f"Câu {record.get('question_id')} không có đáp án nào")
    return min(counts, key=lambda a: (-counts[a], len(a.split()), a))


def build_examples(records: list[dict], contexts_by_qid: dict, prompt_kwargs: dict,
                   exclude_ids: set | None = None, style: str = "qwen") -> list[dict]:
    """Tạo danh sách ví dụ huấn luyện: mỗi câu -> 1 ví dụ có context + 1 ví dụ không context.

    Tham số:
        records         : các câu train (định dạng prepare_eval.py)
        contexts_by_qid : question_id -> list đoạn văn (build_contexts.py). Câu không có context
                          thì chỉ tạo ví dụ không context.
        prompt_kwargs   : tham số build_prompt cho ví dụ có context, PHẢI giống lúc đánh giá
                          (ví dụ {"layout": "context_first", "guard": True, "max_contexts": 1})
        exclude_ids     : các câu KHÔNG được dùng để huấn luyện (dev100: để chọn epoch công bằng)
        style           : style prompt Base 1 (chặng 5 chọn "qwen")

    Trả về: list {"question_id", "image_file", "prompt", "target", "has_context"}
    """
    exclude_ids = exclude_ids or set()
    examples = []
    for r in records:
        if r["question_id"] in exclude_ids:
            continue
        target = choose_target(r)
        contexts = contexts_by_qid.get(r["question_id"])
        if contexts:
            examples.append({"question_id": r["question_id"], "image_file": r["image_file"],
                             "prompt": build_prompt(r["question"], contexts, style=style, **prompt_kwargs),
                             "target": target, "has_context": True})
        examples.append({"question_id": r["question_id"], "image_file": r["image_file"],
                         "prompt": build_prompt(r["question"], None, style=style),
                         "target": target, "has_context": False})
    return examples


def encode_example(processor, image, prompt: str, target: str) -> dict:
    """Biến một ví dụ (ảnh + prompt + đáp án) thành tensor đầu vào cho model, kèm NHÃN đã che.

    Model học bằng cách đoán từng token kế tiếp. Ta chỉ muốn nó học phần ĐÁP ÁN, không học
    "đoán lại" câu hỏi hay đoạn Wikipedia. Vì vậy:
        full   = [hệ thống][user: ảnh + prompt][assistant: đáp án <|im_end|>]
        prompt = [hệ thống][user: ảnh + prompt][assistant:                  ]   (cùng phần đầu)
        labels = full, nhưng n token đầu (n = độ dài prompt) đổi thành -100 -> không tính lỗi

    Cách tạo prompt GIỐNG HỆT vlm.py lúc suy luận (cùng apply_chat_template, cùng cách gắn ảnh),
    để model được dạy đúng định dạng mà nó sẽ gặp khi đánh giá.

    Trả về: dict tensor batch 1 phần tử: input_ids, attention_mask, pixel_values, image_grid_thw, labels
    """
    user = {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}
    answer = {"role": "assistant", "content": [{"type": "text", "text": target}]}
    prompt_text = processor.apply_chat_template([user], tokenize=False, add_generation_prompt=True)
    full_text = processor.apply_chat_template([user, answer], tokenize=False, add_generation_prompt=False)
    if not full_text.startswith(prompt_text):
        # Nếu chat template thay đổi khiến phần đầu không khớp, che nhãn sẽ sai: dừng ngay
        raise ValueError("Chat template: văn bản đầy đủ không bắt đầu bằng văn bản prompt")

    prompt_ids = processor(text=[prompt_text], images=[image], return_tensors="pt")["input_ids"]
    batch = processor(text=[full_text], images=[image], return_tensors="pt")
    n_prompt = prompt_ids.shape[1]
    if not bool((batch["input_ids"][0, :n_prompt] == prompt_ids[0]).all()):
        raise ValueError("Token của prompt không trùng phần đầu của văn bản đầy đủ")
    labels = batch["input_ids"].clone()
    labels[:, :n_prompt] = IGNORE_INDEX
    if int((labels != IGNORE_INDEX).sum()) == 0:
        raise ValueError("Không còn token đáp án nào để học (đáp án rỗng?)")
    batch["labels"] = labels
    return dict(batch)


def apply_lora(model, r: int = 16, alpha: int = 32, dropout: float = 0.05):
    """Gắn LoRA vào các lớp tuyến tính của phần NGÔN NGỮ, đóng băng mọi tham số còn lại.

    Tham số:
        r       : hạng của miếng vá (độ "rộng" của B·A). 16 là mức phổ biến cho dữ liệu nhỏ (~2.500 ví dụ)
        alpha   : hệ số khuếch đại; mức ảnh hưởng thực tế của miếng vá = alpha / r = 2
        dropout : tắt ngẫu nhiên 5% đầu vào của miếng vá khi học, giảm học thuộc lòng

    Tham số LoRA được đổi sang float32 dù model gốc chạy float16: cập nhật rất nhỏ (lr × gradient
    ~ 1e-6) cộng vào số float16 dễ bị làm tròn về 0, khiến model không học được gì.

    Trả về: model đã bọc PeftModel (chỉ tham số LoRA có requires_grad=True).
    """
    import torch
    from peft import LoraConfig, get_peft_model

    cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, target_modules=LORA_TARGET_REGEX,
                     bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    for name, p in model.named_parameters():
        if p.requires_grad:
            p.data = p.data.to(torch.float32)
    return model


def count_trainable(model) -> dict:
    """Đếm số tham số được học / tổng số tham số (để in ra, kiểm tra LoRA gắn đúng chỗ)."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return {"trainable": trainable, "total": total, "percent": round(100 * trainable / total, 3)}


def lr_at(step: int, total_steps: int, warmup_steps: int) -> float:
    """Hệ số nhân learning rate tại một bước: tăng dần trong warmup, rồi giảm tuyến tính về 0.

    Warmup: những bước đầu LoRA còn ngẫu nhiên, gradient lớn và lộn xộn; bắt đầu bằng lr nhỏ giúp
    không làm hỏng model ngay từ đầu. Giảm dần về cuối giúp "hạ cánh" êm vào điểm tốt.
    """
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    remain = total_steps - warmup_steps
    return max(0.0, (total_steps - step) / remain) if remain > 0 else 1.0


def train_lora(model, processor, examples: list[dict], image_dir: str | Path, epochs: int = 2,
               lr: float = 1e-4, grad_accum: int = 8, warmup_ratio: float = 0.05, seed: int = 42,
               log_every: int = 50, on_epoch_end=None, max_steps: int | None = None) -> list[dict]:
    """Huấn luyện LoRA. Mỗi bước 1 ví dụ; cộng dồn gradient grad_accum bước rồi mới cập nhật.

    Tham số:
        model        : PeftModel từ apply_lora, đã nằm trên GPU
        processor    : processor của Qwen2.5-VL (vlm.processor)
        examples     : từ build_examples
        image_dir    : thư mục ảnh (ảnh = image_dir / image_file)
        epochs       : số lần duyệt hết dữ liệu
        lr           : learning rate của tham số LoRA
        grad_accum   : tích lũy gradient: batch hiệu dụng = grad_accum ví dụ (GPU T4 chỉ vừa batch 1
                       vì mỗi ví dụ có ~250 token ảnh + tới ~400 token chữ)
        warmup_ratio : tỉ lệ bước khởi động (xem lr_at)
        seed         : hạt giống xáo trộn dữ liệu, để chạy lại cho cùng thứ tự
        log_every    : in loss trung bình mỗi N ví dụ
        on_epoch_end : hàm gọi sau mỗi epoch, on_epoch_end(epoch) -> dict (ví dụ chấm dev100)
        max_steps    : dừng sớm sau N ví dụ (chỉ dùng để thử nhanh / test)

    Kỹ thuật tiết kiệm bộ nhớ:
        - gradient checkpointing: không lưu mọi kết quả trung gian, tính lại khi lan truyền ngược
          (chậm hơn ~30% nhưng giảm mạnh bộ nhớ)
        - autocast float16 + GradScaler: tính bằng float16 cho nhanh; GradScaler nhân loss lên
          trước khi lan truyền ngược để gradient nhỏ không bị làm tròn về 0, rồi chia lại trước
          khi cập nhật. Nếu gặp gradient vô cực (tràn số), bỏ qua bước đó và giảm hệ số nhân.

    Trả về: lịch sử [{"epoch", "step", "loss", "lr", ...}] (kèm kết quả on_epoch_end)
    """
    import torch
    from PIL import Image

    image_dir = Path(image_dir)
    device = next(p for p in model.parameters() if p.requires_grad).device
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    n_total = len(examples) * epochs if max_steps is None else min(max_steps, len(examples) * epochs)
    total_updates = max(1, math.ceil(n_total / grad_accum))
    warmup = max(1, int(total_updates * warmup_ratio))

    model.train()
    model.config.use_cache = False                     # cache chỉ dùng khi sinh chữ, không dùng khi học
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()                 # cần cho checkpointing khi model gốc bị đóng băng

    rng = random.Random(seed)
    history, step, update, run_loss, run_n, t0 = [], 0, 0, 0.0, 0, time.time()
    for epoch in range(1, epochs + 1):
        order = list(range(len(examples)))
        rng.shuffle(order)
        for i in order:
            if max_steps is not None and step >= max_steps:
                break
            ex = examples[i]
            image = Image.open(image_dir / ex["image_file"]).convert("RGB")
            batch = {k: v.to(device) for k, v in encode_example(processor, image, ex["prompt"], ex["target"]).items()}
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                loss = model(**batch).loss / grad_accum
            scaler.scale(loss).backward()
            run_loss += float(loss.detach()) * grad_accum
            run_n += 1
            step += 1
            if step % grad_accum == 0 or step == n_total:
                for g in optimizer.param_groups:
                    g["lr"] = lr * lr_at(update, total_updates, warmup)
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(params, 1.0)     # chặn gradient quá lớn làm hỏng model
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                update += 1
            if step % log_every == 0:
                rec = {"epoch": epoch, "step": step, "loss": round(run_loss / run_n, 4),
                       "lr": optimizer.param_groups[0]["lr"], "sec": round(time.time() - t0)}
                history.append(rec)
                print(f"  epoch {epoch} | {step}/{n_total} ví dụ | loss {rec['loss']:.4f} | "
                      f"lr {rec['lr']:.2e} | {rec['sec']} giây")
                run_loss, run_n = 0.0, 0
        if on_epoch_end is not None:
            model.eval()
            model.gradient_checkpointing_disable()
            model.config.use_cache = True
            history.append({"epoch": epoch, "step": step, "eval": on_epoch_end(epoch)})
            model.train()
            model.config.use_cache = False
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if max_steps is not None and step >= max_steps:
            break
    model.eval()
    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    return history
