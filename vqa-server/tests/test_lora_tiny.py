"""
test_lora_tiny.py — Chạy THỬ TOÀN BỘ đường LoRA trên một Qwen2.5-VL TÍ HON (chặng 10).

Model tí hon: đúng kiến trúc Qwen2.5-VL (phần thị giác + phần ngôn ngữ) nhưng chỉ 2 lớp, kích thước
64, tham số ngẫu nhiên; tokenizer dựng tay với đủ token đặc biệt của Qwen. Không tải gì từ mạng,
chạy trên CPU vài giây. Mục đích: bắt lỗi LẮP RÁP (che nhãn, gắn LoRA, lan truyền ngược, sinh chữ
sau khi gắn LoRA) trước khi tốn hàng giờ GPU trên Kaggle. Không đo chất lượng.

Cần torch, transformers, peft, tokenizers; thiếu thì bỏ qua.
Chạy: python -m pytest vqa-server/tests/test_lora_tiny.py -v
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch = pytest.importorskip("torch")
pytest.importorskip("peft")
pytest.importorskip("tokenizers")
transformers = pytest.importorskip("transformers")

from app.lora import IGNORE_INDEX, apply_lora, build_examples, count_trainable, encode_example, train_lora  # noqa: E402

SPECIAL = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|vision_end|>",
           "<|image_pad|>", "<|video_pad|>"]
WORDS = ["[UNK]", "system", "user", "assistant", "You", "are", "a", "helpful", "assistant.", "Question:",
         "What", "is", "this?", "Answer", "the", "question", "using", "single", "word", "or", "phrase.",
         "Reference", "passages", "from", "Wikipedia", "(they", "may", "be", "irrelevant):", "-", "Okapi:",
         "okapi", "giraffe", "cat", "dog", "The", "related", "to", "giraffe."]
TEMPLATE = (
    "{% for message in messages %}{% if loop.first and message['role'] != 'system' %}"
    "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n{% endif %}"
    "<|im_start|>{{ message['role'] }}\n{% for content in message['content'] %}"
    "{% if content['type'] == 'image' %}<|vision_start|><|image_pad|><|vision_end|>"
    "{% elif content['type'] == 'text' %}{{ content['text'] }}{% endif %}{% endfor %}<|im_end|>\n"
    "{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")


def make_processor():
    """Dựng processor Qwen2.5-VL thật (Qwen2VLImageProcessor + tokenizer tự tạo), không cần mạng."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen2_5_VLProcessor, Qwen2VLImageProcessor
    from transformers import Qwen2VLVideoProcessor

    vocab = {w: i for i, w in enumerate(WORDS)}
    tk = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="[UNK]", eos_token="<|im_end|>",
                                  pad_token="<|endoftext|>")
    tok.add_special_tokens({"additional_special_tokens": SPECIAL})
    img = Qwen2VLImageProcessor(min_pixels=56 * 56, max_pixels=112 * 112)
    # Processor bắt buộc có video processor dù ta không dùng video
    return Qwen2_5_VLProcessor(image_processor=img, tokenizer=tok, video_processor=Qwen2VLVideoProcessor(),
                               chat_template=TEMPLATE)


def make_model(tok):
    """Qwen2.5-VL 2 lớp, kích thước 64, tham số ngẫu nhiên (seed cố định)."""
    from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration
    torch.manual_seed(0)
    ids = {t: tok.convert_tokens_to_ids(t) for t in SPECIAL}
    cfg = Qwen2_5_VLConfig(
        text_config=dict(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048,
                         rope_scaling={"type": "mrope", "mrope_section": [2, 3, 3]},
                         eos_token_id=ids["<|im_end|>"], pad_token_id=ids["<|endoftext|>"]),
        vision_config=dict(depth=2, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64,
                           patch_size=14, spatial_merge_size=2, temporal_patch_size=2, window_size=56,
                           fullatt_block_indexes=[1]),
        image_token_id=ids["<|image_pad|>"], video_token_id=ids["<|video_pad|>"],
        vision_start_token_id=ids["<|vision_start|>"], vision_end_token_id=ids["<|vision_end|>"])
    model = Qwen2_5_VLForConditionalGeneration(cfg).eval()
    model.generation_config.eos_token_id = ids["<|im_end|>"]
    model.generation_config.pad_token_id = ids["<|endoftext|>"]
    return model


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    from PIL import Image
    d = tmp_path_factory.mktemp("img")
    for i in (1, 2):
        Image.new("RGB", (100, 80), (40 * i, 120, 200)).save(d / f"{i}.jpg")
    proc = make_processor()
    return proc, make_model(proc.tokenizer), d


def test_encode_che_dung_phan_prompt(setup):
    from PIL import Image
    proc, _, d = setup
    b = encode_example(proc, Image.open(d / "1.jpg"), "Question: What is this?", "okapi")
    learned = b["labels"][0][b["labels"][0] != IGNORE_INDEX].tolist()
    # Chỉ học: "okapi" + <|im_end|> (template không tách "\n" thành token riêng với WordLevel)
    assert proc.tokenizer.convert_ids_to_tokens(learned) == ["okapi", "<|im_end|>"]
    n_img = int((b["input_ids"] == proc.tokenizer.convert_tokens_to_ids("<|image_pad|>")).sum())
    assert n_img > 0 and "pixel_values" in b and "image_grid_thw" in b


def test_lora_hoc_duoc_va_sinh_duoc(setup):
    proc, model, d = setup
    recs = [{"question_id": 1, "question": "What is this?", "image_file": "1.jpg", "answers": ["okapi"] * 10},
            {"question_id": 2, "question": "What is this?", "image_file": "2.jpg", "answers": ["cat"] * 10}]
    ctx = {1: [{"title": "Okapi", "text": "The okapi is related to the giraffe."}]}
    ex = build_examples(recs, ctx, {"layout": "context_first", "guard": False, "max_contexts": 1})
    assert len(ex) == 3

    model = apply_lora(model, r=4, alpha=8, dropout=0.0)
    stats = count_trainable(model)
    assert 0 < stats["percent"] < 50
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    assert names and not any("visual" in n for n in names)          # phần thị giác không bị đụng
    assert all(p.dtype == torch.float32 for p in model.parameters() if p.requires_grad)

    before = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    hist = train_lora(model, proc, ex, d, epochs=3, lr=5e-3, grad_accum=1, log_every=3,
                      on_epoch_end=lambda e: {"epoch_done": e})
    losses = [h["loss"] for h in hist if "loss" in h]
    assert losses and all(l == l for l in losses)                      # không có NaN
    assert losses[-1] < losses[0]                                       # loss giảm: model có học
    changed = sum(not torch.equal(before[n], p) for n, p in model.named_parameters() if p.requires_grad)
    assert changed > 0
    assert [h["eval"]["epoch_done"] for h in hist if "eval" in h] == [1, 2, 3]

    # Sinh chữ qua QwenVLM.generate với model đã gắn LoRA (đúng cách notebook dùng)
    from app.vlm import QwenVLM
    vlm = object.__new__(QwenVLM)
    vlm.s = type("S", (), {"max_new_tokens": 4})()
    vlm.torch, vlm.processor, vlm.model = torch, proc, model
    vlm.max_image_tokens, vlm.input_device = 10_000, torch.device("cpu")
    vlm.image_token_id = proc.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    vlm.stop_ids = {proc.tokenizer.convert_tokens_to_ids("<|im_end|>")}
    out = vlm.generate(d / "2.jpg", ex[2]["prompt"])
    assert "raw_output" in out and out["n_answer_tokens"] >= 0


def test_sinh_va_cham_ung_vien(setup):
    """Chặng 12: generate_candidates (beam) và score_candidates chạy được với QwenVLM thật."""
    proc, model, d = setup
    from app.vlm import QwenVLM
    vlm = object.__new__(QwenVLM)
    vlm.s = type("S", (), {"max_new_tokens": 3})()
    vlm.torch, vlm.processor, vlm.model = torch, proc, model.eval()
    vlm.max_image_tokens, vlm.input_device = 10_000, torch.device("cpu")
    vlm.image_token_id = proc.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    vlm.stop_ids = {proc.tokenizer.convert_tokens_to_ids("<|im_end|>")}
    cands = vlm.generate_candidates(d / "1.jpg", "Question: What is this?", n=3)
    assert 1 <= len(cands) <= 3 and len(set(c.lower() for c in cands)) == len(cands)
    scores = vlm.score_candidates(d / "1.jpg", "Question: What is this?", ["cat", "okapi giraffe"])
    assert [s["answer"] for s in scores] == ["cat", "okapi giraffe"]
    assert all(s["logprob_sum"] <= 0 for s in scores)
    assert scores[0]["n_tokens"] == 2 and scores[1]["n_tokens"] == 3    # từ + <|im_end|>
    assert scores[1]["logprob_mean"] == pytest.approx(scores[1]["logprob_sum"] / 3, abs=1e-4)


def test_cham_theo_batch_bang_cham_tung_cai(setup):
    """Chấm cả nhóm (có đệm) phải ra ĐÚNG điểm như chấm riêng từng ứng viên."""
    proc, model, d = setup
    from app.vlm import QwenVLM
    vlm = object.__new__(QwenVLM)
    vlm.s = type("S", (), {"max_new_tokens": 3})()
    vlm.torch, vlm.processor, vlm.model = torch, proc, model.eval()
    vlm.max_image_tokens, vlm.input_device = 10_000, torch.device("cpu")
    vlm.image_token_id = proc.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    vlm.stop_ids = {proc.tokenizer.convert_tokens_to_ids("<|im_end|>")}
    cands = ["cat", "okapi giraffe", "the dog is related to the cat"]
    together = vlm.score_candidates(d / "2.jpg", "Question: What is this?", cands)
    alone = [vlm.score_candidates(d / "2.jpg", "Question: What is this?", [c])[0] for c in cands]
    for a, b in zip(together, alone):
        assert a["n_tokens"] == b["n_tokens"]
        assert a["logprob_sum"] == pytest.approx(b["logprob_sum"], abs=1e-3)


def test_cham_khong_phan_biet_kieu_chu(setup):
    """Chặng 12b: case_insensitive lấy kiểu chữ có điểm cao nhất, và không thấp hơn chấm nguyên gốc."""
    proc, model, d = setup
    from app.vlm import QwenVLM
    assert QwenVLM.case_variants("german Shepherd") == ["german Shepherd", "german shepherd", "German shepherd"]
    assert QwenVLM.case_variants("cat") == ["cat", "Cat"]
    vlm = object.__new__(QwenVLM)
    vlm.s = type("S", (), {"max_new_tokens": 3})()
    vlm.torch, vlm.processor, vlm.model = torch, proc, model.eval()
    vlm.max_image_tokens, vlm.input_device = 10_000, torch.device("cpu")
    vlm.image_token_id = proc.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    vlm.stop_ids = {proc.tokenizer.convert_tokens_to_ids("<|im_end|>")}
    cands = ["cat", "okapi giraffe", "dog"]
    plain = vlm.score_candidates(d / "1.jpg", "Question: What is this?", cands)
    ci = vlm.score_candidates(d / "1.jpg", "Question: What is this?", cands, case_insensitive=True, batch_size=2)
    assert [x["answer"] for x in ci] == cands
    for p, c in zip(plain, ci):
        assert c["logprob_sum"] >= p["logprob_sum"] - 1e-4
        assert c["variant"].lower() == c["answer"].lower()
