"""
Chạy engine của GPU backend với QwenVLM THẬT trên model Qwen2.5-VL tí hon (CPU, vài giây).

Bắt lỗi lắp ráp giữa engine và vlm.py (sai tên hàm, sai kiểu ảnh, sai định dạng kết quả) trước khi
tốn giờ GPU trên Kaggle. Model tí hon dựng ở vqa-server/tests/test_lora_tiny.py. Không đo chất lượng.
Thiếu torch / transformers / tokenizers thì bỏ qua.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("tokenizers")
pytest.importorskip("peft")   # test_lora_tiny import app.lora

from demo.backend import loader  # noqa: E402

loader.setup()
sys.path.insert(0, str(ROOT / "vqa-server" / "tests"))
from test_lora_tiny import make_model, make_processor  # noqa: E402


@pytest.fixture(scope="module")
def tiny_vlm():
    """QwenVLM thật (đủ các hàm generate / generate_candidates / score_candidates) bọc model tí hon."""
    from app.vlm import QwenVLM

    proc = make_processor()
    model = make_model(proc.tokenizer)
    vlm = object.__new__(QwenVLM)
    vlm.s = type("S", (), {"max_new_tokens": 3})()
    vlm.torch, vlm.processor, vlm.model = torch, proc, model.eval()
    vlm.max_image_tokens, vlm.input_device = 10_000, torch.device("cpu")
    vlm.image_token_id = proc.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    vlm.stop_ids = {proc.tokenizer.convert_tokens_to_ids("<|im_end|>")}
    return vlm


def test_engine_with_real_vlm_code(tiny_vlm):
    import verify_select as vs
    from PIL import Image

    from demo.backend.engine import DemoEngine
    from demo.backend.mock import MockEncoder

    eng = DemoEngine(tiny_vlm, tiny_vlm, MockEncoder(), {"batch_size": 2})
    img = Image.new("RGB", (100, 80), (60, 120, 200))
    h = eng.hyde(img, "What is this?")
    assert len(h["query_vector"]) == 1024 and isinstance(h["hypothetical_document"], str)

    ctx = [{"title": "Okapi", "text": "The okapi is related to the giraffe."}]
    out = eng.answer(img, "What is this?", {"adv1": ctx, "adv2": ctx})
    assert out["candidates"], "phải có ít nhất ứng viên Base 1"
    for c in out["candidates"]:
        assert c["noctx"]["logprob_sum"] <= 0 and "variant" in c["ctx_adv2"]
    # Đáp án chọn phải đúng như verify_select.select trên chính các điểm vừa chấm
    assert out["chosen"] == vs.select(out, "adv2", 0.1, "sum")
    assert set(out["timings"]) == {"base1", "beams", "anchors", "scoring"}
