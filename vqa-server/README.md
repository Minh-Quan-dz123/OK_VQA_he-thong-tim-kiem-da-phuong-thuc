# VQA Server (chặng 5)

Ảnh + câu hỏi (+ Top-K đoạn Wikipedia) → Qwen2.5-VL-3B-Instruct → câu trả lời ngắn (1–3 từ).

## Cài đặt (PowerShell, ở thư mục gốc repo)

```powershell
py -3.11 -m venv vqa-server\.venv
.\vqa-server\.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r vqa-server/requirements.txt
Copy-Item vqa-server/.env.example vqa-server/.env
python vqa-server/tools/pin_vlm.py          # tải ~7,5GB, dán VLM_MODEL_REVISION vào .env
```

## Chạy

| Việc | Lệnh |
|---|---|
| Test (mock, không cần model) | `python -m pytest vqa-server/tests -v` |
| Thử VLM trực tiếp, không qua server | `python vqa-server/tools/try_vqa.py --n 2` |
| Server, VLM thật | `uvicorn app.main:app --app-dir vqa-server --port 8003` |
| Server, VLM giả | `$env:VQA_MOCK="true"; uvicorn app.main:app --app-dir vqa-server --port 8003` |
| Gọi API (terminal khác) | `python vqa-server/tools/call_vqa.py --qid 53555` |
| Trang thử API | http://localhost:8003/docs |

## API

`POST /api/v1/vqa`, **multipart/form-data**

| Trường | Kiểu | Bắt buộc | Ý nghĩa |
|---|---|---|---|
| `image` | file | ✅ | Ảnh jpg/png, tối đa 10MB |
| `question` | text | ✅ | Câu hỏi |
| `contexts_json` | text | | Chuỗi JSON: `[{"title": ..., "text": ...}]`. Trường thừa (score, rank...) được bỏ qua. Bỏ trống = Base 1 |
| `max_words_per_context` | int | | Cắt mỗi đoạn còn N từ |

Response (JSON): `answer` (đáp án ngắn để chấm), `raw_output`, `prompt`, `n_contexts`, `n_input_tokens`, `n_image_tokens`, `seconds`, `model`, `mock`.

## Cấu hình (`.env`)

| Biến | Mặc định | Ghi chú |
|---|---|---|
| `VLM_MODEL_ID` | `Qwen/Qwen2.5-VL-3B-Instruct` | |
| `VLM_MODEL_REVISION` | — | Pin bằng `tools/pin_vlm.py` |
| `VLM_DTYPE` | `bfloat16` | ~7,6GB RAM trên CPU |
| `VLM_DEVICE` | `cpu` | `cuda` trên Kaggle |
| `VLM_MIN_PIXELS` / `VLM_MAX_PIXELS` | 50176 / 200704 | 64–256 token ảnh. `vlm.py` báo lỗi nếu vượt |
| `VLM_MAX_NEW_TOKENS` | 10 | Greedy decoding (`do_sample=False`) |

## Hiệu năng đo được (laptop, CPU, bf16)

Nạp model ~19 giây; mỗi câu (không context, 247 token ảnh) ~43–57 giây. Chạy hàng loạt dùng Kaggle GPU.
