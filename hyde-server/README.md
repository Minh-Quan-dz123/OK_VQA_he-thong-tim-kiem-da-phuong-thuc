# HyDE Server (chặng 6)

Multimodal HyDE: **ảnh + câu hỏi -> Qwen2.5-VL viết đoạn văn kiểu Wikipedia (P_hypo) -> BGE-M3 encode (V_query)**.
Đầu ra dùng thẳng làm request cho Retrieval Service.

## Cài đặt (PowerShell, ở thư mục gốc repo)

```powershell
py -3.11 -m venv hyde-server\.venv
.\hyde-server\.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r hyde-server/requirements.txt
Copy-Item hyde-server/.env.example hyde-server/.env    # đặt VLM_MODEL_REVISION giống vqa-server/.env
```

## Chạy

| Việc | Lệnh |
|---|---|
| Test (mock, không cần model) | `python -m pytest hyde-server/tests -v` |
| Kiểm thử tương thích với Data Indexing | `python hyde-server/tools/check_compat.py` |
| Server, mock | `$env:HYDE_MOCK="true"; python -m uvicorn app.main:app --app-dir hyde-server --port 8001` |
| Server, model thật | `python -m uvicorn app.main:app --app-dir hyde-server --port 8001` |
| Gọi API (+ chuyển sang Retrieval) | `python hyde-server/tools/call_hyde.py --qid 53555 --retrieve` |
| Đóng gói chạy hàng loạt trên Kaggle | `python hyde-server/tools/export_for_kaggle.py` rồi dùng `kaggle/okvqa_hyde.ipynb` |

## API

`POST /api/v1/hyde`, multipart/form-data: `image` (file), `question` (text).

Response (JSON): `hypothetical_document`, `query_vector` (1024 số, chuẩn hóa L2), `raw_output`, `used_fallback`,
`n_words`, `n_image_tokens`, `gen_seconds`, `embed_seconds`, `vlm_model`, `embed_model`, `mock`.

Hai trường đầu đúng tên trong request của Retrieval Service (`POST /api/v1/retrieve`).

## Cấu hình

| Thành phần | Nguồn cấu hình | Ghi chú |
|---|---|---|
| Qwen2.5-VL | `hyde-server/.env` | Cùng revision với VQA Server; `HYDE_MAX_NEW_TOKENS=160` |
| BGE-M3 | `data/indexes/wikipedia_chunks_v1.meta.json` (chặng 3) | Không đặt trong .env, để luôn khớp index |
| `app/vlm.py` | Bản sao của `vqa-server/app/vlm.py` | `tests/test_vlm_sync.py` bắt buộc hai bản giống hệt |

## Kết quả (dev100, Answer-Containment@5, cách hiểu major)

| Cấu hình | Câu hỏi gốc | HyDE | Chênh lệch |
|---|---|---|---|
| BM25 | 33,3 | 57,6 | +24,2 |
| Dense | 41,4 | 55,6 | +14,2 |
| Hybrid | 41,4 | 55,6 | +14,2 |
| Hybrid + Rerank | 44,4 | 53,5 | +9,1 |

Kiểm thử tương thích: cosine với vector chặng 3 = 1,0000001 (laptop và GPU Kaggle).
