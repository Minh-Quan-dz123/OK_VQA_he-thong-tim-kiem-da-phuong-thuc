# Retrieval Service (chặng 4)

Hybrid retrieval cho OK-VQA: BM25 (Lucene) + Dense (BGE-M3 / Qdrant) → RRF → Cross-Encoder rerank → Top-K đoạn Wikipedia.

```text
P_hypo ──► BM25 ──► Top-K1 ─┐
                            ├──► RRF ──► Top-20 ──► PostgreSQL ──► Reranker ──► Top-K2
V_query ─► Dense ─► Top-K1 ─┘
```

## Yêu cầu

- Chặng 3 đã hoàn thành: PostgreSQL + Qdrant (Docker) có dữ liệu, `data/indexes/lucene_wikipedia_chunks_v1/` và 2 file `*.meta.json`.
- Python 3.11, JDK 21 (`JAVA_HOME`), Docker Desktop đang chạy.

## Cài đặt (PowerShell, ở thư mục gốc repo)

```powershell
py -3.11 -m venv retrieval-service\.venv
.\retrieval-service\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r retrieval-service/requirements.txt
Copy-Item retrieval-service/.env.example retrieval-service/.env     # sửa DATABASE_URL giống data-indexing/.env
python retrieval-service/tools/pin_reranker.py                     # dán RERANKER_MODEL_REVISION vào .env
```

## Chạy

| Việc | Lệnh |
|---|---|
| Test tự động (không cần Docker) | `python -m pytest retrieval-service/tests -v` |
| Thử từ dòng lệnh, in từng bước | `python retrieval-service/tools/try_retrieve.py --text "..."` |
| Bật server | `uvicorn app.main:app --app-dir retrieval-service --port 8002` |
| Gọi API (terminal khác) | `python retrieval-service/tools/call_api.py --text "..."` |
| Trang thử API | http://localhost:8002/docs |

## API

`POST /api/v1/retrieve`

| Trường | Mặc định | Ý nghĩa |
|---|---|---|
| `hypothetical_document` | — | P_hypo (hoặc câu hỏi Q); dùng cho BM25 và reranker |
| `query_vector` | — | V_query 1024 chiều (BGE-M3, revision theo `wikipedia_chunks_v1.meta.json`) |
| `top_k_retrieval` | 50 | K1, mỗi nhánh |
| `top_k_fusion` | 20 | Số ứng viên sau RRF |
| `top_k_rerank` | 5 | K2, số đoạn trả về |
| `mode` | `hybrid` | `hybrid` / `sparse` / `dense` |
| `rerank` | `true` | Có chấm lại bằng Cross-Encoder không |
| `debug` | `false` | Trả thêm kết quả từng nhánh |

Response: `passages[]` (`chunk_id`, `title`, `text`, `score`, `url`, `rank`, `rrf_score`, `rerank_score`, `sparse_rank`, `dense_rank`) và `timings_ms`.

| Thí nghiệm (chặng 7) | `mode` | `rerank` |
|---|---|---|
| Base 2: BM25 | sparse | false |
| Base 3: Dense | dense | false |
| Base 4: Hybrid + RRF | hybrid | false |
| Advanced 1: HyDE + Hybrid | hybrid | false |
| Advanced 2: HyDE + Hybrid + Reranker | hybrid | true |

## Cấu hình cố định

| Tham số | Giá trị | Nguồn |
|---|---|---|
| BM25 k1, b | 0.9, 0.4 | `data/indexes/lucene_wikipedia_chunks_v1.meta.json` |
| RRF k | 60 | `app/config.py` |
| Reranker | `BAAI/bge-reranker-base`, revision pin trong `.env` | `tools/pin_reranker.py` |
| Điểm reranker | sigmoid ∈ (0, 1) | `normalize=True` |
