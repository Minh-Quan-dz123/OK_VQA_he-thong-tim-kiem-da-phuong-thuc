# Demo: OK-VQA miền động vật

Giao diện đơn giản: **tải ảnh lên, nhập câu hỏi (tiếng Anh), model trả lời**. Phía sau là hệ thống
cuối của chặng 12b (VQA Accuracy val 67.09, Base 1 64.90).

## Sơ đồ chạy thật

```
 Laptop: giao diện Gradio (cổng 7860)
   │ 1. ảnh + câu hỏi ───────────────► Kaggle: GPU backend (qua cloudflared)
   │ ◄─────────────── P_hypo + vector    Qwen2.5-VL-3B viết P_hypo, BGE-M3 tạo vector
   │ 2. P_hypo + vector ─────────────► Laptop: Retrieval Service (cổng 8002)
   │ ◄──────────── đoạn văn adv1, adv2    BM25 + Qdrant + RRF (+ Rerank)
   │ 3. ảnh + câu hỏi + đoạn văn ────► Kaggle: GPU backend
   │ ◄───── ứng viên + điểm + đáp án      Qwen2.5-VL-7B: Base 1, beam, neo, chấm, chọn
```

Retrieval ở laptop vì cần chỉ mục Lucene, Qdrant, PostgreSQL đã dựng ở chặng 3; model ở Kaggle vì
laptop không có GPU.

## 1. Cài đặt (một lần, PowerShell ở thư mục gốc repo)

```powershell
py -3.11 -m venv demo\.venv
.\demo\.venv\Scripts\Activate.ps1
pip install -r demo/requirements.txt
python -m pytest demo/tests -q      # test_engine_tiny tự bỏ qua nếu không có torch
```

## 2. Chạy

### 2a. Đóng gói GPU backend (laptop, một lần)

```powershell
python demo/tools/export_demo_backend.py
```

Tạo `data/kaggle/okvqa_demo_backend.zip`, upload lên Kaggle thành Dataset **okvqa-demo-backend**.
Cấu hình (model, revision, prompt) được đọc từ chính các gói chặng 6, 9, 11, 12, không gõ tay.

### 2b. Bật GPU backend (Kaggle)

1. Mở `demo/kaggle/okvqa_demo_backend.ipynb` trên Kaggle.
2. Settings: Accelerator **GPU T4 x2**, **Internet on**.
3. Add Input: **okvqa-demo-backend** (bắt buộc), **okvqa-vqa-input** (để kiểm tra Base 1 tái lập chặng 9).
4. Chạy **interactive**, lần lượt cell 1 → 5 (không dùng Save & Run All: cần notebook sống để phục vụ).
5. Cell 4 in ra:
   ```
   $env:DEMO_BACKEND_URL="https://....trycloudflare.com"
   $env:DEMO_BACKEND_TOKEN="...."
   ```
6. Cell 5 chạy mãi để giữ server. Dùng xong bấm **Stop session** (đỡ tốn giờ GPU).

Hết bộ nhớ GPU ở cell 2: đặt `SHARE_HYDE = True` (HyDE dùng luôn Qwen 7B, không nạp 3B). Chạy được,
nhưng P_hypo khác chặng 6 nên đoạn văn truy hồi có thể khác lúc báo cáo.

### 2c. Bật Retrieval Service (laptop, cửa sổ PowerShell riêng)

```powershell
docker compose up -d                  # Qdrant + PostgreSQL
retrieval-service/.venv/Scripts/Activate.ps1
uvicorn app.main:app --app-dir retrieval-service --port 8002
```

Giữ reranker (không đặt `LOAD_RERANKER=false`): adv2 là Hybrid **+ Rerank**. Thiếu reranker thì app
vẫn chạy, nhưng báo rõ adv2 đang dùng tạm kết quả chưa rerank.

### 2d. Bật giao diện

```powershell
$env:DEMO_BACKEND_URL="https://....trycloudflare.com"   # dán từ cell 4
$env:DEMO_BACKEND_TOKEN="...."
python demo/app.py
```

Mở http://127.0.0.1:7860, chọn ảnh, gõ câu hỏi, bấm Submit. Mỗi câu mất khoảng 20–40 giây.

### Thử đường ống mà không cần Kaggle

```powershell
python demo/backend/server.py --mock --port 8010      # GPU backend với model GIẢ
$env:DEMO_BACKEND_URL="http://127.0.0.1:8010"; python demo/app.py
```

Đáp án lúc này vô nghĩa (model giả), chỉ để kiểm tra giao diện, Retrieval Service và các bước nối với nhau.

## Cấu trúc thư mục

| Đường dẫn | Vai trò |
|---|---|
| `app.py` | Giao diện Gradio (ảnh + câu hỏi -> trả lời) |
| `core/settings.py` | Cấu hình cuối (adv2, tổng, λ = 0.1) |
| `core/scoring.py` | Xếp hạng ứng viên (gọi thẳng `verify_select`), chấm VQA |
| `core/live.py` | Gọi GPU backend + Retrieval Service |
| `backend/engine.py` | Một câu hỏi qua đủ các bước (chạy trên Kaggle) |
| `backend/server.py` | API `/health`, `/hyde`, `/answer` + mã truy cập |
| `backend/mock.py` | Model giả để thử trên laptop |
| `backend/loader.py` | Nạp `hyde-server/app` dưới tên `hyde_app` (tránh trùng tên `app`) |
| `tools/export_demo_backend.py` | Đóng gói code + cấu hình cho Kaggle |
| `kaggle/okvqa_demo_backend.ipynb` | Notebook bật GPU backend + cloudflared |

## Lưu ý

- Chạy thật cho đúng kết quả đã báo cáo khi ảnh, câu hỏi và đoạn văn giống lúc chạy thí nghiệm: dùng
  chung code (`build_prompt`, `generate_candidates`, `score_candidates`, `verify_select.select`).
- Địa chỉ cloudflared đổi mỗi lần chạy lại cell 4. Mã truy cập chặn người lạ dùng GPU qua địa chỉ đó.
- Hệ thống thiết kế và đánh giá cho **câu hỏi tiếng Anh về động vật**; câu hỏi ngoài miền này vẫn
  chạy nhưng không có số đo chất lượng.
