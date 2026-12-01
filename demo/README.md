# Demo có giao diện: OK-VQA miền động vật

Giao diện web (Gradio) cho hệ thống cuối: **sinh ứng viên + kiểm chứng bằng đoạn văn** (chặng 12b),
VQA Accuracy trên val 787 câu là **67.09**, Base 1 là **64.90**.

| Thẻ | Làm gì | Cần gì |
|---|---|---|
| **Xem lại kết quả** | Duyệt 887 câu dev100 + val đã chạy: ảnh, đáp án Base 1 / hệ thống, bảng ứng viên có điểm, đoạn Wikipedia, P_hypo. Lọc theo "đổi và tốt hơn", "đổi và tệ hơn", "chọn sai dù có ứng viên đúng"... | Chỉ file trên laptop |
| **Chạy thật** | Tải ảnh bất kỳ + gõ câu hỏi, hệ thống chạy đủ các bước từ đầu | GPU backend (Kaggle) + Retrieval Service (laptop) |
| **Cách hoạt động** | Sơ đồ, công thức chọn đáp án, bảng kết quả | Không |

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
python -m venv demo/.venv
demo/.venv/Scripts/Activate.ps1
pip install -r demo/requirements.txt
python -m pytest demo/tests -q      # test_engine_tiny tự bỏ qua nếu không có torch
```

## 2. Chế độ xem lại (không cần GPU)

Cần các file đã có từ những chặng trước:

| File | Từ đâu |
|---|---|
| `data/processed/eval/okvqa_animals_{val,dev100}.jsonl` | chặng 5 |
| `data/raw/coco/...` (ảnh, theo trường `image_path`) | chặng 1 |
| `data/kaggle/stage12b_output/candidates_rescored_{val,dev100}.jsonl` | output Kaggle chặng 12b |
| `data/processed/contexts/contexts_adv2_{val,dev100}.jsonl` (không bắt buộc) | chặng 7 |
| `data/kaggle/hyde_output/hyde_{val,dev100}.jsonl` (không bắt buộc) | chặng 6 |

```powershell
python demo/app.py
```

Mở http://127.0.0.1:7860. Thẻ điểm tổng tự tính lại từ file và báo **Khớp** nếu ra đúng 64.90 → 67.09.
File để chỗ khác thì chỉ đường bằng biến môi trường: `DEMO_EVAL_DIR`, `DEMO_CANDIDATES_DIR`,
`DEMO_CONTEXTS_DIR`, `DEMO_HYDE_DIR`, `DEMO_IMAGES_ROOT`.

## 3. Chế độ chạy thật

### 3a. Đóng gói GPU backend (laptop, một lần)

```powershell
python demo/tools/export_demo_backend.py
```

Tạo `data/kaggle/okvqa_demo_backend.zip`, upload lên Kaggle thành Dataset **okvqa-demo-backend**.
Cấu hình (model, revision, prompt) được đọc từ chính các gói chặng 6, 9, 11, 12, không gõ tay.

### 3b. Bật GPU backend (Kaggle)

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

### 3c. Bật Retrieval Service (laptop, cửa sổ PowerShell riêng)

```powershell
docker compose up -d                  # Qdrant + PostgreSQL
retrieval-service/.venv/Scripts/Activate.ps1
uvicorn app.main:app --app-dir retrieval-service --port 8002
```

Giữ reranker (không đặt `LOAD_RERANKER=false`): adv2 là Hybrid **+ Rerank**. Thiếu reranker thì app
vẫn chạy, nhưng báo rõ adv2 đang dùng tạm kết quả chưa rerank.

### 3d. Bật giao diện

```powershell
$env:DEMO_BACKEND_URL="https://....trycloudflare.com"   # dán từ cell 4
$env:DEMO_BACKEND_TOKEN="...."
python demo/app.py
```

Thẻ **Chạy thật** → **Kiểm tra kết nối** (cả hai phải "sẵn sàng") → chọn ảnh, gõ câu hỏi tiếng Anh →
**Trả lời**. Mỗi câu mất khoảng 20–40 giây. Nút **Chạy thật câu này** ở thẻ Xem lại chép ảnh + câu hỏi
sang để so kết quả chạy thật với kết quả có sẵn.

### Thử đường ống mà không cần Kaggle

```powershell
python demo/backend/server.py --mock --port 8010      # GPU backend với model GIẢ
$env:DEMO_BACKEND_URL="http://127.0.0.1:8010"; python demo/app.py
```

Đáp án lúc này vô nghĩa (model giả), chỉ để kiểm tra giao diện, Retrieval Service và các bước nối với nhau.

## Cấu trúc thư mục

| Đường dẫn | Vai trò |
|---|---|
| `app.py` | Giao diện Gradio |
| `ui_render.py` | Dựng HTML: thẻ đáp án, bảng ứng viên, đoạn văn |
| `core/settings.py` | Đường dẫn dữ liệu + cấu hình cuối (adv2, tổng, λ = 0.1) |
| `core/scoring.py` | Xếp hạng ứng viên (gọi thẳng `verify_select`), chấm VQA |
| `core/replay.py` | Chế độ xem lại |
| `core/live.py` | Chế độ chạy thật: gọi GPU backend + Retrieval Service |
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
