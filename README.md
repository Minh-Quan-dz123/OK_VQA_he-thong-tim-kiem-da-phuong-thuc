# OK-VQA: Hệ thống hỏi đáp về ảnh cần kiến thức ngoài (miền động vật)

Hệ thống trả lời câu hỏi về ảnh mà **bản thân ảnh không đủ thông tin**, phải dùng thêm kiến thức
bên ngoài (Wikipedia). Bài toán lấy từ bộ dữ liệu **OK-VQA**, giới hạn ở miền **động vật**.

> Ví dụ: ảnh một người ngồi trên lưng voi, câu hỏi *"Người huấn luyện voi được gọi là gì?"*.
> Đáp án **mahout** không có trong ảnh, phải biết từ kiến thức ngoài.

Hệ thống kết hợp ba kỹ thuật:

1. **Multimodal HyDE**: mô hình thị giác - ngôn ngữ (VLM) nhìn ảnh, viết một đoạn văn giả định
   có tên con vật, dùng đoạn đó để tìm kiếm thay cho câu hỏi gốc.
2. **Truy hồi lai**: BM25 (từ khóa) + Dense (vector) + RRF + Rerank trên kho Wikipedia động vật.
3. **Sinh ứng viên + kiểm chứng**: Qwen2.5-VL-7B sinh nhiều đáp án khi chỉ nhìn ảnh; đoạn
   Wikipedia truy hồi được chỉ dùng để chấm và chọn giữa các đáp án đó.

## Kết quả

VQA Accuracy chính thức trên tập **val (787 câu)**:

| Hệ thống | VQA Accuracy | So với Base 1 |
|---|---|---|
| Base 1: Qwen2.5-VL-7B chỉ nhìn ảnh | 64.90 | mốc so sánh |
| Đọc đoạn văn rồi trả lời (cách RAG thông thường) | 44.78 | −20.12 |
| **Sinh ứng viên + kiểm chứng (hệ thống cuối)** | **67.09** | **+2.19** (KTC 95%: +0.66 .. +3.58) |
| Trần: luôn chọn được ứng viên tốt nhất (cần biết đáp án) | 86.12 | giới hạn trên |

- Tham số chọn bằng **kiểm định chéo 5 phần** trên val + dev100: mỗi câu val được trả lời bằng
  tham số chọn mà không nhìn thấy câu đó.
- Khoảng tin cậy tính bằng **bootstrap**; khoảng này không chứa 0 nên mức tăng không phải do may.
- **Không fine-tune** model nào.

---

## 1. Kiến trúc hệ thống

### 1.1. Sơ đồ tổng thể

```mermaid
flowchart TB
    subgraph OFF["Giai đoạn offline: dựng kho tri thức (data-indexing)"]
        W["Wikipedia động vật"] --> PRE["Làm sạch + chia đoạn<br/>200 từ, chồng lấn 40 từ"]
        PRE --> PG[("PostgreSQL<br/>kho đoạn văn")]
        PRE --> LUC[("Lucene<br/>chỉ mục BM25")]
        PRE --> ENC["BGE-M3<br/>vector 1024 chiều"] --> QD[("Qdrant<br/>chỉ mục vector")]
    end

    subgraph ON["Giai đoạn online: trả lời một câu hỏi"]
        IN["Ảnh + câu hỏi"] --> HY["1. HyDE (hyde-server)<br/>Qwen2.5-VL-3B viết P_hypo<br/>BGE-M3 tạo vector"]
        HY --> RT["2. Truy hồi lai (retrieval-service)<br/>BM25 + Dense, gộp RRF, Rerank"]
        LUC -.-> RT
        QD -.-> RT
        PG -.-> RT
        RT --> CTX["Đoạn Wikipedia top-1"]
        IN --> GEN["3. Sinh ứng viên (Qwen2.5-VL-7B)<br/>Base 1 + 5 beam + đáp án neo"]
        CTX --> GEN
        GEN --> SC["4. Chấm ứng viên<br/>log P không / có đoạn văn"]
        CTX --> SC
        SC --> SEL["5. Chọn<br/>noctx + 0.1 × (ctx − noctx)"]
        SEL --> OUT["Đáp án"]
    end
```

### 1.2. Luồng xử lý một câu hỏi

| Bước | Thành phần | Đầu vào | Đầu ra |
|---|---|---|---|
| 1. HyDE | `hyde-server` (Qwen2.5-VL-3B + BGE-M3) | Ảnh + câu hỏi | Đoạn văn giả định P_hypo + vector 1024 chiều |
| 2. Truy hồi lai | `retrieval-service` | P_hypo + vector | Top 5 đoạn Wikipedia |
| 3. Sinh ứng viên | Qwen2.5-VL-7B | Ảnh + câu hỏi (+ đoạn top-1 cho đáp án neo) | Khoảng 5–7 ứng viên ngắn |
| 4. Chấm ứng viên | Qwen2.5-VL-7B | Từng ứng viên, có và không có đoạn văn | 2 log-xác-suất cho mỗi ứng viên |
| 5. Chọn | `evaluation/src/verify_select.py` | Điểm của các ứng viên | Đáp án cuối |

### 1.3. Công thức chọn đáp án

$$\text{điểm}(c) = \underbrace{\log P(c \mid \text{ảnh}, q)}_{\text{noctx}} + \lambda \cdot \Big(\underbrace{\log P(c \mid \text{ảnh}, \text{đoạn văn}, q)}_{\text{ctx}} - \log P(c \mid \text{ảnh}, q)\Big), \qquad \lambda = 0.1$$

- **noctx**: độ tin của model vào ứng viên khi chỉ nhìn ảnh (điểm chính).
- **ctx − noctx**: đoạn văn ủng hộ (+) hay phản đối (−) ứng viên.
- **λ = 0.1**: đoạn văn chỉ được góp ý 10%, vì đoạn top-1 chỉ chứa đáp án ở khoảng 45% số câu.
- Chấm **không phân biệt hoa thường**, gộp log-xác-suất các token bằng **tổng**.

Dạng công thức trùng với Classifier-Free Guidance và Context-Aware Decoding, nhưng với hệ số
nhỏ hơn 1 để **giảm** ảnh hưởng của tài liệu thay vì tăng.

### 1.4. Vì sao không dùng cách RAG thông thường

Cách "ghép đoạn văn vào prompt rồi để model tự trả lời" (Retrieve-then-Read) làm điểm **tụt dưới
Base 1** ở mọi thí nghiệm:

- Model **chép chữ** trong đoạn văn, **trả lời cả câu** hoặc **từ chối** (khoảng 18% câu với 7B).
- Khoảng một nửa số câu, đoạn văn **đúng chủ đề nhưng không chứa đáp án**, và model tin chữ hơn
  tin ảnh nên bị dẫn lệch.

Hệ thống cuối đảo vai trò: **ảnh quyết định chính, tài liệu chỉ phá thế phân vân**.

---

## 2. Các thành phần

| Thành phần | Công nghệ | Cổng | Vai trò |
|---|---|---|---|
| PostgreSQL | postgres:16 (Docker) | 5433 | Lưu bài và đoạn văn Wikipedia |
| Qdrant | qdrant v1.19.2 (Docker) | 6333 / 6334 | Chỉ mục vector BGE-M3, collection `wikipedia_chunks_v1` |
| Lucene | Pyserini (Java 21) | | Chỉ mục BM25 |
| `hyde-server` | FastAPI + Qwen2.5-VL-3B + BGE-M3 | 8001 | `POST /api/v1/hyde`: ảnh + câu hỏi → P_hypo + vector |
| `retrieval-service` | FastAPI + BM25 + Qdrant + RRF (k = 60) + bge-reranker-base | 8002 | `POST /api/v1/retrieve`: P_hypo + vector → đoạn văn |
| `vqa-server` | FastAPI + Qwen2.5-VL | 8003 | `POST /api/v1/vqa`: trả lời theo cách cũ (một lần, có / không có đoạn văn) |
| `demo` | Gradio + GPU backend trên Kaggle | 7860 | Giao diện: tải ảnh, nhập câu hỏi → trả lời theo hệ thống cuối |

Model dùng (đều được ghim revision cố định để tái lập kết quả):

| Model | Dùng ở |
|---|---|
| Qwen2.5-VL-3B-Instruct | HyDE (viết P_hypo) |
| Qwen2.5-VL-7B-Instruct | Sinh và chấm ứng viên (hệ thống cuối) |
| BAAI/bge-m3 | Vector cho đoạn văn và P_hypo |
| BAAI/bge-reranker-base | Rerank |

---

## 3. Cấu trúc thư mục

```
OK_VQA_he-thong-tim-kiem-da-phuong-thuc/
├── data-indexing/       Dựng kho tri thức (offline)
├── hyde-server/         Bước 1: Multimodal HyDE
├── retrieval-service/   Bước 2: Truy hồi lai
├── vqa-server/          Bước 3–4: VLM trả lời, sinh và chấm ứng viên
├── evaluation/          Chấm điểm, phân tích lỗi, chọn đáp án, báo cáo
├── demo/                Giao diện Gradio + GPU backend chạy trên Kaggle
├── docs/                Sơ đồ kiến trúc (PlantUML)
├── pipeline/            (dự kiến) gộp các bước thành một service
├── docker/              (dự kiến) cấu hình Docker riêng
├── docker-compose.yml   PostgreSQL + Qdrant
└── data/                Dữ liệu, chỉ mục, kết quả Kaggle (không đưa lên git)
```

### 3.1. `data-indexing/`: dựng kho tri thức

| File | Nhiệm vụ |
|---|---|
| `download_okvqa.py` | Tải OK-VQA, lọc câu hỏi về động vật, tải ảnh COCO tương ứng |
| `collect_wikipedia.py` | Thu thập bài Wikipedia về động vật |
| `preprocess.py` | Làm sạch bài Wikipedia |
| `chunking.py` | Chia bài thành đoạn 200 từ, chồng lấn 40 từ |
| `database.py` | Nạp bài và đoạn văn vào PostgreSQL |
| `build_sparse_index.py` | Dựng chỉ mục BM25 bằng Pyserini / Lucene |
| `build_dense_index.py`, `export_for_kaggle.py`, `okvqa_encode_bge_m3.ipynb`, `import_dense_vectors.py` | Encode đoạn văn bằng BGE-M3 (trên Kaggle) rồi nạp vào Qdrant |
| `pin_model.py` | Ghim phiên bản BGE-M3, tạo "mẫu vân tay" để kiểm tra vector khớp nhau giữa các máy |
| `validate_indexes.py` | Đối chiếu PostgreSQL, Lucene, Qdrant có cùng số đoạn |
| `measure_coverage.py` | Đo tỉ lệ đáp án OK-VQA xuất hiện trong kho Wikipedia |

### 3.2. `hyde-server/`: Multimodal HyDE

| File / thư mục | Nhiệm vụ |
|---|---|
| `app/hyde_prompt.py` | Prompt yêu cầu VLM gọi tên con vật và viết đoạn văn kiểu bách khoa; làm sạch đầu ra |
| `app/vlm.py` | Bọc Qwen2.5-VL (sinh câu trả lời, beam search, chấm ứng viên). Bản sao y hệt `vqa-server/app/vlm.py` |
| `app/embedding.py` | Encode P_hypo bằng BGE-M3 |
| `app/main.py` | API `POST /api/v1/hyde` |
| `app/hyde_batch.py`, `kaggle/` | Chạy HyDE hàng loạt cho cả bộ dữ liệu trên GPU Kaggle |
| `tools/` | Gọi thử API, kiểm tra vector khớp, đóng gói lên Kaggle |

### 3.3. `retrieval-service/`: truy hồi lai

| File | Nhiệm vụ |
|---|---|
| `app/sparse.py` | Tìm bằng BM25 (Lucene) |
| `app/dense.py` | Tìm bằng vector (Qdrant) |
| `app/fusion.py` | Gộp hai bảng xếp hạng bằng Reciprocal Rank Fusion (k = 60) |
| `app/reranker.py` | Sắp xếp lại bằng bge-reranker-base |
| `app/service.py`, `app/main.py` | Ghép các bước, API `POST /api/v1/retrieve` |
| `tools/run_retrieval.py` | Chạy truy hồi hàng loạt cho cả bộ dữ liệu |
| `tools/rerank_offline.py`, `kaggle/okvqa_rerank.ipynb` | Rerank hàng loạt trên GPU Kaggle |

### 3.4. `vqa-server/`: trả lời, sinh và chấm ứng viên

| File / thư mục | Nhiệm vụ |
|---|---|
| `app/prompts.py` | Tạo prompt: Base 1, đặt đoạn văn lên trước, prompt neo, ví dụ mẫu; tách đáp án ngắn |
| `app/vlm.py` | `generate` (Base 1), `generate_candidates` (beam search), `score_candidates` (log-xác-suất, không phân biệt hoa thường) |
| `app/batch.py` | Chạy hàng loạt, ghi kết quả từng câu kèm độ tự tin |
| `app/lora.py` | Fine-tune LoRA (đã viết, **không dùng** trong hệ thống cuối) |
| `app/main.py` | API `POST /api/v1/vqa` theo cách cũ |
| `kaggle/` | Notebook từng chặng thí nghiệm (7 → 12b) trên GPU T4 x2 |
| `tools/export_*` | Đóng gói code + dữ liệu cho từng chặng lên Kaggle |

### 3.5. `evaluation/`: chấm điểm và phân tích

| File | Nhiệm vụ |
|---|---|
| `prepare_eval.py`, `check_okvqa_data.py` | Tạo và kiểm tra tập đánh giá (val, dev100) |
| `vqa_metric.py` | **VQA Accuracy chính thức** (chuẩn hóa đáp án, trung bình bỏ-ra-từng-người) |
| `retrieval_metric.py`, `evaluate_retrieval.py`, `compare_retrieval.py` | Đo truy hồi: tỉ lệ đoạn văn chứa đáp án @1, @5, @20, MRR |
| `build_contexts.py` | Lấy top 5 đoạn văn của từng thí nghiệm để đưa cho VLM |
| `evaluate_vqa.py`, `compare_vqa.py`, `analyze_errors.py` | Chấm VQA, so với Base 1, phân loại lỗi, in ví dụ "bị đoạn văn lừa" |
| `gating.py`, `stage8_report.py` | Chặng 8–11: độ tự tin, gating, hậu xử lý |
| `verify_select.py`, `stage12_report.py` | **Hệ thống cuối**: gộp ứng viên, công thức chọn, kiểm định chéo, bootstrap |
| `results/` | Kết quả đã chấm của các thí nghiệm |

### 3.6. `demo/`: giao diện

| File / thư mục | Nhiệm vụ |
|---|---|
| `app.py` | Giao diện Gradio: tải ảnh, nhập câu hỏi → đáp án |
| `core/live.py` | Gọi GPU backend (HyDE) → Retrieval Service → GPU backend (trả lời) |
| `core/scoring.py`, `core/settings.py` | Xếp hạng ứng viên, cấu hình hệ thống cuối |
| `backend/engine.py` | Chạy đủ các bước của hệ thống cuối cho một câu (trên GPU) |
| `backend/server.py` | API `/health`, `/hyde`, `/answer`, có mã truy cập |
| `backend/mock.py` | Model giả để thử giao diện không cần GPU |
| `kaggle/okvqa_demo_backend.ipynb` | Bật GPU backend trên Kaggle, mở ra Internet qua cloudflared |
| `tools/export_demo_backend.py` | Đóng gói code + cấu hình lên Kaggle |

### 3.7. `data/` (không đưa lên git)

| Thư mục | Chứa gì |
|---|---|
| `data/raw/` | OK-VQA gốc, ảnh COCO |
| `data/processed/eval/` | Tập đánh giá `okvqa_animals_{val,dev100}.jsonl` |
| `data/processed/contexts/` | Đoạn văn của từng thí nghiệm |
| `data/indexes/` | Chỉ mục Lucene, mẫu vân tay BGE-M3 |
| `data/kaggle/` | Gói đầu vào và kết quả tải về của từng chặng chạy trên Kaggle |

---

## 4. Lộ trình thí nghiệm

| Chặng | Nội dung | Kết quả chính (val) |
|---|---|---|
| 0–3 | Môi trường, tải dữ liệu, dựng kho Wikipedia, chỉ mục BM25 + Qdrant | |
| 4–6 | Retrieval Service, VQA Server + Base 1, HyDE Server | Base 1 (3B): 60.69 |
| 7 | 6 thí nghiệm: Base 1–4 (truy vấn bằng câu hỏi), adv1–2 (truy vấn bằng HyDE) | HyDE tìm trúng @5: 43–58% → 67–72%; nhưng mọi thí nghiệm có đoạn văn đều < Base 1 |
| 8 | Prompt mới (đoạn văn lên trước, 1 đoạn), độ tự tin, gating | adv1: 37.46 → 50.93 (3B) |
| 9 | Đổi sang Qwen2.5-VL-7B | Base 1: **64.90**; đọc đoạn văn: 44.78 |
| 10 | Fine-tune LoRA (đã viết, không chạy) | |
| 11 | Prompt neo + ví dụ mẫu + hậu xử lý | 64.04 |
| 12 | Sinh ứng viên + kiểm chứng | 64.93; phát hiện lỗi đo do chữ hoa |
| 12b | Chấm không phân biệt hoa thường, kiểm định chéo 5 phần, bootstrap | **67.09** |
| 13 | Giao diện demo + GPU backend Kaggle | Chạy thật được |

| Thí nghiệm chặng 7 | Truy vấn | Cách tìm | VQA (3B) |
|---|---|---|---|
| base1 | (không tìm) | | 60.69 |
| base2 | Câu hỏi | BM25 | 32.35 |
| base3 | Câu hỏi | Dense | 26.56 |
| base4 | Câu hỏi | Hybrid | 26.05 |
| adv1 | HyDE | Hybrid | 37.46 |
| adv2 | HyDE | Hybrid + Rerank | 38.32 |

---

## 5. Cách chạy

Mỗi thành phần có README riêng với hướng dẫn chi tiết: `hyde-server/README.md`,
`retrieval-service/README.md`, `vqa-server/README.md`, `demo/README.md`.

### 5.0. Cài đặt

#### Cần chuẩn bị

| Phần mềm | Dùng để |
|---|---|
| **Python 3.11** | Chạy toàn bộ code |
| **JDK 21** (đặt biến môi trường `JAVA_HOME`) | Tìm kiếm BM25 (Pyserini chạy trên Java) |
| **Docker Desktop** | Chạy PostgreSQL và Qdrant |
| **Tài khoản Kaggle** | Chạy model trên GPU khi demo |
| **Thư mục `data/`** | Dữ liệu, chỉ mục, kết quả đã chạy. Không có trong git vì rất nặng |

#### Các bước cài đặt

Mở PowerShell ở thư mục gốc của dự án, chạy lần lượt **từng lệnh một**.

**Bước 1. Đặt dữ liệu vào đúng chỗ**
Tải dữ liệu data: https://drive.google.com/drive/folders/1Q0qZu-GDrQFO-8HpaUjXOLpttEdeH5zZ?hl=vi
Thêm thư mục `data/` vào thư mục gốc dự án, sao cho có đường dẫn `data/processed/`, `data/indexes/`, `data/kaggle/`.

**Bước 2. Tạo môi trường Python cho phần truy hồi**

```powershell
py -3.11 -m venv data-indexing\.venv
.\data-indexing\.venv\Scripts\Activate.ps1
pip install -r data-indexing/requirements.txt -r retrieval-service/requirements.txt
```

**Bước 3. Bật Docker và nạp dữ liệu vào PostgreSQL + Qdrant** (chỉ làm một lần)

Mở Docker Desktop, đợi hiện "Engine running", rồi chạy (vẫn trong môi trường của bước 2):

```powershell
docker compose up -d
python data-indexing/src/database.py
python data-indexing/src/import_dense_vectors.py
python data-indexing/src/validate_indexes.py
```

Lệnh cuối kiểm tra PostgreSQL, Lucene và Qdrant có cùng số đoạn văn. Báo khớp là xong.

**Bước 4. Tạo môi trường Python cho giao diện demo**

```powershell
deactivate
py -3.11 -m venv demo\.venv
.\demo\.venv\Scripts\Activate.ps1
pip install -r demo/requirements.txt
```

**Bước 5. Kiểm tra**

```powershell
python -m pytest evaluation/tests demo/tests -q
```

Tất cả test báo `passed` là cài đặt thành công. Để chạy demo, xem mục 5.3.

### 5.1. Hạ tầng

```powershell
docker compose up -d          # PostgreSQL (5433) + Qdrant (6333)
```

### 5.2. Xem số liệu đánh giá (không cần GPU)

```powershell
python evaluation/src/compare_retrieval.py --tags question,hyde --split val
python evaluation/src/compare_vqa.py --examples 5
python evaluation/src/stage8_report.py --in-dir data/kaggle/stage9_output --tag stage9_7b
python evaluation/src/stage12_report.py --in-dir data/kaggle/stage12b_output --file-prefix candidates_rescored --sources adv2 --tag stage12b
```

### 5.3. Demo

Cần 3 phần chạy cùng lúc (chi tiết trong `demo/README.md`):

1. Notebook Kaggle `demo/kaggle/okvqa_demo_backend.ipynb` (GPU T4 x2, bật Internet), chạy tới cell 5.
   Cell 4 in ra địa chỉ backend và mã truy cập.
2. Retrieval Service trên laptop:
   ```powershell
   uvicorn app.main:app --app-dir retrieval-service --port 8002
   ```
3. Giao diện:
   ```powershell
   $env:DEMO_BACKEND_URL="https://....trycloudflare.com"
   $env:DEMO_BACKEND_TOKEN="...."
   python demo/app.py            # http://127.0.0.1:7860
   ```

### 5.4. Kiểm thử

```powershell
python -m pytest evaluation/tests -q
python -m pytest demo/tests -q
```

---

## 6. Hạn chế hiện tại

| Hạn chế | Số liệu |
|---|---|
| Khâu **chọn** ứng viên còn yếu | Đáp án đúng có trong danh sách ở 86% câu, nhưng chỉ chọn trúng 67% |
| Đoạn văn vẫn làm hại một số câu | Giúp rõ ràng khoảng 195 câu, làm hại khoảng 89 câu |
| Truy hồi chưa đủ tốt | Đoạn top-1 chỉ chứa đáp án ở khoảng 45% câu; rerank làm tỉ lệ tìm trúng @5 giảm (71.16 → 67.34) |
| Chạy chậm | 20–40 giây mỗi câu (Base 1: 1–2 giây) |
| Phụ thuộc Kaggle | Không có GPU riêng; khoảng 30 giờ GPU mỗi tuần |
| Chưa kiểm chứng độc lập | val và dev100 đã dùng để chọn tham số (dù có kiểm định chéo) |
| Phạm vi hẹp | Chỉ câu hỏi tiếng Anh về động vật |
| Hệ thống cuối chưa thành service | `vqa-server` vẫn chạy cách cũ; hệ thống cuối nằm trong notebook đánh giá và `demo/backend` |

---

## 7. Hướng phát triển

### 7.1. Mở rộng bộ dữ liệu

| Hướng | Cách làm | Mục tiêu |
|---|---|---|
| **Thêm miền kiến thức** | Mở rộng sang các nhóm câu hỏi khác của OK-VQA (phương tiện, đồ ăn, thể thao, nhà cửa...), thu thập thêm bài Wikipedia tương ứng | Kiểm tra hệ thống có hoạt động ngoài miền động vật không |
| **Dùng toàn bộ OK-VQA** | Chạy trên toàn bộ tập val của OK-VQA thay vì chỉ phần động vật | So sánh trực tiếp với các bài báo đã công bố |
| **Tập kiểm tra độc lập** | Dùng A-OKVQA, hoặc tự gán nhãn một tập mới chưa từng dùng để chọn tham số | Xác nhận +2.19 không phụ thuộc vào tập đã dùng |
| **Mở rộng kho tri thức** | Thêm nguồn ngoài Wikipedia (Wikidata, từ điển động vật, sách giáo khoa sinh học); tăng số bài cho các loài hiếm | Tăng tỉ lệ đoạn văn chứa đáp án |
| **Câu hỏi tiếng Việt** | Xây bộ câu hỏi tiếng Việt, thêm Wikipedia tiếng Việt vào kho (BGE-M3 đã hỗ trợ đa ngôn ngữ) | Phục vụ người dùng Việt Nam |
| **Ảnh ngoài COCO** | Thêm ảnh tự chụp, ảnh từ các nguồn khác (iNaturalist...) | Kiểm tra độ bền với ảnh thực tế |

### 7.2. Cải thiện các phần thiếu sót

| Thiếu sót | Hướng cải thiện |
|---|---|
| **Khâu chọn ứng viên** (67 so với trần 86) | Cho λ thay đổi theo từng câu, dựa trên độ tin của truy hồi (điểm rerank cao thì tin đoạn văn hơn); dùng nhiều đoạn văn thay vì chỉ top-1 rồi gộp điểm; huấn luyện một bộ chọn nhỏ (ví dụ hồi quy logistic) trên các đặc trưng noctx, ctx, nguồn ứng viên, độ dài |
| **Truy hồi** | Rerank theo hướng "có chứa đáp án không" thay vì "giống câu hỏi"; thêm truy hồi bằng ảnh (vector CLIP / SigLIP) bên cạnh truy vấn chữ; cải thiện prompt HyDE (chưa A/B test các biến thể) |
| **Tốc độ** | Tái sử dụng phần mã hóa ảnh và tiền tố prompt giữa các lần chấm ứng viên; lượng tử hóa 4-bit để 7B chạy trên một GPU; chạy song song HyDE và Base 1 |
| **Thành service hoàn chỉnh** | Đưa `DemoEngine.answer()` vào `vqa-server` thành endpoint mới, ví dụ `POST /api/v1/vqa/verify`; hoàn thiện thư mục `pipeline/` để gọi cả hệ thống bằng một API |
| **Hạ tầng** | Chạy trên GPU riêng hoặc dịch vụ đám mây thay vì Kaggle; đóng gói toàn bộ bằng Docker |
| **Đánh giá** | Báo cáo thêm theo từng dạng câu hỏi; ghi lại các bước trung gian (P_hypo, đoạn văn, ứng viên) cho từng câu để phân tích lỗi theo khâu |