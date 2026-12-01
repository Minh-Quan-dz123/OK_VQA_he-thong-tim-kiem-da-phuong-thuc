"""
live.py — Chế độ CHẠY THẬT: gửi ảnh + câu hỏi mới qua toàn bộ hệ thống.
=====================================================================

Ba máy cùng làm việc:

    Laptop (giao diện)            Kaggle (GPU backend)              Laptop (Retrieval Service)
    ------------------            --------------------              --------------------------
    1. gửi ảnh + câu hỏi  ─────►  HyDE: Qwen 3B viết P_hypo,
                                  BGE-M3 -> V_query
    2. nhận P_hypo + V_query ◄────
    3. gửi P_hypo + V_query ─────────────────────────────────────►  BM25 + Qdrant + RRF (+ Rerank)
    4. nhận đoạn văn adv1, adv2 ◄─────────────────────────────────
    5. gửi ảnh + câu hỏi + đoạn văn ─►  Qwen 7B: Base 1, beam, neo,
                                       chấm ứng viên, chọn đáp án
    6. nhận ứng viên + đáp án ◄──────

Vì sao Retrieval Service chạy trên laptop mà không lên Kaggle? Nó cần chỉ mục Lucene, Qdrant và
PostgreSQL (kho đoạn văn) đã dựng ở chặng 3: dời lên Kaggle phải chép cả kho Wikipedia lên. Còn
model thì ngược lại: laptop không có GPU. Mỗi phần chạy ở nơi hợp với nó.

Giống một bếp ăn chia hai gian: gian nướng (GPU, Kaggle) và gian kho (dữ liệu, laptop); người phục
vụ (giao diện) chạy qua lại giữa hai gian theo đúng thứ tự món.

adv1 = Hybrid không rerank, adv2 = Hybrid + Rerank (giống bảng thí nghiệm ở build_contexts.py).
Retrieval Service bật không có reranker thì adv2 dùng tạm kết quả adv1 và giao diện báo rõ.
"""
from __future__ import annotations

import io
import json
import time
from pathlib import Path
from typing import Callable

import httpx

from .scoring import rank_candidates
from .settings import FINAL_AGG, FINAL_LAMBDA, FINAL_SOURCE, RETRIEVAL_PARAMS


class LiveError(RuntimeError):
    """Lỗi có thông báo dễ hiểu để hiện thẳng lên giao diện."""


def _image_bytes(image) -> tuple[str, bytes, str]:
    """Đổi ảnh (đường dẫn file hoặc PIL.Image) thành (tên file, nội dung, kiểu) để gửi multipart.

    Đường dẫn file: gửi NGUYÊN nội dung file (không nén lại, ảnh giữ y như ảnh gốc).
    PIL.Image: nén PNG (không mất chất lượng).
    """
    if isinstance(image, (str, Path)):
        path = Path(image)
        suffix = path.suffix.lower()
        mime = "image/png" if suffix == ".png" else "image/jpeg"
        return path.name, path.read_bytes(), mime
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="PNG")
    return "image.png", buf.getvalue(), "image/png"


def _detail(resp: httpx.Response) -> str:
    """Lấy thông báo lỗi trong body JSON của FastAPI ({"detail": ...}); không có thì lấy chữ thô."""
    try:
        return str(resp.json().get("detail", resp.text))
    except (ValueError, AttributeError):
        return resp.text[:300]


class LiveClient:
    """Gọi GPU backend + Retrieval Service để trả lời một câu hỏi mới."""

    def __init__(self, backend_url: str, retrieval_url: str, token: str = "", timeout: float = 300.0,
                 transport: httpx.BaseTransport | None = None):
        """Tham số:
            backend_url   : địa chỉ GPU backend, ví dụ https://xxxx.trycloudflare.com
            retrieval_url : địa chỉ Retrieval Service, ví dụ http://127.0.0.1:8002
            token         : mã truy cập do notebook Kaggle in ra
            timeout       : số giây tối đa chờ một request (bước trả lời có thể mất ~30 giây)
            transport     : chỉ dùng khi test (giả lập server, không gọi mạng thật)
        """
        self.backend = backend_url.rstrip("/")
        self.retrieval = retrieval_url.rstrip("/")
        self.headers = {"X-Demo-Token": token} if token else {}
        self.http = httpx.Client(timeout=timeout, transport=transport, follow_redirects=True)

    # ------------------------------------------------------------------ kiểm tra kết nối
    def health(self) -> dict:
        """Hỏi /health của cả hai server. Không bao giờ ném lỗi: lỗi được ghi vào kết quả.

        Trả về: {"backend": {...} | {"error": "..."}, "retrieval": {...} | {"error": "..."}}
        """
        out = {}
        for name, url in (("backend", self.backend), ("retrieval", self.retrieval)):
            if not url:
                out[name] = {"error": "chưa nhập địa chỉ"}
                continue
            try:
                r = self.http.get(f"{url}/health", timeout=10.0)
                out[name] = r.json() if r.status_code == 200 else {"error": f"HTTP {r.status_code}: {_detail(r)}"}
            except (httpx.HTTPError, ValueError) as e:
                out[name] = {"error": f"không kết nối được ({type(e).__name__})"}
        return out

    # ------------------------------------------------------------------ các bước
    def _post_backend(self, path: str, image, question: str, extra: dict | None = None) -> dict:
        """POST multipart (ảnh + câu hỏi + trường thêm) lên GPU backend, trả JSON hoặc ném LiveError."""
        name, data, mime = _image_bytes(image)
        try:
            r = self.http.post(f"{self.backend}{path}", headers=self.headers,
                               files={"image": (name, data, mime)}, data={"question": question, **(extra or {})})
        except httpx.HTTPError as e:
            raise LiveError(f"Không gọi được GPU backend {path} ({type(e).__name__}). "
                            "Notebook Kaggle còn chạy không? Địa chỉ cloudflared có đổi không?") from e
        if r.status_code == 401:
            raise LiveError("GPU backend từ chối: sai mã truy cập (token)")
        if r.status_code != 200:
            raise LiveError(f"GPU backend {path} lỗi HTTP {r.status_code}: {_detail(r)}")
        return r.json()

    def _retrieve(self, p_hypo: str, vector: list[float], rerank: bool) -> list[dict]:
        """Gọi Retrieval Service với đúng tham số đã dùng khi chạy thí nghiệm, trả danh sách đoạn văn."""
        body = {"hypothetical_document": p_hypo, "query_vector": vector, "rerank": rerank, **RETRIEVAL_PARAMS}
        try:
            r = self.http.post(f"{self.retrieval}/api/v1/retrieve", json=body)
        except httpx.HTTPError as e:
            raise LiveError(f"Không gọi được Retrieval Service ({type(e).__name__}). Đã bật uvicorn ở "
                            f"{self.retrieval} và Docker (Qdrant, PostgreSQL) chưa?") from e
        if r.status_code != 200:
            raise LiveError(f"Retrieval Service lỗi HTTP {r.status_code}: {_detail(r)}")
        return r.json()["passages"]

    def run(self, image, question: str, on_step: Callable[[str], None] | None = None) -> dict:
        """Chạy trọn một câu hỏi qua hệ thống.

        Tham số:
            image    : đường dẫn file ảnh hoặc PIL.Image
            question : câu hỏi tiếng Anh (hệ thống được thiết kế và đánh giá trên câu hỏi tiếng Anh)
            on_step  : hàm nhận thông báo tiến độ (giao diện dùng để hiện "đang làm bước nào")

        Trả về: {"hyde", "passages": {"adv1", "adv2"}, "notes", "answer", "ranked", "timings"}
            ranked : ứng viên đã xếp hạng (scoring.rank_candidates), phần tử đầu là đáp án cuối
        """
        question = (question or "").strip()
        if not question:
            raise LiveError("Chưa nhập câu hỏi")
        if image is None:
            raise LiveError("Chưa chọn ảnh")
        step = on_step or (lambda msg: None)
        timings, notes = {}, []

        step("1/3 GPU backend: Qwen 3B viết đoạn văn giả định (HyDE) + BGE-M3 tạo vector")
        t0 = time.perf_counter()
        hyde = self._post_backend("/hyde", image, question)
        timings["hyde"] = round(time.perf_counter() - t0, 2)

        step("2/3 Retrieval Service: BM25 + Qdrant + RRF (+ rerank) tìm đoạn Wikipedia")
        t0 = time.perf_counter()
        health = self.health().get("retrieval", {})
        if "error" in health:
            raise LiveError(f"Retrieval Service chưa sẵn sàng: {health['error']}")
        adv1 = self._retrieve(hyde["hypothetical_document"], hyde["query_vector"], rerank=False)
        if health.get("reranker"):
            adv2 = self._retrieve(hyde["hypothetical_document"], hyde["query_vector"], rerank=True)
        else:
            adv2 = adv1
            notes.append("Retrieval Service đang chạy KHÔNG có reranker (LOAD_RERANKER=false): adv2 dùng tạm "
                         "kết quả Hybrid chưa rerank, nên khác cấu hình đã đánh giá.")
        timings["retrieval"] = round(time.perf_counter() - t0, 2)

        step("3/3 GPU backend: Qwen 7B sinh ứng viên, chấm điểm có / không đoạn văn, chọn đáp án")
        t0 = time.perf_counter()
        contexts = {"adv1": [{"title": p["title"], "text": p["text"]} for p in adv1],
                    "adv2": [{"title": p["title"], "text": p["text"]} for p in adv2]}
        answer = self._post_backend("/answer", image, question, {"contexts": json.dumps(contexts, ensure_ascii=False)})
        timings["answer"] = round(time.perf_counter() - t0, 2)
        timings.update({f"gpu_{k}": v for k, v in answer.get("timings", {}).items()})

        hyde_view = {k: v for k, v in hyde.items() if k != "query_vector"}
        hyde_view["vector_dim"] = len(hyde.get("query_vector") or [])
        # Xếp hạng theo ĐÚNG cấu hình backend đã dùng để chọn (thường trùng settings.FINAL_*)
        cfg = answer.get("config", {})
        ranked = rank_candidates(answer.get("candidates") or [], cfg.get("source", FINAL_SOURCE),
                                 cfg.get("lam", FINAL_LAMBDA), cfg.get("agg", FINAL_AGG))
        return {"hyde": hyde_view, "passages": {"adv1": adv1, "adv2": adv2}, "notes": notes, "answer": answer,
                "ranked": ranked, "timings": timings}
