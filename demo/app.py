"""
app.py — Giao diện Gradio của hệ thống OK-VQA (miền động vật).
=============================================================

Ba thẻ (tab):
    1. Xem lại kết quả : duyệt 887 câu dev100 + val đã chạy; không cần GPU hay server nào
    2. Chạy thật       : tải ảnh + gõ câu hỏi mới; cần GPU backend (Kaggle) + Retrieval Service
    3. Cách hoạt động  : sơ đồ hệ thống và công thức chọn đáp án

Chạy (ở thư mục gốc repo):
    pip install -r demo/requirements.txt
    python demo/app.py                    # mở http://127.0.0.1:7860
    python demo/app.py --port 7861 --share   # thêm đường link công khai tạm thời của Gradio

Địa chỉ server cho chế độ chạy thật lấy từ biến môi trường (hoặc gõ thẳng trên giao diện):
    DEMO_BACKEND_URL   địa chỉ cloudflared notebook Kaggle in ra
    DEMO_BACKEND_TOKEN mã truy cập notebook in ra
    DEMO_RETRIEVAL_URL mặc định http://127.0.0.1:8002
"""
from __future__ import annotations

import argparse
import os
import random
import sys
from pathlib import Path

import gradio as gr
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from demo.core.live import LiveClient, LiveError  # noqa: E402
from demo.core.replay import FILTERS, ReplayStore  # noqa: E402
from demo.core.settings import FINAL_LAMBDA  # noqa: E402
from demo.ui_render import (CSS, esc, render_answers, render_candidates, render_header, render_passages,  # noqa: E402
                            render_split_summary, render_status, render_text_block, render_timings,
                            render_verdict)

HOW_IT_WORKS = f"""
### Hệ thống chạy thế nào với một câu hỏi

| Bước | Thành phần | Làm gì | Chạy ở đâu |
|---|---|---|---|
| 1 | **HyDE** (Qwen2.5-VL-3B + BGE-M3) | Nhìn ảnh, viết một đoạn "giống Wikipedia" trả lời câu hỏi (P_hypo), đổi thành vector 1024 chiều | GPU Kaggle |
| 2 | **Truy hồi lai** (BM25 + Qdrant + RRF + Rerank) | Dùng P_hypo tìm đoạn Wikipedia thật liên quan nhất | Laptop |
| 3 | **Sinh ứng viên** (Qwen2.5-VL-7B) | Đáp án Base 1 + 5 đáp án beam search (chỉ nhìn ảnh) + đáp án "prompt neo" (có đoạn văn) | GPU Kaggle |
| 4 | **Chấm ứng viên** | Đo log-xác-suất mỗi ứng viên khi KHÔNG và CÓ đoạn văn top-1 (không phân biệt hoa thường) | GPU Kaggle |
| 5 | **Chọn** | Ứng viên có điểm cuối cao nhất | Laptop |

### Công thức chọn

$$\\text{{điểm}}(c) = \\underbrace{{\\log P(c \\mid \\text{{ảnh}}, q)}}_{{\\text{{không đoạn văn}}}} + \\lambda \\cdot \\Big(\\underbrace{{\\log P(c \\mid \\text{{ảnh}}, \\text{{đoạn văn}}, q)}}_{{\\text{{có đoạn văn}}}} - \\log P(c \\mid \\text{{ảnh}}, q)\\Big), \\quad \\lambda = {FINAL_LAMBDA}$$

Giống một giám khảo: điểm chính là độ tự tin của model khi chỉ nhìn ảnh; đoạn văn chỉ được "cộng / trừ"
một phần nhỏ để phá thế phân vân giữa các ứng viên. Vì sao không để model đọc đoạn văn rồi tự trả lời
(cách cũ)? Khi đó model hay chép chữ trong đoạn văn hoặc từ chối trả lời, điểm tụt từ 64.90 xuống 44.78.

### Kết quả (val, 787 câu, VQA Accuracy)

| Hệ thống | Điểm |
|---|---|
| Base 1: Qwen 7B chỉ nhìn ảnh | 64.90 |
| Đọc đoạn văn rồi tự trả lời (adv1) | 44.78 |
| Prompt neo + hậu xử lý (chặng 11) | 64.04 |
| **Sinh ứng viên + kiểm chứng (hệ thống cuối)** | **67.09** (+2.19, KTC 95%: +0.66 .. +3.58) |
| Trần: luôn chọn được ứng viên tốt nhất | 86.12 |

λ và cách gộp (tổng log-xác-suất) được chọn bằng kiểm định chéo 5 phần trên val + dev100, nên mỗi câu val
được trả lời bằng tham số chọn KHÔNG nhìn thấy câu đó.
"""


def load_image(path: Path | None) -> Image.Image | None:
    """Mở ảnh để hiển thị; không có file thì trả None (giao diện để trống ô ảnh)."""
    if path is None:
        return None
    try:
        return Image.open(path).convert("RGB")
    except OSError:
        return None


def build_app(store: ReplayStore) -> gr.Blocks:
    """Dựng toàn bộ giao diện quanh kho kết quả có sẵn `store`."""
    splits = store.available_splits()

    def choices(split: str, filt: str, text: str) -> list[tuple[str, int]]:
        """Danh sách (nhãn, question_id) cho ô chọn câu hỏi, theo bộ lọc hiện tại."""
        if split not in splits:
            return []
        recs = store.records[split]
        return [(f"#{qid} · {recs[qid]['question']}", qid) for qid in store.find(split, filt, text)]

    def show(split: str, qid):
        """Toàn bộ khối hiển thị của một câu ở thẻ Xem lại."""
        if split not in splits or qid is None:
            empty = '<div class="okvqa-empty">Không có câu nào khớp bộ lọc</div>'
            return None, empty, "", empty, empty, empty
        v = store.view(split, int(qid))
        s, rec = v["summary"], v["record"]
        verdict = render_verdict(rec["question"], s["base1"], s["final"], s["base1_acc"], s["final_acc"])
        return (load_image(v["image"]), verdict, render_answers(rec), render_candidates(v["ranked"]),
                render_passages(v["contexts"]),
                render_text_block("Đoạn văn giả định do HyDE viết (dùng để truy hồi)", v["p_hypo"]))

    def refresh(split: str, filt: str, text: str):
        """Đổi split / bộ lọc / từ khóa: cập nhật thẻ điểm tổng, danh sách câu, và hiện câu đầu tiên."""
        ch = choices(split, filt, text)
        first = ch[0][1] if ch else None
        summary = render_split_summary(split, store.split_summary(split)) if split in splits else ""
        count = f'<div class="okvqa-sub">{len(ch)} câu khớp bộ lọc</div>'
        return (summary + count, gr.update(choices=ch, value=first), *show(split, first))

    def step(split: str, filt: str, text: str, qid, delta: int):
        """Nút Trước / Sau: chuyển sang câu kế bên trong danh sách đang lọc (vòng tròn)."""
        ids = [c[1] for c in choices(split, filt, text)]
        if not ids:
            return gr.update()
        i = ids.index(qid) if qid in ids else -1
        return gr.update(value=ids[(i + delta) % len(ids)])

    def pick_random(split: str, filt: str, text: str):
        """Nút Ngẫu nhiên: chọn một câu bất kỳ trong danh sách đang lọc."""
        ids = [c[1] for c in choices(split, filt, text)]
        return gr.update(value=random.choice(ids)) if ids else gr.update()

    def to_live(split: str, qid):
        """Chép ảnh + câu hỏi của câu đang xem sang thẻ Chạy thật (để so chạy thật với kết quả có sẵn)."""
        if split not in splits or qid is None:
            return gr.update(), gr.update(), gr.Tabs(selected="live")
        v = store.view(split, int(qid))
        return load_image(v["image"]), v["record"]["question"], gr.Tabs(selected="live")

    def check(backend_url: str, token: str, retrieval_url: str) -> str:
        """Nút Kiểm tra kết nối."""
        return render_status(LiveClient(backend_url, retrieval_url, token).health())

    def run_live(image, question: str, backend_url: str, token: str, retrieval_url: str):
        """Chạy thật một câu hỏi. Là generator: mỗi lần yield cập nhật giao diện theo tiến độ."""
        blank = '<div class="okvqa-empty">Chưa có kết quả</div>'
        if not backend_url:
            yield ('<div class="okvqa-note warn">Chưa nhập địa chỉ GPU backend (mở mục "Kết nối" bên trên)</div>',
                   blank, blank, blank, blank, blank, "")
            return
        client = LiveClient(backend_url, retrieval_url, token)
        log: list[str] = []
        try:
            # Chạy từng bước trong một generator con để giao diện thấy tiến độ ngay khi mỗi bước bắt đầu
            import queue
            import threading

            q: queue.Queue = queue.Queue()
            box: dict = {}

            def work():
                try:
                    box["res"] = client.run(image, question, on_step=q.put)
                except LiveError as e:
                    box["err"] = str(e)
                except Exception as e:   # lỗi bất ngờ: vẫn hiện lên giao diện thay vì treo
                    box["err"] = f"Lỗi không mong đợi: {type(e).__name__}: {e}"
                q.put(None)

            threading.Thread(target=work, daemon=True).start()
            while True:
                msg = q.get()
                if msg is None:
                    break
                log.append(msg)
                status = "".join(f'<div class="okvqa-note ok">{esc(m)}</div>' for m in log)
                yield status + '<div class="okvqa-sub">Đang chạy ...</div>', blank, blank, blank, blank, blank, ""
            if "err" in box:
                yield (f'<div class="okvqa-note warn">{esc(box["err"])}</div>', blank, blank, blank, blank, blank, "")
                return
            res = box["res"]
            ans = res["answer"]
            notes = "".join(f'<div class="okvqa-note warn">{esc(n)}</div>' for n in res["notes"])
            status = "".join(f'<div class="okvqa-note ok">{esc(m)}</div>' for m in log)
            status += '<div class="okvqa-note ok"><b>Xong</b></div>' + notes
            yield (status, render_verdict(question, ans["base1"], ans["chosen"]),
                   render_candidates(res["ranked"], show_acc=False),
                   render_passages(res["passages"]["adv2"]),
                   render_passages(res["passages"]["adv1"], top_note=False),
                   render_text_block("Đoạn văn giả định do HyDE viết (dùng để truy hồi)",
                                     res["hyde"].get("hypothetical_document", "")),
                   render_timings(res["timings"]))
        finally:
            client.http.close()

    first_split = splits[0] if splits else None
    with gr.Blocks(title="OK-VQA Động vật") as demo:
        gr.HTML(render_header())
        if store.missing:
            gr.HTML("".join(f'<div class="okvqa-note warn">{esc(m)}</div>' for m in store.missing))
        with gr.Tabs() as tabs:
            # ------------------------------------------------------------ Tab 1: xem lại
            with gr.Tab("Xem lại kết quả", id="replay"):
                with gr.Row():
                    with gr.Column(scale=4, min_width=300):
                        split = gr.Radio(splits, value=first_split, label="Tập dữ liệu")
                        filt = gr.Dropdown(list(FILTERS), value="Tất cả", label="Lọc câu hỏi")
                        text = gr.Textbox(label="Tìm theo từ khóa", placeholder="ví dụ: elephant, breed, bird")
                        qid = gr.Dropdown([], label="Câu hỏi", interactive=True)
                        with gr.Row():
                            prev_b = gr.Button("Trước", size="sm")
                            next_b = gr.Button("Sau", size="sm")
                            rand_b = gr.Button("Ngẫu nhiên", size="sm")
                        summary = gr.HTML()
                        live_b = gr.Button("Chạy thật câu này", variant="secondary")
                    with gr.Column(scale=8):
                        with gr.Row():
                            img = gr.Image(label="Ảnh", type="pil", interactive=False, height=320, scale=5)
                            with gr.Column(scale=6):
                                verdict = gr.HTML()
                                gt = gr.HTML()
                        cands = gr.HTML()
                        with gr.Accordion("Đoạn Wikipedia truy hồi được (adv2: HyDE + Hybrid + Rerank)", open=False):
                            passages = gr.HTML()
                        with gr.Accordion("Đoạn văn giả định HyDE", open=False):
                            phypo = gr.HTML()
                outs = [img, verdict, gt, cands, passages, phypo]
                for comp in (split, filt):
                    comp.change(refresh, [split, filt, text], [summary, qid, *outs])
                text.submit(refresh, [split, filt, text], [summary, qid, *outs])
                qid.change(show, [split, qid], outs)
                prev_b.click(lambda *a: step(*a, -1), [split, filt, text, qid], qid)
                next_b.click(lambda *a: step(*a, 1), [split, filt, text, qid], qid)
                rand_b.click(pick_random, [split, filt, text], qid)

            # ------------------------------------------------------------ Tab 2: chạy thật
            with gr.Tab("Chạy thật", id="live"):
                with gr.Accordion("Kết nối", open=not os.getenv("DEMO_BACKEND_URL")):
                    gr.HTML('<div class="okvqa-sub">Cần 2 server: GPU backend chạy bằng notebook Kaggle '
                            '(demo/kaggle/okvqa_demo_backend.ipynb, in ra địa chỉ + mã truy cập) và Retrieval '
                            'Service trên laptop (uvicorn, cổng 8002). Xem demo/README.md.</div>')
                    with gr.Row():
                        backend_url = gr.Textbox(os.getenv("DEMO_BACKEND_URL", ""), label="Địa chỉ GPU backend",
                                                 placeholder="https://xxxx.trycloudflare.com")
                        token = gr.Textbox(os.getenv("DEMO_BACKEND_TOKEN", ""), label="Mã truy cập", type="password")
                        retrieval_url = gr.Textbox(os.getenv("DEMO_RETRIEVAL_URL", "http://127.0.0.1:8002"),
                                                   label="Địa chỉ Retrieval Service")
                    check_b = gr.Button("Kiểm tra kết nối", size="sm")
                    conn = gr.HTML()
                with gr.Row():
                    with gr.Column(scale=4, min_width=300):
                        live_img = gr.Image(label="Ảnh", type="pil", height=320)
                        live_q = gr.Textbox(label="Câu hỏi (tiếng Anh)", placeholder="What is this animal known for?")
                        run_b = gr.Button("Trả lời", variant="primary")
                        live_status = gr.HTML()
                    with gr.Column(scale=8):
                        live_verdict = gr.HTML()
                        live_cands = gr.HTML()
                        live_time = gr.HTML()
                        with gr.Accordion("Đoạn Wikipedia adv2 (Hybrid + Rerank): dùng để chấm và làm prompt neo",
                                          open=True):
                            live_p2 = gr.HTML()
                        with gr.Accordion("Đoạn Wikipedia adv1 (Hybrid, chưa rerank): dùng cho prompt neo adv1",
                                          open=False):
                            live_p1 = gr.HTML()
                        with gr.Accordion("Đoạn văn giả định HyDE", open=False):
                            live_h = gr.HTML()
                check_b.click(check, [backend_url, token, retrieval_url], conn)
                run_evt = [live_img, live_q, backend_url, token, retrieval_url]
                live_outs = [live_status, live_verdict, live_cands, live_p2, live_p1, live_h, live_time]
                run_b.click(run_live, run_evt, live_outs)
                live_q.submit(run_live, run_evt, live_outs)
                live_b.click(to_live, [split, qid], [live_img, live_q, tabs])

            # ------------------------------------------------------------ Tab 3: giải thích
            with gr.Tab("Cách hoạt động", id="how"):
                gr.Markdown(HOW_IT_WORKS, latex_delimiters=[{"left": "$$", "right": "$$", "display": True}])

        demo.load(refresh, [split, filt, text], [summary, qid, *outs])
    return demo


def main() -> None:
    """Đọc tham số dòng lệnh, nạp dữ liệu, bật giao diện."""
    ap = argparse.ArgumentParser(description="Giao diện demo OK-VQA")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--share", action="store_true", help="tạo đường link công khai tạm thời (gradio.live)")
    args = ap.parse_args()
    store = ReplayStore()
    print(f"Đã nạp: {', '.join(f'{s} ({len(store.order[s])} câu)' for s in store.available_splits()) or 'không có split nào'}")
    for m in store.missing:
        print("Lưu ý:", m)
    theme = gr.themes.Soft(primary_hue="emerald", neutral_hue="slate",
                           font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"])
    build_app(store).queue().launch(
        server_name=args.host, server_port=args.port, share=args.share, theme=theme, css=CSS)


if __name__ == "__main__":
    main()
