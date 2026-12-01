"""
ui_render.py — Dựng các khối HTML cho giao diện (thẻ đáp án, bảng ứng viên, đoạn văn, ...).
==========================================================================================

Tách khỏi app.py để test được mà không cần bật Gradio. Mọi chữ lấy từ dữ liệu (câu hỏi, đoạn
Wikipedia, đáp án model sinh ra) đều qua html.escape: một đoạn văn có ký tự "<" không thể làm
vỡ trang hay chèn mã lạ vào trang.

Màu sắc dùng biến CSS của Gradio (var(--body-text-color), ...) nên tự đổi theo chế độ sáng / tối.
"""
from __future__ import annotations

import html

from .core.scoring import answer_counts, source_label
from .core.settings import FINAL_LAMBDA, REPORTED


def esc(text) -> str:
    """Thoát ký tự HTML của một giá trị bất kỳ."""
    return html.escape("" if text is None else str(text))


def fmt_acc(acc: float | None) -> str:
    """Điểm VQA 0..1 -> chuỗi phần trăm gọn: 1.0 -> "100", 0.6667 -> "67"."""
    return "" if acc is None else f"{100 * acc:.0f}"


def render_header() -> str:
    """Dải tiêu đề đầu trang: tên hệ thống + con số chính đã báo cáo."""
    r = REPORTED["val"]
    return f"""
<div class="okvqa-hero">
  <div>
    <div class="okvqa-kicker">Knowledge-based VQA · miền động vật · OK-VQA</div>
    <h1>Hỏi đáp về ảnh cần kiến thức ngoài</h1>
    <p>Qwen2.5-VL-7B sinh ứng viên từ ảnh, đoạn Wikipedia (HyDE + Hybrid + Rerank) giúp chọn giữa các ứng viên.</p>
  </div>
  <div class="okvqa-stats">
    <div><span>{r['base1']:.2f}</span><small>Base 1 (chỉ ảnh)</small></div>
    <div class="okvqa-arrow">&rarr;</div>
    <div class="okvqa-strong"><span>{r['final']:.2f}</span><small>Hệ thống cuối</small></div>
    <div><span>+{r['final'] - r['base1']:.2f}</span><small>KTC 95%: +{r['ci95'][0]:.2f} .. +{r['ci95'][1]:.2f}</small></div>
  </div>
</div>"""


def render_split_summary(split: str, s: dict) -> str:
    """Thẻ điểm tổng của một split (tính lại từ file) + đối chiếu với con số đã báo cáo."""
    rep = REPORTED.get(split)
    check = ""
    if rep:
        ok = abs(rep["final"] - s["final"]) < 0.01 and abs(rep["base1"] - s["base1"]) < 0.01
        check = (f'<div class="okvqa-note {"ok" if ok else "warn"}">'
                 f'{"Khớp" if ok else "KHÔNG khớp"} con số đã báo cáo ({rep["base1"]:.2f} &rarr; {rep["final"]:.2f})</div>')
    return f"""
<div class="okvqa-card">
  <div class="okvqa-card-title">{esc(split)} · {s['n']} câu</div>
  <div class="okvqa-metrics">
    <div><span>{s['base1']:.2f}</span><small>Base 1</small></div>
    <div><span>{s['final']:.2f}</span><small>Hệ thống</small></div>
    <div><span>{s['oracle']:.2f}</span><small>Trần ứng viên</small></div>
  </div>
  <div class="okvqa-sub">Đổi đáp án ở {s['changed']} câu: tốt hơn {s['better']}, tệ hơn {s['worse']},
  không đổi điểm {s['changed'] - s['better'] - s['worse']}.</div>
  {check}
</div>"""


def render_answers(record: dict) -> str:
    """Đáp án của 10 người chấm, dạng nhãn kèm số phiếu."""
    chips = "".join(f'<span class="okvqa-chip">{esc(a)} <b>{n}</b></span>' for a, n in answer_counts(record))
    return f'<div class="okvqa-gt"><small>Đáp án của 10 người chấm</small><div>{chips}</div></div>'


def render_verdict(question: str, base1: str, final: str, base1_acc: float | None = None,
                   final_acc: float | None = None) -> str:
    """Thẻ kết quả: câu hỏi, đáp án Base 1, đáp án hệ thống (kèm điểm nếu có đáp án đúng).

    Màu viền: xanh nếu hệ thống tốt hơn Base 1, đỏ nếu tệ hơn, trung tính nếu như nhau / chưa biết.
    """
    tone = ""
    if base1_acc is not None and final_acc is not None:
        tone = "better" if final_acc > base1_acc else "worse" if final_acc < base1_acc else ""
    changed = (base1 or "").strip().lower() != (final or "").strip().lower()
    b_score = f'<em>{fmt_acc(base1_acc)} điểm</em>' if base1_acc is not None else ""
    f_score = f'<em>{fmt_acc(final_acc)} điểm</em>' if final_acc is not None else ""
    tag = "đã đổi so với Base 1" if changed else "giữ đáp án Base 1"
    return f"""
<div class="okvqa-verdict {tone}">
  <div class="okvqa-q">{esc(question)}</div>
  <div class="okvqa-ans">
    <div><small>Base 1 (chỉ nhìn ảnh)</small><span class="muted">{esc(base1)}</span>{b_score}</div>
    <div><small>Hệ thống cuối · {tag}</small><span>{esc(final)}</span>{f_score}</div>
  </div>
</div>"""


def render_candidates(ranked: list[dict], show_acc: bool = True) -> str:
    """Bảng ứng viên đã xếp hạng: nguồn, log-xác-suất không / có đoạn văn, độ đẩy, điểm cuối.

    Thanh ngang ở cột "Điểm cuối" cho thấy khoảng cách giữa các ứng viên (dài hơn = tốt hơn).
    """
    if not ranked:
        return '<div class="okvqa-empty">Không có ứng viên</div>'
    lo = min(r["score"] for r in ranked)
    hi = max(r["score"] for r in ranked)
    span = (hi - lo) or 1.0
    head = ("<tr><th>#</th><th>Ứng viên</th><th>Nguồn</th><th title='log P(đáp án | ảnh, câu hỏi)'>Không đoạn văn</th>"
            "<th title='log P(đáp án | ảnh, đoạn văn, câu hỏi)'>Có đoạn văn</th><th title='Có − Không'>Đoạn văn đẩy</th>"
            f"<th>Điểm cuối</th>{'<th>VQA</th>' if show_acc else ''}</tr>")
    body = []
    for i, r in enumerate(ranked, 1):
        width = 8 + 92 * (r["score"] - lo) / span
        delta_cls = "pos" if r["delta"] > 0.05 else "neg" if r["delta"] < -0.05 else ""
        acc = ""
        if show_acc:
            a = r.get("acc")
            acc = f'<td class="num {"good" if a and a > 0 else ""}">{fmt_acc(a)}</td>'
        src = ", ".join(source_label(s) for s in r["sources"])
        body.append(
            f'<tr class="{"chosen" if r["chosen"] else ""}"><td class="num">{i}</td>'
            f'<td class="ans">{esc(r["answer"])}{" <span class=pick>chọn</span>" if r["chosen"] else ""}</td>'
            f'<td class="src">{esc(src)}</td><td class="num">{r["noctx"]:.2f}</td><td class="num">{r["ctx"]:.2f}</td>'
            f'<td class="num {delta_cls}">{r["delta"]:+.2f}</td>'
            f'<td class="bar"><div class="cell"><span>{r["score"]:.2f}</span>'
            f'<div class="track"><div style="width:{width:.0f}%"></div></div></div></td>{acc}</tr>')
    note = (f"Điểm cuối = Không đoạn văn + {FINAL_LAMBDA} × Đoạn văn đẩy. Log-xác-suất càng gần 0, model càng tin. "
            "Cột VQA: điểm của ứng viên nếu được chọn (100 = ít nhất 3 người chấm trả lời như vậy).")
    if not show_acc:
        note = note.split(" Cột VQA")[0]
    return f'<table class="okvqa-table">{head}{"".join(body)}</table><div class="okvqa-sub">{esc(note)}</div>'


def render_passages(passages: list[dict], limit: int = 5, top_note: bool = True) -> str:
    """Danh sách đoạn Wikipedia; đoạn top-1 (đoạn duy nhất đưa vào prompt chấm điểm) được làm nổi."""
    if not passages:
        return '<div class="okvqa-empty">Không có đoạn văn cho câu này</div>'
    items = []
    for i, p in enumerate(passages[:limit], 1):
        score = p.get("score")
        meta = f'<small>#{i}{f" · điểm {score:.3f}" if isinstance(score, (int, float)) else ""}</small>'
        flag = ' <span class="pick">dùng để chấm</span>' if (i == 1 and top_note) else ""
        items.append(f'<div class="okvqa-passage {"top" if i == 1 else ""}"><div class="t">{esc(p.get("title"))}'
                     f'{flag} {meta}</div><div class="x">{esc(p.get("text"))}</div></div>')
    return "".join(items)


def render_text_block(title: str, text: str) -> str:
    """Khối chữ đơn giản (dùng cho đoạn văn giả định P_hypo)."""
    if not text:
        return '<div class="okvqa-empty">Không có dữ liệu</div>'
    return f'<div class="okvqa-passage"><div class="t">{esc(title)}</div><div class="x">{esc(text)}</div></div>'


def render_status(health: dict) -> str:
    """Trạng thái kết nối 2 server (kết quả LiveClient.health())."""
    rows = []
    names = {"backend": "GPU backend (Kaggle)", "retrieval": "Retrieval Service (laptop)"}
    for key, label in names.items():
        h = health.get(key, {})
        if "error" in h:
            rows.append(f'<div class="okvqa-note warn"><b>{label}</b>: {esc(h["error"])}</div>')
            continue
        if key == "backend":
            detail = f'model {esc(h.get("vlm_model", "?"))}' + (" (MODEL GIẢ)" if h.get("mock") else "")
            detail += " · đang bận" if h.get("busy") else " · rảnh"
        else:
            rr = h.get("reranker")
            detail = (f'{h.get("lucene_docs", "?")} đoạn Lucene · {h.get("qdrant_points", "?")} vector Qdrant · '
                      + ("có reranker" if rr else "KHÔNG có reranker (adv2 sẽ thiếu rerank)"))
        rows.append(f'<div class="okvqa-note ok"><b>{label}</b>: sẵn sàng · {detail}</div>')
    return "".join(rows)


def render_timings(timings: dict) -> str:
    """Thời gian từng bước (giây) của một lần chạy thật."""
    labels = {"hyde": "HyDE", "retrieval": "Truy hồi", "answer": "Trả lời (tổng)", "gpu_base1": "Base 1",
              "gpu_beams": "Beam search", "gpu_anchors": "Prompt neo", "gpu_scoring": "Chấm ứng viên"}
    parts = [f"{labels.get(k, k)} {v:.1f}s" for k, v in timings.items() if isinstance(v, (int, float))]
    return f'<div class="okvqa-sub">{esc(" · ".join(parts))}</div>'


CSS = """
.okvqa-hero{display:flex;justify-content:space-between;align-items:center;gap:24px;flex-wrap:wrap;
  padding:20px 24px;border-radius:14px;border:1px solid var(--border-color-primary);
  background:linear-gradient(120deg,rgba(16,120,90,.10),rgba(16,120,90,0) 60%),var(--background-fill-secondary)}
.okvqa-hero h1{margin:4px 0 6px;font-size:26px;line-height:1.2}
.okvqa-hero p{margin:0;opacity:.8;max-width:620px}
.okvqa-kicker{font-size:12px;letter-spacing:.08em;text-transform:uppercase;opacity:.65}
.okvqa-stats{display:flex;align-items:center;gap:18px}
.okvqa-stats div{display:flex;flex-direction:column;align-items:center}
.okvqa-stats span{font-size:24px;font-weight:650;font-variant-numeric:tabular-nums}
.okvqa-stats small{font-size:11px;opacity:.7}
.okvqa-stats .okvqa-strong span{color:#0f8a63}
.okvqa-arrow{font-size:20px;opacity:.5}
.okvqa-card,.okvqa-verdict{border:1px solid var(--border-color-primary);border-radius:12px;padding:14px 16px;
  background:var(--background-fill-primary)}
.okvqa-card-title{font-weight:600;margin-bottom:8px;text-transform:uppercase;font-size:12px;letter-spacing:.06em;opacity:.7}
.okvqa-metrics{display:flex;gap:18px}
.okvqa-metrics div{display:flex;flex-direction:column}
.okvqa-metrics span{font-size:22px;font-weight:650;font-variant-numeric:tabular-nums}
.okvqa-metrics small{font-size:11px;opacity:.7}
.okvqa-sub{font-size:12.5px;opacity:.75;margin-top:8px;line-height:1.45}
.okvqa-note{font-size:13px;padding:7px 10px;border-radius:8px;margin-top:8px}
.okvqa-note.ok{background:rgba(15,138,99,.12)}
.okvqa-note.warn{background:rgba(214,120,20,.15)}
.okvqa-verdict{border-left:5px solid var(--border-color-primary)}
.okvqa-verdict.better{border-left-color:#0f8a63}
.okvqa-verdict.worse{border-left-color:#c8463d}
.okvqa-q{font-size:18px;font-weight:600;margin-bottom:10px}
.okvqa-ans{display:flex;gap:28px;flex-wrap:wrap}
.okvqa-ans div{display:flex;flex-direction:column;min-width:160px}
.okvqa-ans small{font-size:11px;opacity:.65;text-transform:uppercase;letter-spacing:.05em}
.okvqa-ans span{font-size:22px;font-weight:650}
.okvqa-ans span.muted{opacity:.6;font-weight:500}
.okvqa-ans em{font-style:normal;font-size:12px;opacity:.75}
.okvqa-gt{margin-top:10px}
.okvqa-gt small{font-size:11px;opacity:.65;text-transform:uppercase;letter-spacing:.05em}
.okvqa-chip{display:inline-block;margin:4px 6px 0 0;padding:3px 9px;border-radius:999px;font-size:13px;
  border:1px solid var(--border-color-primary);background:var(--background-fill-secondary)}
.okvqa-chip b{margin-left:4px;opacity:.6;font-weight:600}
.okvqa-table{width:100%;border-collapse:collapse;font-size:13.5px}
.okvqa-table th{font-size:11px;text-transform:uppercase;letter-spacing:.04em;opacity:.65;text-align:left;
  padding:6px 8px;border-bottom:1px solid var(--border-color-primary);font-weight:600}
.okvqa-table td{padding:7px 8px;border-bottom:1px solid var(--border-color-primary)}
.okvqa-table tr.chosen td{background:rgba(15,138,99,.10)}
.okvqa-table td.num{font-variant-numeric:tabular-nums;text-align:right;white-space:nowrap}
.okvqa-table td.ans{font-weight:600}
.okvqa-table td.src{font-size:12px;opacity:.75}
.okvqa-table td.pos{color:#0f8a63}
.okvqa-table td.neg{color:#c8463d}
.okvqa-table td.good{color:#0f8a63;font-weight:650}
.okvqa-table td.bar{min-width:150px}
.okvqa-table td.bar .cell{display:flex;align-items:center;gap:8px}
.okvqa-table td.bar span{width:46px;text-align:right;font-variant-numeric:tabular-nums;font-size:12.5px}
.okvqa-table td.bar .track{flex:1;height:10px;border-radius:5px;background:var(--background-fill-secondary)}
.okvqa-table td.bar .track div{height:10px;border-radius:5px;background:#0f8a63;opacity:.55}
.okvqa-table tr.chosen td.bar .track div{opacity:1}
.okvqa-table th,.okvqa-table td{border-left:none!important;border-right:none!important;border-top:none!important}
.okvqa-table{border:none!important}
.pick{font-size:10.5px;font-weight:600;padding:1px 6px;border-radius:999px;background:#0f8a63;color:#fff;
  margin-left:6px;vertical-align:middle;text-transform:uppercase;letter-spacing:.04em}
.okvqa-passage{padding:10px 12px;border-radius:10px;border:1px solid var(--border-color-primary);margin-bottom:8px}
.okvqa-passage.top{border-color:#0f8a63}
.okvqa-passage .t{font-weight:600;margin-bottom:4px}
.okvqa-passage .t small{opacity:.6;font-weight:400;margin-left:6px}
.okvqa-passage .x{font-size:13px;line-height:1.5;opacity:.85}
.okvqa-empty{opacity:.6;font-size:13px;padding:8px 0}
"""
