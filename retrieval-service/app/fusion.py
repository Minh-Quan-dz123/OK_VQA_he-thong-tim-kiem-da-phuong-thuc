"""
fusion.py — Hợp nhất kết quả BM25 và Dense bằng Reciprocal Rank Fusion (RRF).
=============================================================================

Vấn đề: hai nhánh cho điểm theo hai "thang đo" khác hẳn nhau
    BM25   : 0 → ∞   (ví dụ 15.2, 11.5, ...)
    Cosine : -1 → 1  (ví dụ 0.74, 0.70, ...)
Cộng thẳng hai loại điểm này giống cộng "mét" với "kilogram": vô nghĩa.

Giải pháp RRF: bỏ điểm số, chỉ dùng THỨ HẠNG. Với mỗi đoạn văn d:

                     1
    S_RRF(d) =  Σ  ───────────
               s∈S  k + r_s(d)

    S      : tập các nhánh (ở đây: {"sparse", "dense"})
    r_s(d) : thứ hạng của d trong nhánh s, bắt đầu từ 1
             (d không có trong nhánh s thì nhánh đó không cộng gì)
    k = 60 : hằng số làm "mềm". k càng lớn thì chênh lệch giữa hạng 1 và hạng 10
             càng nhỏ, nên không nhánh nào áp đảo chỉ nhờ một kết quả hạng 1.

Ví dụ (k = 60):
    Đoạn A: hạng 1 ở BM25, hạng 3 ở Dense  -> 1/61 + 1/63 = 0.03227
    Đoạn B: hạng 1 ở Dense, không có ở BM25 -> 1/61        = 0.01639
    => A đứng trên B: được CẢ HAI nhánh "bầu" thì đáng tin hơn.

Giống chấm thi có 2 giám khảo chấm theo thang điểm khác nhau: thay vì cộng điểm
thô, ta cộng "thứ hạng" mỗi giám khảo xếp. Thí sinh được cả hai cùng xếp cao thì thắng.
"""
from __future__ import annotations


def rrf(ranked_lists: dict[str, list[str]], k: int = 60, top_n: int | None = None) -> list[dict]:
    """Hợp nhất nhiều danh sách đã xếp hạng bằng RRF.

    Tham số:
        ranked_lists : {"tên nhánh": [chunk_id hạng 1, chunk_id hạng 2, ...]}
                       Nhánh rỗng hoặc không có cũng được (ví dụ chế độ chỉ BM25).
        k            : hằng số RRF (mặc định 60, giá trị trong bài báo gốc của Cormack và cộng sự, 2009)
        top_n        : chỉ giữ top_n kết quả đầu (None = giữ hết)

    Trả về: danh sách dict, xếp theo rrf_score giảm dần:
        {"chunk_id": ..., "rrf_score": ..., "ranks": {"sparse": 3, "dense": 1}}
        "ranks" ghi lại thứ hạng ở từng nhánh, rất có ích khi phân tích/viết báo cáo.

    Khi hai đoạn bằng điểm: ưu tiên đoạn có thứ hạng tốt nhất nhỏ hơn, rồi tới
    chunk_id. Nhờ vậy cùng đầu vào thì LUÔN ra cùng kết quả (tái lập được).
    """
    scores: dict[str, float] = {}
    ranks: dict[str, dict[str, int]] = {}
    for source, ids in ranked_lists.items():
        seen = set()
        # enumerate(ids, 1): thứ hạng bắt đầu từ 1, đúng như công thức
        for rank, cid in enumerate(ids, 1):
            if cid in seen:        # phòng trường hợp một nhánh trả về trùng: chỉ tính lần đầu
                continue
            seen.add(cid)
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
            ranks.setdefault(cid, {})[source] = rank

    ordered = sorted(scores, key=lambda c: (-scores[c], min(ranks[c].values()), c))
    if top_n is not None:
        ordered = ordered[:top_n]
    return [{"chunk_id": c, "rrf_score": scores[c], "ranks": ranks[c]} for c in ordered]
