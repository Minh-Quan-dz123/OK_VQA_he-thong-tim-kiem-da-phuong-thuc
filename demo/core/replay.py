"""
replay.py — Chế độ XEM LẠI: duyệt kết quả có sẵn của hệ thống cuối trên dev100 + val (887 câu).
================================================================================================

Không cần GPU, không cần server nào: chỉ đọc các file đã có trên laptop.

    data/processed/eval/okvqa_animals_<split>.jsonl          câu hỏi + 10 đáp án của người + ảnh
    data/kaggle/stage12b_output/candidates_rescored_<split>  ứng viên + log-xác-suất (chặng 12b)
    data/processed/contexts/contexts_adv2_<split>.jsonl      đoạn văn đã truy hồi (không bắt buộc)
    data/kaggle/hyde_output/hyde_<split>.jsonl               đoạn văn giả định P_hypo (không bắt buộc)

Thiếu file bắt buộc của một split thì bỏ qua split đó và ghi lý do vào `missing`, app vẫn chạy
với split còn lại. Thiếu file không bắt buộc thì phần tương ứng trên giao diện để trống.

Giống xem lại băng ghi hình trận đấu: mọi pha bóng đã diễn ra, ta chỉ tua tới đoạn muốn xem và
đọc bình luận (ứng viên nào được bao nhiêu điểm, đoạn văn kéo lên hay kéo xuống).
"""
from __future__ import annotations

import json
from pathlib import Path

from .scoring import question_accuracy, rank_candidates
from .settings import FINAL_SOURCE, SPLITS, data_paths

# Bộ lọc câu hỏi trên giao diện: tên hiển thị -> hàm kiểm tra một "tóm tắt câu" (xem _summarize)
FILTERS = {
    "Tất cả": lambda s: True,
    "Hệ thống đổi đáp án so với Base 1": lambda s: s["changed"],
    "Đổi và TỐT hơn Base 1": lambda s: s["final_acc"] > s["base1_acc"],
    "Đổi và TỆ hơn Base 1": lambda s: s["final_acc"] < s["base1_acc"],
    "Hệ thống trả lời sai (0 điểm)": lambda s: s["final_acc"] == 0,
    "Có ứng viên đúng nhưng chọn sai": lambda s: s["final_acc"] < s["oracle_acc"],
}


def read_jsonl(path: Path) -> list[dict]:
    """Đọc file JSONL (mỗi dòng một JSON), bỏ qua dòng trống."""
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _norm(text: str) -> str:
    """Chuẩn hóa nhẹ để so 2 đáp án: bỏ khoảng trắng thừa, chữ thường."""
    return " ".join((text or "").lower().split())


class ReplayStore:
    """Nạp kết quả có sẵn của mọi split một lần, rồi trả lời truy vấn của giao diện."""

    def __init__(self, paths: dict[str, Path] | None = None, source: str = FINAL_SOURCE):
        """Đọc file của từng split; split thiếu file bắt buộc được ghi vào self.missing.

        Tham số:
            paths  : các thư mục dữ liệu (mặc định settings.data_paths(), đổi được bằng biến môi trường)
            source : nguồn đoạn văn dùng để chấm và hiển thị (mặc định adv2 như hệ thống cuối)
        """
        self.paths = paths or data_paths()
        self.source = source
        self.records: dict[str, dict[int, dict]] = {}      # split -> question_id -> câu hỏi
        self.rows: dict[str, dict[int, dict]] = {}         # split -> question_id -> ứng viên
        self.contexts: dict[str, dict[int, list]] = {}     # split -> question_id -> đoạn văn
        self.hyde: dict[str, dict[int, str]] = {}          # split -> question_id -> P_hypo
        self.order: dict[str, list[int]] = {}              # thứ tự câu hỏi như trong file eval
        self.summaries: dict[str, dict[int, dict]] = {}    # split -> question_id -> tóm tắt (để lọc)
        self.missing: list[str] = []
        for split in SPLITS:
            self._load_split(split)

    # ------------------------------------------------------------------ nạp dữ liệu
    def _load_split(self, split: str) -> None:
        """Nạp một split. File bắt buộc: eval + candidates. Không đủ thì bỏ qua split này."""
        p = self.paths
        eval_path = p["eval"] / f"okvqa_animals_{split}.jsonl"
        cand_path = p["candidates"] / f"candidates_rescored_{split}.jsonl"
        for need in (eval_path, cand_path):
            if not need.exists():
                self.missing.append(f"[{split}] thiếu {need}")
                return
        records = read_jsonl(eval_path)
        rows = {r["question_id"]: r for r in read_jsonl(cand_path)}
        # Chỉ giữ câu có cả câu hỏi lẫn ứng viên (file tải về thiếu dòng thì báo ra)
        order = [r["question_id"] for r in records if r["question_id"] in rows]
        if len(order) < len(records):
            self.missing.append(f"[{split}] {len(records) - len(order)} câu không có ứng viên trong {cand_path.name}")
        self.records[split] = {r["question_id"]: r for r in records}
        self.rows[split] = rows
        self.order[split] = order

        ctx_path = p["contexts"] / f"contexts_{self.source}_{split}.jsonl"
        self.contexts[split] = ({r["question_id"]: r["contexts"] for r in read_jsonl(ctx_path)}
                                if ctx_path.exists() else {})
        hyde_path = p["hyde"] / f"hyde_{split}.jsonl"
        self.hyde[split] = ({r["question_id"]: r.get("hypothetical_document", "") for r in read_jsonl(hyde_path)}
                            if hyde_path.exists() else {})
        self.summaries[split] = {qid: self._summarize(split, qid) for qid in order}

    def _summarize(self, split: str, qid: int) -> dict:
        """Tóm tắt một câu để lọc và tính điểm tổng: đáp án Base 1 / hệ thống và điểm của chúng.

        oracle_acc: điểm của ứng viên TỐT NHẤT (trần của cách làm "chọn trong ứng viên").
        """
        rec, row = self.records[split][qid], self.rows[split][qid]
        ranked = rank_candidates(row.get("candidates") or [], self.source)
        final = ranked[0]["answer"] if ranked else row["base1"]
        cand_accs = [question_accuracy(c["answer"], rec) for c in ranked] or [question_accuracy(row["base1"], rec)]
        return {"base1": row["base1"], "final": final,
                "base1_acc": question_accuracy(row["base1"], rec), "final_acc": question_accuracy(final, rec),
                "oracle_acc": max(cand_accs), "changed": _norm(final) != _norm(row["base1"])}

    # ------------------------------------------------------------------ truy vấn
    def available_splits(self) -> list[str]:
        """Các split đã nạp được (theo thứ tự val trước, dev100 sau)."""
        return [s for s in SPLITS if s in self.order]

    def split_summary(self, split: str) -> dict:
        """Điểm tổng của một split, tính lại từ file (để đối chiếu với con số trong báo cáo).

        Trả về: n, base1, final, oracle (đều là % VQA Accuracy), changed / better / worse (số câu).
        """
        s = list(self.summaries[split].values())
        n = len(s)

        def pct(key: str) -> float:
            return round(100 * sum(x[key] for x in s) / n, 2) if n else 0.0

        changed = [x for x in s if x["changed"]]
        return {"n": n, "base1": pct("base1_acc"), "final": pct("final_acc"), "oracle": pct("oracle_acc"),
                "changed": len(changed), "better": sum(x["final_acc"] > x["base1_acc"] for x in changed),
                "worse": sum(x["final_acc"] < x["base1_acc"] for x in changed)}

    def find(self, split: str, filter_name: str = "Tất cả", text: str = "") -> list[int]:
        """Danh sách question_id thỏa bộ lọc và chứa đoạn chữ `text` (trong câu hỏi hoặc đáp án)."""
        keep = FILTERS.get(filter_name, FILTERS["Tất cả"])
        text = _norm(text)
        out = []
        for qid in self.order.get(split, []):
            s = self.summaries[split][qid]
            if not keep(s):
                continue
            if text:
                rec = self.records[split][qid]
                hay = " ".join([rec["question"], *rec["answers"], s["base1"], s["final"]]).lower()
                if text not in hay:
                    continue
            out.append(qid)
        return out

    def image_path(self, split: str, qid: int) -> Path | None:
        """Đường dẫn ảnh trên laptop: images_root / image_path của câu. Không có file thì trả None."""
        rec = self.records[split][qid]
        rel = rec.get("image_path") or rec.get("image_file", "")
        path = Path(rel) if Path(rel).is_absolute() else self.paths["images_root"] / rel
        return path if path.exists() else None

    def view(self, split: str, qid: int) -> dict:
        """Mọi thứ giao diện cần để hiển thị MỘT câu.

        Trả về:
            record     : câu hỏi gốc (question, answers, image_path, ...)
            image      : đường dẫn ảnh hoặc None
            ranked     : ứng viên đã xếp hạng (scoring.rank_candidates), kèm "acc" của từng ứng viên
            summary    : base1 / final / điểm của chúng / changed
            contexts   : đoạn văn của nguồn đang dùng (có thể rỗng)
            p_hypo     : đoạn văn giả định HyDE (có thể rỗng)
            beams      : 5 đáp án beam search gốc
        """
        rec, row = self.records[split][qid], self.rows[split][qid]
        ranked = rank_candidates(row.get("candidates") or [], self.source)
        for c in ranked:
            c["acc"] = question_accuracy(c["answer"], rec)
        return {"record": rec, "image": self.image_path(split, qid), "ranked": ranked,
                "summary": self.summaries[split][qid], "contexts": self.contexts[split].get(qid, []),
                "p_hypo": self.hyde[split].get(qid, ""), "beams": row.get("beams", [])}
