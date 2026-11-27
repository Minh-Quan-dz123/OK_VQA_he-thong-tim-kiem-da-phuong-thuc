"""
Chặng 2 — Thu thập bài Wikipedia về ĐỘNG VẬT.

Gồm 2 lệnh con, chạy lần lượt (đứng ở thư mục gốc repo):

  1) Lập danh sách tiêu đề bài (KHÔNG tải nội dung):
       python data-indexing/src/collect_wikipedia.py seeds
     -> data/processed/seed_titles.tsv   (title <TAB> nguồn)
     Mở file này xem, xoá dòng không liên quan nếu muốn.

  2) Tải nội dung các bài trong danh sách:
       python data-indexing/src/collect_wikipedia.py fetch
     -> data/raw/wiki_animals.jsonl
     Chạy lại được: bài đã tải sẽ bỏ qua.

Nguồn tiêu đề (3 tầng):
  - core     : bài lõi về 10 lớp động vật COCO + vài bài khái niệm chung
  - category : các bài trong danh mục Wikipedia (giống chó, mèo, ngựa, ...)
  - answer   : đáp án tập TRAIN của OK-VQA (KHÔNG dùng val -> tránh rò rỉ)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from tqdm import tqdm

API = "https://en.wikipedia.org/w/api.php"
HEADERS = {"User-Agent": "OKVQA-animals-student-project/0.1 (educational use)"}

OKVQA_TRAIN = Path("data/raw/okvqa/okvqa_animals_train.json")
SEED_FILE = Path("data/processed/seed_titles.tsv")
OUT_FILE = Path("data/raw/wiki_animals.jsonl")

# ---------------------------------------------------------------- tầng 1: bài lõi
CORE_TITLES = [
    # 10 lớp động vật COCO
    "Bear", "Bird", "Cat", "Cattle", "Dog", "Elephant", "Giraffe", "Horse", "Sheep", "Zebra",
    # loài / nhóm gần
    "Polar bear", "Brown bear", "Grizzly bear", "American black bear", "Giant panda",
    "African elephant", "Asian elephant", "Okapi", "Plains zebra", "Donkey", "Pony",
    "Goat", "Bison", "Water buffalo", "Domestic sheep", "Lamb and mutton",
    "Seagull", "Pigeon", "Duck", "Goose", "Parrot", "Owl", "Eagle", "Swan", "Chicken",
    # khái niệm hay bị hỏi trong OK-VQA
    "Herbivore", "Carnivore", "Omnivore", "Mammal", "Predation", "Domestication",
    "Animal husbandry", "Livestock", "Pet", "Dog breed", "Cat breed", "Horse breed",
    "Equestrianism", "Herding dog", "Ivory", "Wool", "Savanna", "Zoo", "Wildlife",
    "List of animal names", "Animal migration", "Hibernation", "Endangered species",
]

# ---------------------------------------------------------------- tầng 2: danh mục
CATEGORIES = [
    "Dog breeds", "Cat breeds", "Horse breeds", "Cattle breeds", "Sheep breeds",
    "Bears", "Elephants", "Giraffes", "Zebras", "Gulls",
]

STOP_ANSWERS = {
    "yes", "no", "none", "nothing", "unknown", "male", "female", "left", "right",
    "up", "down", "fun", "food", "water", "eat", "eating", "sleep", "play", "run",
}


# ---------------------------------------------------------------- tiện ích gọi API
session = requests.Session()
session.headers.update(HEADERS)


def api_get(params: dict, retries: int = 5) -> dict:
    params = {**params, "format": "json", "formatversion": 2, "maxlag": 5}
    for attempt in range(retries):
        try:
            r = session.get(API, params=params, timeout=30)
            if r.status_code == 429 or "retry-after" in r.headers:
                time.sleep(int(r.headers.get("retry-after", 5)))
                continue
            r.raise_for_status()
            data = r.json()
            if "error" in data:
                if data["error"].get("code") == "maxlag":
                    time.sleep(5)
                    continue
                raise RuntimeError(data["error"])
            return data
        except (requests.RequestException, ValueError) as e:
            wait = 2 ** attempt
            print(f"  [thử lại sau {wait}s] {e}", file=sys.stderr)
            time.sleep(wait)
    raise RuntimeError(f"Gọi API thất bại: {params}")


def category_pages(cat: str, depth: int, seen_cats: set) -> list:
    """Lấy các bài (namespace 0) trong danh mục, đi xuống danh mục con tối đa `depth` tầng."""
    if cat in seen_cats:
        return []
    seen_cats.add(cat)
    print(f"\r    đã quét {len(seen_cats)} danh mục ... (đang ở: {cat[:50]:<50})",
          end="", flush=True)
    pages, subcats = [], []
    params = {"action": "query", "list": "categorymembers", "cmtitle": f"Category:{cat}",
              "cmtype": "page|subcat", "cmlimit": 500}
    while True:
        data = api_get(params)
        for m in data.get("query", {}).get("categorymembers", []):
            if m["ns"] == 0:
                pages.append(m["title"])
            elif m["ns"] == 14:
                subcats.append(m["title"].removeprefix("Category:"))
        if "continue" not in data:
            break
        params.update(data["continue"])
    if depth > 0:
        for sc in subcats:
            pages += category_pages(sc, depth - 1, seen_cats)
    return pages


def resolve_titles(titles: list) -> dict:
    """Chuẩn hoá tiêu đề: theo redirect, bỏ trang không tồn tại / trang định hướng.
    Trả về {tiêu đề gốc: tiêu đề thật}."""
    result = {}
    titles = list(dict.fromkeys(t for t in titles if t))
    for i in tqdm(range(0, len(titles), 50), desc="resolve", unit="batch"):
        batch = titles[i:i + 50]
        data = api_get({"action": "query", "titles": "|".join(batch), "redirects": 1,
                        "prop": "pageprops", "ppprop": "disambiguation"})
        q = data.get("query", {})
        norm = {n["from"]: n["to"] for n in q.get("normalized", [])}
        redir = {r["from"]: r["to"] for r in q.get("redirects", [])}
        valid = {p["title"] for p in q.get("pages", [])
                 if not p.get("missing") and not p.get("invalid")
                 and "disambiguation" not in p.get("pageprops", {})}
        for t in batch:
            final = norm.get(t, t)
            final = redir.get(final, final)
            if final in valid:
                result[t] = final
    return result


# ---------------------------------------------------------------- lệnh: seeds
def answer_seeds(min_votes: int) -> list:
    if not OKVQA_TRAIN.exists():
        sys.exit(f"Không thấy {OKVQA_TRAIN}. Chạy download_okvqa.py trước.")
    items = json.loads(OKVQA_TRAIN.read_text(encoding="utf-8"))
    seeds = []
    for it in items:
        for ans, votes in Counter(a.strip().lower() for a in it["answers"]).items():
            if votes < min_votes or ans in STOP_ANSWERS or len(ans) < 3:
                continue
            if re.fullmatch(r"[\d\s.,%/-]+(years?|months?|days?|mph|lbs?|kg)?", ans):
                continue  # bỏ đáp án dạng số
            seeds.append(ans[0].upper() + ans[1:])
    return seeds


def cmd_seeds(args):
    tagged = {}  # tiêu đề thật -> nguồn (giữ nguồn đầu tiên)

    print("[1/3] Bài lõi")
    for raw, real in resolve_titles(CORE_TITLES).items():
        tagged.setdefault(real, "core")

    print(f"[2/3] Danh mục (độ sâu {args.depth})")
    seen_cats = set()
    for cat in CATEGORIES:
        t0 = time.time()
        pages = category_pages(cat, args.depth, seen_cats)
        print("\r" + " " * 100 + "\r", end="")  # xoá dòng tiến độ
        if not pages:
            print(f"  ! Category:{cat} rỗng hoặc không tồn tại — bỏ qua")
        pages = pages[: args.max_per_category]
        print(f"  Category:{cat}: {len(pages)} bài  ({time.time() - t0:.0f}s)")
        for p in pages:
            tagged.setdefault(p, f"category:{cat}")

    print("[3/3] Đáp án tập TRAIN")
    ans = answer_seeds(args.min_votes)
    resolved = resolve_titles(ans)
    print(f"  {len(set(ans))} đáp án khác nhau -> {len(set(resolved.values()))} khớp bài Wikipedia")
    for real in resolved.values():
        tagged.setdefault(real, "answer")

    SEED_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(SEED_FILE, "w", encoding="utf-8") as f:
        for title, src in sorted(tagged.items()):
            f.write(f"{title}\t{src}\n")

    by_src = Counter(s.split(":")[0] for s in tagged.values())
    print(f"\nTổng: {len(tagged)} bài  ({dict(by_src)})")
    print(f"-> {SEED_FILE}  (mở ra xem, xoá dòng không liên quan nếu muốn)")


# ---------------------------------------------------------------- lệnh: fetch
def fetch_one(title: str) -> dict | None:
    data = api_get({"action": "query", "titles": title, "prop": "extracts|info",
                    "explaintext": 1, "exsectionformat": "wiki", "inprop": "url"})
    pages = data.get("query", {}).get("pages", [])
    if not pages or pages[0].get("missing"):
        return None
    p = pages[0]
    text = p.get("extract", "").strip()
    if len(text.split()) < 50:  # bài quá ngắn / stub
        return None
    return {"doc_id": f"wiki_{p['pageid']}", "title": p["title"],
            "url": p.get("fullurl", ""), "text": text}


def cmd_fetch(args):
    if not SEED_FILE.exists():
        sys.exit(f"Không thấy {SEED_FILE}. Chạy lệnh 'seeds' trước.")
    seeds = {}
    for line in SEED_FILE.read_text(encoding="utf-8").splitlines():
        if line.strip():
            title, _, src = line.partition("\t")
            seeds[title] = src

    done = set()
    if OUT_FILE.exists():
        with open(OUT_FILE, encoding="utf-8") as f:
            done = {json.loads(l)["seed_title"] for l in f if l.strip()}
    todo = [t for t in seeds if t not in done]
    print(f"{len(seeds)} bài trong danh sách, {len(done)} đã có, cần tải {len(todo)}")

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    skipped = 0
    with open(OUT_FILE, "a", encoding="utf-8") as out, ThreadPoolExecutor(args.workers) as ex:
        futures = {ex.submit(fetch_one, t): t for t in todo}
        for fut in tqdm(as_completed(futures), total=len(futures), desc="fetch"):
            title = futures[fut]
            try:
                doc = fut.result()
            except Exception as e:
                print(f"  lỗi {title}: {e}", file=sys.stderr)
                continue
            if doc is None:
                skipped += 1
                doc = {"seed_title": title, "skipped": True}
            else:
                doc.update(seed_title=title, source=seeds[title])
            out.write(json.dumps(doc, ensure_ascii=False) + "\n")
            out.flush()

    n_docs = n_words = 0
    with open(OUT_FILE, encoding="utf-8") as f:
        for l in f:
            d = json.loads(l)
            if not d.get("skipped"):
                n_docs += 1
                n_words += len(d["text"].split())
    print(f"\nBỏ qua {skipped} bài (quá ngắn / không tồn tại) trong lần chạy này")
    print(f"Tổng: {n_docs} bài, ~{n_words:,} từ  (~{n_words // 160:,} chunks nếu 200 từ, overlap 40)")
    print(f"-> {OUT_FILE}")


# ---------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("seeds", help="lập danh sách tiêu đề bài")
    s.add_argument("--depth", type=int, default=2, help="độ sâu danh mục con (mặc định 2)")
    s.add_argument("--max-per-category", type=int, default=3000)
    s.add_argument("--min-votes", type=int, default=4,
                   help="số lần đáp án xuất hiện trong 10 đáp án (OK-VQA lặp đôi mỗi người -> 4 = 2 người đồng ý)")
    s.set_defaults(func=cmd_seeds)

    f = sub.add_parser("fetch", help="tải nội dung bài")
    f.add_argument("--workers", type=int, default=3, help="số luồng (đừng để quá 4, tránh bị chặn)")
    f.set_defaults(func=cmd_fetch)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()