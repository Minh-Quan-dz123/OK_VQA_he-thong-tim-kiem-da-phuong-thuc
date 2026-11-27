"""
Tải và lọc OK-VQA cho miền ĐỘNG VẬT + tải ảnh COCO tương ứng.
Chạy được trên Windows / macOS / Linux (không cần wget, unzip).

Cách chạy (từ thư mục gốc của repo):
    python data-indexing/src/download_okvqa.py
    python data-indexing/src/download_okvqa.py --skip-images        # chỉ lọc câu hỏi
    python data-indexing/src/download_okvqa.py --no-type-filter     # nới bộ lọc nếu ít câu

Kết quả:
    data/raw/okvqa/okvqa_animals_train.json
    data/raw/okvqa/okvqa_animals_val.json
    data/raw/coco/train2014/*.jpg, data/raw/coco/val2014/*.jpg  (chỉ ảnh đã lọc)
"""

import argparse
import json
import random
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from tqdm import tqdm

OKVQA_BASE = "https://okvqa.allenai.org/static/data"
OKVQA_FILES = [
    "mscoco_train2014_annotations.json.zip",
    "mscoco_val2014_annotations.json.zip",
    "OpenEnded_mscoco_train2014_questions.json.zip",
    "OpenEnded_mscoco_val2014_questions.json.zip",
]
COCO_ANN_URL = "http://images.cocodataset.org/annotations/annotations_trainval2014.zip"
COCO_IMG_URL = "http://images.cocodataset.org/{split}2014/COCO_{split}2014_{image_id:012d}.jpg"

PLANTS_AND_ANIMALS = "eight"  # mã question_type của nhóm Plants and Animals — kiểm tra lại bằng mẫu in ra


# ---------------------------------------------------------------- tiện ích
def download(url: str, dest: Path) -> Path:
    """Tải file có thanh tiến trình; bỏ qua nếu đã tồn tại."""
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  [bỏ qua] {dest.name} đã có")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(tmp, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=dest.name) as bar:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
                bar.update(len(chunk))
    tmp.replace(dest)
    return dest


def unzip(zip_path: Path, out_dir: Path, members=None) -> None:
    with zipfile.ZipFile(zip_path) as z:
        names = members or z.namelist()
        for name in names:
            if not (out_dir / name).exists():
                z.extract(name, out_dir)


# ---------------------------------------------------------------- bước 1: OK-VQA
def get_okvqa(okvqa_dir: Path) -> None:
    print("\n[1/4] Tải OK-VQA annotations + questions")
    for fname in OKVQA_FILES:
        zp = download(f"{OKVQA_BASE}/{fname}", okvqa_dir / fname)
        unzip(zp, okvqa_dir)


# ---------------------------------------------------------------- bước 2: COCO annotations
def get_coco_annotations(coco_dir: Path) -> None:
    print("\n[2/4] Tải COCO annotations (~240MB, chỉ cần để biết ảnh nào có động vật)")
    zp = download(COCO_ANN_URL, coco_dir / "annotations_trainval2014.zip")
    needed = ["annotations/instances_train2014.json", "annotations/instances_val2014.json"]
    unzip(zp, coco_dir, members=needed)


def animal_image_ids(coco_dir: Path, split: str) -> set:
    coco = json.loads((coco_dir / f"annotations/instances_{split}2014.json").read_text(encoding="utf-8"))
    animal_cats = {c["id"] for c in coco["categories"] if c["supercategory"] == "animal"}
    names = sorted(c["name"] for c in coco["categories"] if c["id"] in animal_cats)
    print(f"  Lớp động vật COCO ({len(names)}): {', '.join(names)}")
    return {a["image_id"] for a in coco["annotations"] if a["category_id"] in animal_cats}


# ---------------------------------------------------------------- bước 3: lọc
def filter_split(okvqa_dir: Path, coco_dir: Path, split: str, use_type_filter: bool) -> list:
    ann = json.loads((okvqa_dir / f"mscoco_{split}2014_annotations.json").read_text(encoding="utf-8"))
    qs = json.loads((okvqa_dir / f"OpenEnded_mscoco_{split}2014_questions.json").read_text(encoding="utf-8"))
    qmap = {q["question_id"]: q["question"] for q in qs["questions"]}
    animal_imgs = animal_image_ids(coco_dir, split)

    keep = []
    for a in ann["annotations"]:
        if use_type_filter and a["question_type"] != PLANTS_AND_ANIMALS:
            continue
        if a["image_id"] not in animal_imgs:
            continue
        keep.append({
            "question_id": a["question_id"],
            "image_id": a["image_id"],
            "split": split,
            "question_type": a["question_type"],
            "question": qmap[a["question_id"]],
            "answers": [x["answer"] for x in a["answers"]],
        })

    total = len(ann["annotations"])
    print(f"  {split}: giữ {len(keep)} / {total} câu")
    for x in random.sample(keep, min(8, len(keep))):
        print(f"    - {x['question']}  →  {x['answers'][:3]}")
    return keep


# ---------------------------------------------------------------- bước 4: ảnh
def download_images(items: list, coco_dir: Path, workers: int) -> None:
    def fetch(item):
        split, iid = item
        name = f"COCO_{split}2014_{iid:012d}.jpg"
        dest = coco_dir / f"{split}2014" / name
        if dest.exists() and dest.stat().st_size > 0:
            return None
        dest.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(3):
            try:
                r = requests.get(COCO_IMG_URL.format(split=split, image_id=iid), timeout=30)
                r.raise_for_status()
                dest.write_bytes(r.content)
                return None
            except requests.RequestException as e:
                err = e
        return f"{name}: {err}"

    jobs = sorted({(x["split"], x["image_id"]) for x in items})
    print(f"\n[4/4] Tải {len(jobs)} ảnh COCO")
    with ThreadPoolExecutor(workers) as ex:
        errors = [e for e in tqdm(ex.map(fetch, jobs), total=len(jobs), desc="images") if e]
    if errors:
        print(f"  {len(errors)} ảnh lỗi (chạy lại script để thử lại):")
        for e in errors[:10]:
            print("   ", e)


# ---------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/raw", help="thư mục gốc dữ liệu thô")
    p.add_argument("--skip-images", action="store_true", help="không tải ảnh")
    p.add_argument("--no-type-filter", action="store_true",
                   help="bỏ lọc question_type, chỉ giữ điều kiện ảnh có động vật")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    random.seed(args.seed)

    root = Path(args.data_dir)
    okvqa_dir, coco_dir = root / "okvqa", root / "coco"

    get_okvqa(okvqa_dir)
    get_coco_annotations(coco_dir)

    print("\n[3/4] Lọc câu hỏi về động vật")
    all_items = []
    for split in ["train", "val"]:
        items = filter_split(okvqa_dir, coco_dir, split, use_type_filter=not args.no_type_filter)
        out = okvqa_dir / f"okvqa_animals_{split}.json"
        out.write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"  → {out}")
        all_items += items

    if not args.skip_images:
        download_images(all_items, coco_dir, args.workers)

    print("\nXong.")


if __name__ == "__main__":
    main()
