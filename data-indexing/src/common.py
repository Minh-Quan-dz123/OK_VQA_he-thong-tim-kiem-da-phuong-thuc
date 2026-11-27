"""
common.py — Các hàm dùng chung cho toàn bộ chặng 3.
=====================================================

File này KHÔNG tự chạy. Nó là "hộp đồ nghề" mà các script khác import vào:
    database.py, build_sparse_index.py, pin_model.py, build_dense_index.py, validate_indexes.py

Nó lo 4 việc:
    1. Đọc cấu hình từ file data-indexing/.env           -> env(), path_env()
    2. Đọc file chunks.jsonl của chặng 2                  -> iter_chunks()
    3. Đổi ID kiểu chặng 2 sang ID theo hợp đồng BƯỚC 00  -> normalize_ids(), check_ids()
    4. Quy ước chung cho cả BM25 và Dense                 -> chunk_uuid(), index_text()

Đặt các thứ này ở MỘT chỗ để mọi script dùng cùng một quy tắc.
Nếu mỗi script tự viết lại, chỉ cần lệch 1 ký tự là ID ở PostgreSQL, Lucene
và Qdrant sẽ không khớp nhau nữa.

Định dạng một dòng trong chunks.jsonl (output chặng 2):
    {"chunk_id": "wiki_83244843_c000", "document_id": "wiki_83244843",
     "title": "1978 Algonquin Provincial Park bear attack", "chunk_index": 0, "text": "..."}
"""
# Cho phép viết kiểu gợi ý "str | None" trên Python 3.8/3.9.
from __future__ import annotations

import json        # đọc từng dòng JSON trong file .jsonl
import os          # đọc biến môi trường
import re          # biểu thức chính quy (regex) để kiểm tra / tách ID
import uuid        # tạo UUIDv5 làm point ID cho Qdrant
from pathlib import Path          # xử lý đường dẫn, chạy đúng trên cả Windows lẫn Linux
from typing import Iterator       # gợi ý kiểu cho hàm generator (hàm dùng yield)

from dotenv import load_dotenv    # thư viện python-dotenv: nạp file .env vào biến môi trường

# ---------------------------------------------------------------------------
# Xác định thư mục
# ---------------------------------------------------------------------------
# __file__ là đường dẫn của chính file common.py:
#   .../OK_VQA.../data-indexing/src/common.py
# .resolve()  -> đổi thành đường dẫn tuyệt đối
# .parents[0] -> .../data-indexing/src
# .parents[1] -> .../data-indexing       (MODULE_DIR)
# MODULE_DIR.parent -> thư mục gốc repo  (ROOT)
MODULE_DIR = Path(__file__).resolve().parents[1]
ROOT = MODULE_DIR.parent

# Nạp data-indexing/.env NGAY KHI file này được import.
# Sau dòng này, os.getenv("DATABASE_URL") sẽ trả về giá trị ghi trong .env.
# Nếu biến đã có sẵn trong môi trường thì .env KHÔNG ghi đè (hành vi mặc định).
load_dotenv(MODULE_DIR / ".env")

# Sửa lỗi của Pyserini: khi import pyserini.search.lucene, Pyserini tự import luôn
# module OpenAI encoder (pyserini/encode/_openai.py). Module đó tạo openai.OpenAI(...)
# ngay lúc import, và thư viện openai bản mới BÁO LỖI nếu không có API key.
# Project này KHÔNG dùng OpenAI (BM25 chạy hoàn toàn bằng Lucene), nên chỉ cần đặt
# một key giả để việc import qua được. Key giả này không bao giờ được gửi đi đâu.
# setdefault: nếu máy bạn đã có OPENAI_API_KEY thật thì giữ nguyên, không ghi đè.
os.environ.setdefault("OPENAI_API_KEY", "not-used-by-this-project")

# ---------------------------------------------------------------------------
# Hằng số theo hợp đồng BƯỚC 00
# ---------------------------------------------------------------------------
CORPUS_VERSION = "v1"   # phiên bản corpus; đổi cách chunking thì tăng lên "v2" và build lại tất cả
DENSE_DIM = 1024        # số chiều vector dense của BGE-M3

# Regex cho chunk_id ĐÚNG hợp đồng: wiki_en_<page_id>_v1_chunk_<số ≥ 4 chữ số>
#   ^ và $          : khớp TOÀN BỘ chuỗi, không phải một phần
#   (wiki_en_\d+)   : nhóm 1 = document_id, ví dụ "wiki_en_83244843"
#   (\d{4,})        : nhóm 2 = chunk_index đệm số 0, ví dụ "0000"
CHUNK_ID_RE = re.compile(r"^(wiki_en_\d+)_v1_chunk_(\d{4,})$")

# Các trường bắt buộc phải có trong mỗi dòng chunks.jsonl
REQUIRED_FIELDS = ("chunk_id", "document_id", "chunk_index", "title", "text")

# Regex cho ID kiểu CHẶNG 2 (định dạng file của bạn):
#   document: "wiki_83244843"       -> nhóm 1 = page_id
#   chunk   : "wiki_83244843_c000"  -> nhóm 1 = page_id, nhóm 2 = số thứ tự chunk
STAGE2_DOC_RE = re.compile(r"^wiki_(\d+)$")
STAGE2_CHUNK_RE = re.compile(r"^wiki_(\d+)_c(\d+)$")


# ===========================================================================
# 1. ĐỌC CẤU HÌNH
# ===========================================================================
def env(name: str, default: str | None = None) -> str:
    """Lấy giá trị một biến cấu hình (trong .env hoặc biến môi trường).

    Tham số:
        name    : tên biến, ví dụ "DATABASE_URL"
        default : giá trị dùng khi biến không có; None nghĩa là BẮT BUỘC phải có

    Trả về: chuỗi giá trị.

    Vì sao không dùng os.getenv cho nhanh?
        os.getenv trả về None một cách im lặng khi thiếu biến, rồi chương trình
        sẽ lỗi ở chỗ khác rất khó hiểu (ví dụ "cannot connect to None").
        Hàm này DỪNG NGAY với thông báo rõ ràng là thiếu biến nào.

    Ví dụ:
        env("QDRANT_URL", "http://localhost:6333")  -> "http://localhost:6333"
        env("DATABASE_URL")  # nếu .env thiếu dòng này -> dừng chương trình, báo lỗi
    """
    value = os.getenv(name, default)
    if value is None or value == "":
        # SystemExit: dừng chương trình và in thông báo (không in cả traceback dài)
        raise SystemExit(f"Thiếu biến môi trường {name} (xem data-indexing/.env.example)")
    return value


def path_env(name: str, default: str) -> Path:
    """Giống env(), nhưng trả về một đường dẫn (Path).

    Đường dẫn TƯƠNG ĐỐI được tính từ THƯ MỤC GỐC repo, KHÔNG tính từ thư mục
    bạn đang đứng khi gõ lệnh. Nhờ vậy, đứng ở đâu chạy script cũng tìm đúng file.

    Ví dụ (ROOT = C:/.../OK_VQA_...):
        CHUNKS_PATH=data/processed/chunks.jsonl  -> C:/.../OK_VQA_.../data/processed/chunks.jsonl
        CHUNKS_PATH=D:/data/chunks.jsonl         -> giữ nguyên vì đã là đường dẫn tuyệt đối
    """
    p = Path(env(name, default))
    return p if p.is_absolute() else ROOT / p


# ===========================================================================
# 2. QUY ƯỚC ID
# ===========================================================================
def chunk_uuid(chunk_id: str) -> str:
    """Tạo point ID cho Qdrant từ chunk_id (hợp đồng 00.3).

    Vấn đề: Qdrant chỉ nhận point ID là số nguyên hoặc UUID,
            không nhận chuỗi tùy ý như "wiki_en_83244843_v1_chunk_0000".

    Giải pháp: UUIDv5 = "băm" một chuỗi thành UUID một cách XÁC ĐỊNH.
        - Cùng chuỗi đầu vào thì LUÔN ra cùng một UUID, trên mọi máy, mọi lần chạy.
        - Khác chuỗi thì gần như chắc chắn ra UUID khác.

    Giống như số CCCD sinh ra từ thông tin cố định của một người: tra lại lúc nào
    cũng ra cùng một số.

    Lợi ích thực tế:
        - Chạy lại build_dense_index.py thì ghi đè đúng điểm cũ, không sinh điểm trùng.
        - Retrieval Service tự tính lại được UUID từ chunk_id, không cần bảng tra.

    Ví dụ:
        chunk_uuid("wiki_en_83244843_v1_chunk_0000") -> "abcdfb1d-4806-5e85-8789-43973eaecda3"
    """
    # NAMESPACE_URL là "không gian tên" chuẩn có sẵn trong Python.
    # Tiền tố "okvqa-data-indexing:wikipedia_chunks_v1:" do hợp đồng quy định,
    # PHẢI giữ y hệt, nếu không UUID sẽ khác với các module khác.
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"okvqa-data-indexing:wikipedia_chunks_v1:{chunk_id}"))


def normalize_ids(rec: dict) -> dict:
    """Đổi ID kiểu chặng 2 sang ID theo hợp đồng 00.3. ID đã đúng hợp đồng thì giữ nguyên.

        document_id: wiki_83244843       -> wiki_en_83244843
        chunk_id   : wiki_83244843_c000  -> wiki_en_83244843_v1_chunk_0000

    Vì sao đổi ở đây mà không sửa file chặng 2?
        Giống dán nhãn mới lên thùng hàng lúc nhập kho: thùng hàng (file gốc)
        giữ nguyên, nhưng mọi thứ bên trong kho (PostgreSQL, Lucene, Qdrant)
        chỉ dùng một kiểu nhãn chuẩn.

    Tham số : rec — một dict đọc từ 1 dòng JSON (hàm sửa trực tiếp dict này)
    Trả về  : chính rec sau khi sửa
    """
    m = STAGE2_DOC_RE.match(str(rec["document_id"]))
    if m:
        # m.group(1) là phần số page_id bắt được trong ngoặc của regex
        rec["document_id"] = f"wiki_en_{m.group(1)}"

    m = STAGE2_CHUNK_RE.match(str(rec["chunk_id"]))
    if m:
        # int("000") = 0, rồi định dạng :04d -> "0000" (đệm cho đủ 4 chữ số)
        rec["chunk_id"] = f"wiki_en_{m.group(1)}_v1_chunk_{int(m.group(2)):04d}"
    return rec


def check_ids(rec: dict) -> None:
    """Kiểm tra 3 trường ID của một chunk có khớp nhau không. Sai thì báo lỗi.

    Kiểm tra 3 điều:
        1. chunk_id đúng mẫu wiki_en_<số>_v1_chunk_<số>
        2. phần đầu chunk_id trùng document_id
           (chunk "wiki_en_5_..." không được thuộc document "wiki_en_6")
        3. số cuối chunk_id bằng chunk_index
           ("..._chunk_0003" thì chunk_index phải là 3)

    Vì sao cần? Lỗi ID mà lọt vào index thì đến chặng 4 hệ thống trả về
    đoạn văn SAI mà không hề báo lỗi. Chặn ngay từ đầu rẻ hơn nhiều.
    """
    m = CHUNK_ID_RE.match(rec["chunk_id"])
    if not m:
        raise ValueError(f"chunk_id sai quy ước: {rec['chunk_id']}")
    if m.group(1) != rec["document_id"]:
        raise ValueError(f"chunk_id {rec['chunk_id']} không thuộc document_id {rec['document_id']}")
    if int(m.group(2)) != int(rec["chunk_index"]):
        raise ValueError(f"chunk_index {rec['chunk_index']} không khớp chunk_id {rec['chunk_id']}")


def page_id(document_id: str) -> str:
    """Lấy page ID Wikipedia từ document_id.

    rsplit("_", 1) tách chuỗi TỪ BÊN PHẢI, đúng 1 lần:
        "wiki_en_83244843" -> ["wiki_en", "83244843"] -> lấy phần [1] = "83244843"
    """
    return document_id.rsplit("_", 1)[1]


# ===========================================================================
# 3. ĐỌC FILE CHUNKS
# ===========================================================================
def iter_chunks(path: Path | None = None) -> Iterator[dict]:
    """Đọc lần lượt từng chunk trong chunks.jsonl, mỗi lần trả ra 1 dict đã chuẩn hóa.

    Đây là hàm GENERATOR (dùng yield thay vì return):
        - Không nạp cả file vào RAM một lúc, mà đọc dòng nào đưa ra dòng đó.
        - Dùng trong vòng for:  for rec in iter_chunks(): ...
        Giống băng chuyền đưa từng hộp ra, thay vì đổ cả kho ra sàn.

    Với mỗi dòng, hàm sẽ:
        1. Bỏ qua dòng trống
        2. Parse JSON thành dict
        3. Kiểm tra đủ các trường bắt buộc
        4. Đổi ID sang chuẩn hợp đồng (normalize_ids)
        5. Điền mặc định cho source, domain, url nếu thiếu

    Tham số : path — đường dẫn file; bỏ trống thì đọc CHUNKS_PATH trong .env
    Trả về  : (yield) từng dict chunk
    """
    path = path or path_env("CHUNKS_PATH", "data/processed/chunks.jsonl")
    if not path.exists():
        raise SystemExit(f"Không thấy file chunks: {path}")

    # encoding="utf-8" là BẮT BUỘC trên Windows. Mặc định Windows đọc bằng cp1252,
    # sẽ lỗi khi gặp ký tự đặc biệt (é, ü, chữ Hy Lạp trong tên loài...).
    with path.open(encoding="utf-8") as f:
        # enumerate(f, 1): vừa lấy dòng vừa đếm số dòng, bắt đầu từ 1 (để báo lỗi dễ tìm)
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)

            missing = [k for k in REQUIRED_FIELDS if k not in rec]
            if missing:
                raise ValueError(f"{path.name} dòng {lineno}: thiếu trường {missing}")

            normalize_ids(rec)
            # setdefault: chỉ gán khi trường CHƯA có; có rồi thì giữ nguyên
            rec.setdefault("source", "wikipedia")
            rec.setdefault("domain", "animals")
            # Chặng 2 không lưu url, nên dựng url từ page ID.
            # Link dạng ?curid=<page_id> luôn mở đúng bài, kể cả khi bài đã đổi tên.
            if not rec.get("url"):
                rec["url"] = f"https://en.wikipedia.org/?curid={page_id(rec['document_id'])}"
            yield rec


# ===========================================================================
# 4. VĂN BẢN ĐƯA VÀO INDEX
# ===========================================================================
def index_text(rec: dict) -> str:
    """Tạo văn bản đưa vào CẢ BM25 lẫn BGE-M3: "tiêu đề\\nnội dung".

    Vì sao thêm tiêu đề?
        Chunk thứ 5 của bài "Giraffe" có thể chỉ toàn "it", "the animal",
        không lần nào nhắc chữ "giraffe". Nếu không có tiêu đề:
            - BM25 tìm "giraffe" sẽ bỏ sót chunk này
            - BGE-M3 không biết "it" là con vật gì
        Thêm tiêu đề giống ghi tên sách lên đầu mỗi trang photo.

    Vì sao CẢ HAI index phải dùng cùng một hàm?
        Để BM25 và Dense "nhìn" cùng một nội dung. Khi RRF trộn kết quả ở
        chặng 4, hai bên mới so sánh công bằng được.

    Lưu ý: tiêu đề là NỘI DUNG, không phải prompt/prefix kiểu "passage: ",
    nên không vi phạm quy tắc 00.2 (không thêm prefix khác nhau giữa document và P_hypo).

    Ví dụ:
        {"title": "Okapi", "text": "The okapi is..."} -> "Okapi\\nThe okapi is..."
    """
    title = (rec.get("title") or "").strip()
    text = rec["text"].strip()
    return f"{title}\n{text}" if title else text