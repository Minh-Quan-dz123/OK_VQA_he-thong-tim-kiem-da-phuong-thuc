"""
test_vlm_sync.py — "Dấu giáp lai": hyde-server/app/vlm.py phải GIỐNG HỆT vqa-server/app/vlm.py.

Vì sao có 2 bản? Mỗi module (HyDE, VQA) độc lập theo kế hoạch dự án, và cả hai thư mục
đều đặt tên package là "app" nên không import chéo được. Bản sao là cách đơn giản nhất,
nhưng nguy hiểm nếu sửa một bên mà quên bên kia: HyDE và VQA sẽ "nhìn" ảnh khác nhau.

Test này so nội dung hai file. Khác nhau thì báo lỗi, kèm cách sửa:
    Copy-Item vqa-server/app/vlm.py hyde-server/app/vlm.py

Không thấy vqa-server (ví dụ chạy trên Kaggle) thì bỏ qua test này.
"""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def test_vlm_giong_het_vqa_server():
    src, copy = ROOT / "vqa-server" / "app" / "vlm.py", ROOT / "hyde-server" / "app" / "vlm.py"
    if not src.exists():
        pytest.skip("Không có vqa-server/app/vlm.py để so")
    assert copy.read_bytes() == src.read_bytes(), (
        "hyde-server/app/vlm.py KHÁC vqa-server/app/vlm.py. "
        "Sửa bằng: Copy-Item vqa-server/app/vlm.py hyde-server/app/vlm.py")
