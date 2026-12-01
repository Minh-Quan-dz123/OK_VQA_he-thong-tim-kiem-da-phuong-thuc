"""
loader.py — Cho phép MỘT tiến trình Python dùng code của cả vqa-server lẫn hyde-server.
=====================================================================================

Vấn đề: hai service đều đặt code trong một package tên `app` (vqa-server/app, hyde-server/app).
Chạy riêng từng service thì không sao, nhưng GPU backend của bản demo cần cả hai trong cùng một
tiến trình: Python chỉ giữ được MỘT package tên `app`.

Cách giải: giữ vqa-server/app với tên `app` (import bình thường), còn hyde-server/app được nạp
dưới tên khác là `hyde_app`. Code bên trong hyde-server dùng import tương đối (`from .config
import ...`), nên đổi tên package không làm hỏng gì.

Giống hai học sinh cùng tên "Minh" trong một lớp: gọi một bạn là "Minh", bạn kia là "Minh B".

Hai kiểu bố trí thư mục được hỗ trợ:
    - trong repo (laptop, test)  : vqa-server/app, hyde-server/app, evaluation/src
    - gói code trên Kaggle       : code/app, code/hyde_app, code/*.py (export_demo_backend.py tạo)
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def load_package(name: str, directory: Path):
    """Nạp thư mục `directory` (có __init__.py) thành package tên `name`. Đã nạp rồi thì dùng lại."""
    if name in sys.modules:
        return sys.modules[name]
    directory = Path(directory)
    spec = importlib.util.spec_from_file_location(name, directory / "__init__.py",
                                                  submodule_search_locations=[str(directory)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def setup(code_root: str | Path | None = None) -> dict[str, Path]:
    """Thêm đường dẫn cần thiết vào sys.path và nạp hyde_app.

    Tham số:
        code_root : None -> bố trí trong repo; đường dẫn -> thư mục code/ của gói Kaggle

    Trả về: các thư mục đã dùng (để in ra kiểm tra).
    """
    if code_root is None:
        dirs = {"vqa_parent": ROOT / "vqa-server", "hyde_app": ROOT / "hyde-server" / "app",
                "eval_src": ROOT / "evaluation" / "src"}
    else:
        code_root = Path(code_root)
        dirs = {"vqa_parent": code_root, "hyde_app": code_root / "hyde_app", "eval_src": code_root}
    for key in ("eval_src", "vqa_parent"):
        if str(dirs[key]) not in sys.path:
            sys.path.insert(0, str(dirs[key]))
    load_package("hyde_app", dirs["hyde_app"])
    return dirs
