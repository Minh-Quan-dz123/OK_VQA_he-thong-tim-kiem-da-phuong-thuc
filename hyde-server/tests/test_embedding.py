"""
test_embedding.py — Kiểm tra đọc cấu hình từ file meta và hàm so vector (không cần model).

Chạy: python -m pytest hyde-server/tests -v
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import load_embed_settings  # noqa: E402
from app.embedding import compare_vectors  # noqa: E402


def test_doc_cau_hinh_tu_file_meta(tmp_path, monkeypatch):
    meta = {"model_id": "BAAI/bge-m3", "revision": "5617a9f6", "max_length": 512, "dim": 1024, "other": "x"}
    p = tmp_path / "meta.json"
    p.write_text(json.dumps(meta), encoding="utf-8")
    monkeypatch.setenv("EMBED_DEVICE", "cuda:1")
    s = load_embed_settings(p)
    assert (s.model_id, s.revision, s.max_length, s.dim, s.device) == ("BAAI/bge-m3", "5617a9f6", 512, 1024, "cuda:1")


def test_meta_thieu_truong_thi_dung(tmp_path):
    p = tmp_path / "meta.json"
    p.write_text(json.dumps({"model_id": "x"}), encoding="utf-8")
    with pytest.raises(SystemExit, match="revision"):
        load_embed_settings(p)


def test_compare_vectors():
    a = np.array([1.0, 0.0, 0.0])
    assert compare_vectors(a, a) == {"cosine": 1.0, "max_abs_diff": 0.0}
    assert compare_vectors(a, np.array([0.0, 1.0, 0.0]))["cosine"] == pytest.approx(0.0)   # vuông góc
    with pytest.raises(ValueError):
        compare_vectors(a, np.zeros(4))
