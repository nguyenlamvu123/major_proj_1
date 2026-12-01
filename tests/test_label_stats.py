"""label_stats đọc trực tiếp LMDB (không cần split CSV đầy đủ)."""

from __future__ import annotations

import json

import lmdb
import pytest

from trademark_ocr import label_stats


def _make_lmdb(path, rows):
    path.mkdir(parents=True)
    env = lmdb.open(str(path), map_size=1 << 20)
    with env.begin(write=True) as txn:
        for i, (label, kind) in enumerate(rows, start=1):
            txn.put(f"label-{i:09d}".encode(), label.encode("utf-8"))
            if kind:
                txn.put(f"meta-{i:09d}".encode(),
                        json.dumps({"drawing_kind": kind}).encode("utf-8"))
        txn.put(b"num-samples", str(len(rows)).encode())
    env.close()


@pytest.fixture()
def lmdb_root(tmp_path):
    root = tmp_path / "lmdb"
    _make_lmdb(root / "train" / "trademark", [
        ("ABC", "standard_character"),
        ("Café", "design_with_words"),
        ("Sản phẩm", None),
    ])
    _make_lmdb(root / "test" / "test_vn", [
        ("Nhãn hiệu", None),
    ])
    return root


def test_read_lmdb_rows_keeps_labels_and_drawing_kind(lmdb_root):
    rows = label_stats.read_lmdb_rows(lmdb_root, "train")
    assert [r["word_mark"] for r in rows] == ["ABC", "Café", "Sản phẩm"]
    assert rows[0]["drawing_kind"] == "standard_character"
    assert "drawing_kind" not in rows[2]


def test_run_from_lmdb_profiles_full_sets(lmdb_root, tmp_path):
    out = tmp_path / "label_stats.md"
    stats = label_stats.run(from_lmdb=True, lmdb_root=lmdb_root,
                            subsets=["train", "test_vn", "missing"], out=out)

    assert stats["missing"] == ["missing"]
    train = stats["subsets"]["train"]
    assert train["n"] == 3
    assert train["no_lowercase"] == 1       # ABC
    assert train["has_lowercase"] == 2      # Café, Sản phẩm
    assert train["has_diacritics"] == 2     # é, ả/ẩ
    assert train["ascii_only"] == 1         # ABC
    assert train["date_min"] is None        # LMDB không lưu ngày công bố
    assert train["drawing_kind"] == {"design_with_words": 1, "standard_character": 1}

    assert stats["subsets"]["test_vn"]["source"] == label_stats.SOURCE_VN
    assert out.exists()
    assert json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))["max_len"] == 25


def test_run_from_lmdb_missing_root_is_empty(tmp_path):
    stats = label_stats.run(from_lmdb=True, lmdb_root=tmp_path / "nope",
                            subsets=["train"], out=tmp_path / "x.md")
    assert stats["subsets"] == {}
    assert stats["missing"] == ["train"]
