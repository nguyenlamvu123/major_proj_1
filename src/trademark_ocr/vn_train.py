"""Nhánh 19 — chuẩn bị dữ liệu nhãn hiệu Việt Nam để TRAIN (góp ý checkpoint 1, #1).

Trước nhánh này dữ liệu VN chỉ dùng để chấm (``test_vn``, 2.000 mẫu). Module này dựng thêm
train/val VN từ một lần crawl riêng (``fetch_vn --pool``) mà **không rò rỉ** sang tập test,
và dựng một DATA_ROOT LMDB riêng ``lmdb_vn/`` cho hai thí nghiệm:

- ``parseq_ft_vn`` (``configs/hydra/tm_parseq_ft_vn.yaml``): fine-tune tiếp ``parseq_ft`` chỉ
  trên VN — ``train_dir: vn``;
- ``parseq_mix`` (``tm_parseq_mix.yaml``): fine-tune từ pretrained parseq trên US + VN trộn —
  ``train_dir: mix``.

Bố cục ``<DATA_ROOT>/lmdb_vn`` (parseq gom MỌI ``data.mdb`` dưới ``train/<train_dir>`` và
``val/`` — ``strhub/data/dataset.py::build_tree_dataset``)::

    train/vn/data.mdb                build_lmdb từ processed/split_train_vn.csv
    train/mix/us/data.mdb       ->   ../../../../lmdb/train/trademark/data.mdb
    train/mix/vn_1..vn_k/data.mdb    bản chép của train/vn/data.mdb (k = --repeat)
                                     (repeat > 1 phải chép: python-lmdb không cho mở cùng một
                                     environment hai lần trong một tiến trình, mà parseq mở
                                     từng data.mdb riêng)
    val/us/data.mdb             ->   ../../../lmdb/val/data.mdb
    val/vn/data.mdb                  build_lmdb từ processed/split_val_vn.csv

Đặt VN thẳng vào ``lmdb/train/trademark`` hay ``lmdb/val`` sẽ làm mọi config cũ train/chọn
checkpoint trên dữ liệu khác đi, nên dùng root riêng. Tập test giữ nguyên ``lmdb/test``.

CLI
---
    python3 -m trademark_ocr.vn_train split  --data-root data --val-size 500 --seed 1111
    python3 -m trademark_ocr.build_lmdb --subset train --split-csv data/processed/split_train_vn.csv --out data/lmdb_vn/train/vn
    python3 -m trademark_ocr.build_lmdb --subset val   --split-csv data/processed/split_val_vn.csv   --out data/lmdb_vn/val/vn
    python3 -m trademark_ocr.vn_train layout --data-root data --repeat 3        # --copy trên Drive
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import shutil
import sys
from pathlib import Path
from typing import Any, Sequence

from trademark_ocr import DEFAULT_DATA_ROOT
from trademark_ocr.charset import CHARSET_VI, contains_only_supported
from trademark_ocr.clean import normalize_label
from trademark_ocr.fetch_vn import SPLIT_COLUMNS, dedupe_key

#: lý do loại một hàng pool, theo THỨ TỰ xét (hàng bị tính vào lý do đầu tiên khớp)
DROP_REASONS: tuple[str, ...] = ("in_test_serial", "no_text", "too_short", "too_long",
                                 "unsupported_char", "missing_image", "in_test_label",
                                 "duplicate_label")


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _write_split(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(SPLIT_COLUMNS), extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def split_pool(pool: Sequence[dict[str, str]], test: Sequence[dict[str, str]], *,
               val_size: int, seed: int = 1111, min_len: int = 2, max_len: int = 25,
               data_root: Path | str | None = None,
               charset: str = CHARSET_VI) -> dict[str, Any]:
    """Lọc pool rồi chia train/val; trả ``{"train", "val", "report"}``.

    Chống rò rỉ sang tập test bằng hai khoá: số đơn (``serial_number``) và nhãn theo
    :func:`fetch_vn.dedupe_key` (bỏ khoảng trắng, chữ HOA — "Miet  Food" trùng "MIET FOOD").
    Bộ lọc chữ giống nhánh 04 (``clean.normalize_label``, độ dài, charset). ``data_root`` khác
    ``None`` thì kiểm file ảnh tồn tại (build_lmdb âm thầm bỏ mẫu thiếu ảnh, làm số mẫu báo cáo
    lệch LMDB). Trùng nhãn trong pool giữ hàng đầu tiên.

    Chia: sắp các khoá nhãn, ``random.Random(seed).shuffle``, ``val_size`` khoá đầu là val —
    tất định theo seed. Hai file ra giữ thứ tự hàng của pool.
    """
    test_serials = {r.get("serial_number", "") for r in test}
    test_keys = {dedupe_key(normalize_label(r.get("word_mark", ""), charset)[0]) for r in test}
    dropped = {r: 0 for r in DROP_REASONS}
    kept: dict[str, dict[str, Any]] = {}       # khoá nhãn -> hàng; dict giữ thứ tự pool
    for row in pool:
        reason = ""
        label, text_reason = normalize_label(row.get("word_mark", ""), charset)
        image = row.get("image_path", "")
        key = dedupe_key(label)
        if row.get("serial_number", "") in test_serials:
            reason = "in_test_serial"
        elif text_reason:
            reason = text_reason
        elif len(label) < min_len:
            reason = "too_short"
        elif len(label) > max_len:
            reason = "too_long"
        elif not contains_only_supported(label, charset):
            reason = "unsupported_char"
        elif data_root is not None and not (image and (Path(data_root) / image).is_file()):
            reason = "missing_image"
        elif key in test_keys:
            reason = "in_test_label"
        elif key in kept:
            reason = "duplicate_label"
        if reason:
            dropped[reason] += 1
            continue
        kept[key] = {"serial_number": row.get("serial_number", ""), "image_path": image,
                     "word_mark": label, "n_chars": len(label)}

    if val_size >= len(kept):
        raise SystemExit(f"--val-size {val_size} phải nhỏ hơn số mẫu còn lại sau khi lọc "
                         f"({len(kept)}) — crawl thêm (fetch_vn --pool --limit lớn hơn) hoặc giảm --val-size")
    order = sorted(kept)
    random.Random(seed).shuffle(order)
    val_keys = set(order[:val_size])
    train = [r for k, r in kept.items() if k not in val_keys]
    val = [r for k, r in kept.items() if k in val_keys]

    keys = {name: {dedupe_key(r["word_mark"]) for r in rows}
            for name, rows in (("train", train), ("val", val))}
    report = {
        "pool": len(pool), "test": len(test), "dropped": dropped, "kept": len(kept),
        "train": len(train), "val": len(val), "seed": seed, "val_size": val_size,
        "max_len": max_len, "check_image": data_root is not None,
        # kiểm lại sau khi chia (phải luôn 0): cùng khoá nhãn ở hai tập
        "overlap": {"train_val": len(keys["train"] & keys["val"]),
                    "train_test": len(keys["train"] & test_keys),
                    "val_test": len(keys["val"] & test_keys)},
    }
    return {"train": train, "val": val, "report": report}


def run_split(*, data_root: Path | str = DEFAULT_DATA_ROOT, pool: Path | str | None = None,
              test: Path | str | None = None, val_size: int = 500, seed: int = 1111,
              max_len: int = 25, check_image: bool = True, log=print) -> dict[str, Any]:
    root = Path(data_root)
    pool_path = Path(pool) if pool else root / "raw" / "vn_pool.csv"
    test_path = Path(test) if test else root / "processed" / "split_test_vn.csv"
    for path, hint in ((pool_path, "python -m trademark_ocr.fetch_vn --pool --limit <N>"),
                       (test_path, "python -m trademark_ocr.fetch_vn --limit 2000 (tập test VN)")):
        if not path.exists():
            raise SystemExit(f"không thấy {path} — chạy trước: {hint}")
    res = split_pool(_read_csv(pool_path), _read_csv(test_path), val_size=val_size, seed=seed,
                     max_len=max_len, data_root=root if check_image else None)
    proc = root / "processed"
    _write_split(proc / "split_train_vn.csv", res["train"])
    _write_split(proc / "split_val_vn.csv", res["val"])
    (proc / "vn_train_split_report.json").write_text(
        json.dumps(res["report"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    rep = res["report"]
    log(f"[vn_train] pool {rep['pool']} -> giữ {rep['kept']} (train {rep['train']}, val {rep['val']}); "
        f"loại: " + ", ".join(f"{k} {v}" for k, v in rep["dropped"].items() if v))
    return rep


_VN_COPY_RE = re.compile(r"^vn_\d+$")


def _place(src: Path, dst: Path, *, copy: bool) -> str:
    """Đặt ``dst`` trỏ tới ``src`` (symlink tương đối, hoặc chép file khi ``copy``).

    Link cũ thì thay; file thật ở chỗ cần đặt LINK thì dừng — không bao giờ xoá một LMDB thật.
    Ở chế độ chép, file cũ ở ``dst`` là bản chép của lần trước nên được chép đè.
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink():
        dst.unlink()
    elif dst.exists() and not copy:
        raise SystemExit(f"{dst} là file thật, không ghi đè — xoá tay nếu chắc chắn không cần")
    if copy:
        shutil.copyfile(src, dst)
        return "copy"
    rel = os.path.relpath(src, dst.parent)
    os.symlink(rel, dst)
    return rel


def run_layout(*, data_root: Path | str = DEFAULT_DATA_ROOT, repeat: int = 1, copy: bool = False,
               log=print) -> dict[str, Any]:
    """Dựng ``lmdb_vn/train/mix`` và ``lmdb_vn/val/us`` (xem docstring module).

    Chạy lại an toàn: link được thay, ``mix/vn_<i>`` với ``i > repeat`` bị xoá (thư mục ``vn_<số>``
    dưới ``mix/`` chỉ do lệnh này tạo), để tỉ trọng VN đúng ``repeat`` đang ghi trong layout.json.
    """
    if repeat < 1:
        raise SystemExit("--repeat phải >= 1")
    root = Path(data_root)
    us_train = root / "lmdb" / "train" / "trademark" / "data.mdb"
    us_val = root / "lmdb" / "val" / "data.mdb"
    vn_root = root / "lmdb_vn"
    vn_train = vn_root / "train" / "vn" / "data.mdb"
    vn_val = vn_root / "val" / "vn" / "data.mdb"
    missing = [p for p in (us_train, us_val, vn_train, vn_val) if not p.is_file()]
    if missing:
        raise SystemExit("thiếu " + ", ".join(str(p) for p in missing) + " — build trước: "
                         "python -m trademark_ocr.build_lmdb --subset train|val --split-csv "
                         "data/processed/split_{train,val}_vn.csv --out data/lmdb_vn/{train,val}/vn "
                         "(LMDB US: bước lmdb của pipeline)")

    mix = vn_root / "train" / "mix"
    if mix.exists():
        for d in mix.iterdir():
            if _VN_COPY_RE.match(d.name) and int(d.name[3:]) > repeat:
                shutil.rmtree(d)
    entries = {"train/mix/us/data.mdb": _place(us_train, mix / "us" / "data.mdb", copy=copy)}
    # repeat > 1: mỗi vn_<i> phải là bản chép riêng. Symlink hai lần tới cùng data.mdb làm
    # python-lmdb báo "environment ... is already open in this process" khi parseq mở cả hai.
    vn_copy = copy or repeat > 1
    for i in range(1, repeat + 1):
        entries[f"train/mix/vn_{i}/data.mdb"] = _place(vn_train, mix / f"vn_{i}" / "data.mdb",
                                                       copy=vn_copy)
    entries["val/us/data.mdb"] = _place(us_val, vn_root / "val" / "us" / "data.mdb", copy=copy)
    layout = {"repeat": repeat, "mode": "copy" if copy else "link",
              "vn_mode": "copy" if vn_copy else "link", "entries": entries}
    (vn_root / "layout.json").write_text(json.dumps(layout, ensure_ascii=False, indent=2) + "\n",
                                         encoding="utf-8")
    log(f"[vn_train] lmdb_vn: train/mix = US + VN x{repeat}, val = US + VN "
        f"({'chép file' if copy else ('US symlink, VN chép file' if vn_copy else 'symlink')}) "
        f"-> {vn_root}")
    return layout


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Chuẩn bị dữ liệu VN để train (nhánh 19): chia train/val, dựng lmdb_vn.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("split", help="raw/vn_pool.csv -> processed/split_{train,val}_vn.csv")
    sp.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    sp.add_argument("--pool", default=None, help="mặc định <data-root>/raw/vn_pool.csv")
    sp.add_argument("--test", default=None, help="mặc định <data-root>/processed/split_test_vn.csv")
    sp.add_argument("--val-size", type=int, default=500)
    sp.add_argument("--seed", type=int, default=1111)
    sp.add_argument("--max-len", type=int, default=25, help="max_label_length của model")
    sp.add_argument("--no-check-image", dest="check_image", action="store_false")
    lp = sub.add_parser("layout", help="dựng lmdb_vn/train/mix và lmdb_vn/val/us")
    lp.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    lp.add_argument("--repeat", type=int, default=1, help="số lần lặp LMDB VN trong train/mix")
    lp.add_argument("--copy", action="store_true", help="chép file thay symlink (Google Drive)")
    return ap


def main(argv: "list[str] | None" = None) -> int:
    a = build_parser().parse_args(argv)
    if a.cmd == "split":
        run_split(data_root=a.data_root, pool=a.pool, test=a.test, val_size=a.val_size,
                  seed=a.seed, max_len=a.max_len, check_image=a.check_image)
    else:
        run_layout(data_root=a.data_root, repeat=a.repeat, copy=a.copy)
    return 0


if __name__ == "__main__":
    sys.exit(main())
