"""Nhánh 05 (phần 2) — đóng gói split thành LMDB theo đúng định dạng `baudm/parseq`.

Định dạng LMDB (khớp ``strhub/data/dataset.py::LmdbDataset``)
-----------------------------------------------------------
- khoá ``num-samples``         : chuỗi số nguyên (số mẫu).
- khoá ``image-{idx:09d}``     : bytes ảnh (PNG) — parseq mở lại bằng ``PIL``.
- khoá ``label-{idx:09d}``     : chuỗi nhãn **UTF-8** (ta lưu NFC; config sẽ đặt
  ``data.normalize_unicode: false`` để không mất dấu).
- khoá ``meta-{idx:09d}``      : JSON ``{"serial_number", "drawing_kind"}`` (chỉ trường có
  giá trị) — **của đồ án**, parseq không đọc; ``evaluate`` dùng để truy ngược mẫu về
  serial/ảnh gốc và tách kết quả theo ``drawing_kind``. Đọc bằng :func:`read_meta`.
- ``idx`` bắt đầu từ **1**.

Vị trí (khớp ``strhub/data/module.py::SceneTextDataModule``)
-----------------------------------------------------------
``<DATA_ROOT>/lmdb/train/<name>/data.mdb``  (train_dir = ``<name>``)
``<DATA_ROOT>/lmdb/val/data.mdb``
``<DATA_ROOT>/lmdb/test/<subset>/data.mdb``
``<DATA_ROOT>/lmdb/test/train_sample/data.mdb``  (tập con của train, xem :func:`sample_lmdb`)

CLI
---
    python3 -m trademark_ocr.build_lmdb --subset train --limit 500
    # n mẫu ngẫu nhiên của LMDB train -> lmdb/test/train_sample (evaluate --subset train_sample)
    python3 -m trademark_ocr.build_lmdb --subset train_sample \
        --sample-from data/lmdb/train/trademark --n 2846 --seed 1111
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

import lmdb

from trademark_ocr import DEFAULT_DATA_ROOT


#: subset -> hàm tạo đường dẫn (root, name)
def lmdb_path(data_root: Path | str, subset: str, name: str = "trademark") -> Path:
    root = Path(data_root) / "lmdb"
    if subset == "train":
        return root / "train" / name
    if subset == "val":
        return root / "val"
    # Tập con của train nằm cạnh các tập test: evaluate.lmdb_dir đọc root/test/<subset>.
    if subset == "train_sample":
        return root / "test" / "train_sample"
    if subset.startswith("test"):
        return root / "test" / subset
    raise ValueError(f"subset không hợp lệ: {subset!r}")


#: cột của split CSV được chép vào khoá ``meta-*`` (xem docstring module)
META_FIELDS: tuple[str, ...] = ("serial_number", "drawing_kind")


def read_meta(txn: Any, idx: int) -> dict[str, str]:
    """Đọc khoá ``meta-{idx}``; ``{}`` khi LMDB build trước nhánh 16 (chưa có khoá này)."""
    raw = txn.get(f"meta-{idx:09d}".encode())
    return json.loads(raw.decode("utf-8")) if raw else {}


def split_csv_path(data_root: Path | str, subset: str) -> Path:
    return Path(data_root) / "processed" / f"split_{subset}.csv"


def _resolve_image(path_str: str, data_root: Path) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (data_root / p)


def create_lmdb(
    rows: list[dict[str, str]],
    out_dir: Path | str,
    *,
    data_root: Path | str = DEFAULT_DATA_ROOT,
    map_size: int | None = None,
    commit_every: int = 1000,
) -> dict[str, Any]:
    """Ghi LMDB. Trả ``{out, num_samples, skipped, map_size}``."""
    rows = [r for r in rows if r.get("image_path")]
    if map_size is None:
        map_size = _map_size(
            _resolve_image(r["image_path"], Path(data_root)).stat().st_size
            for r in rows
            if _resolve_image(r["image_path"], Path(data_root)).exists()
        )

    def records() -> Iterator[tuple[str, bytes, dict[str, str]]]:
        for row in rows:
            img = _resolve_image(row["image_path"], Path(data_root))
            if not img.exists():
                continue
            yield (row["word_mark"], img.read_bytes(),
                   {k: row[k] for k in META_FIELDS if row.get(k)})

    written = _write_records(out_dir, records(), map_size=map_size, commit_every=commit_every)
    return {"out": str(out_dir), "num_samples": written,
            "skipped": len(rows) - written, "map_size": map_size}


def _map_size(sizes: Iterable[int]) -> int:
    """Dung lượng tối đa của LMDB: tổng ảnh + 30% chỗ cho khoá/trang, tối thiểu 1 GiB."""
    return max(1 << 30, int(sum(sizes) * 1.3) + (1 << 20))


def _write_records(out_dir: Path | str, records: Iterable[tuple[str, bytes, dict[str, str]]],
                   *, map_size: int, commit_every: int = 1000) -> int:
    """Ghi ``(nhãn, bytes ảnh, meta)`` thành mẫu 1..n; trả số mẫu đã ghi."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    env = lmdb.open(str(out_dir), map_size=map_size, subdir=True, readonly=False)
    written = 0
    # NOTICE:
    # Transaction được quản lý tay, không dùng `with env.begin(write=True) as txn`.
    # Commit theo lô phải mở transaction mới, nhưng `with` chỉ gọi __exit__ của transaction
    # ban đầu → lô cuối + `num-samples` không được commit, LMDB ≥ commit_every mẫu đọc ra 0
    # (REVIEW.md §4.1, tests/test_lmdb.py::test_create_lmdb_commits_tail_after_intermediate_commit).
    #
    # `num-samples` được ghi trong lô CUỐI: nếu dừng giữa chừng, các lô trước đã commit nhưng
    # không có `num-samples` → parseq báo lỗi ngay thay vì đọc một tập thiếu mẫu.
    txn = env.begin(write=True)
    try:
        for label, image, meta in records:
            idx = written + 1
            txn.put(f"image-{idx:09d}".encode(), image)
            txn.put(f"label-{idx:09d}".encode(), label.encode("utf-8"))
            if meta:
                txn.put(f"meta-{idx:09d}".encode(),
                        json.dumps(meta, ensure_ascii=False).encode("utf-8"))
            written += 1
            if commit_every and written % commit_every == 0:
                txn.commit()
                txn = env.begin(write=True)
        txn.put("num-samples".encode(), str(written).encode())
        txn.commit()
    except BaseException:
        txn.abort()
        raise
    finally:
        env.sync()
        env.close()
    return written


def sample_lmdb(src: Path | str, out_dir: Path | str, *, n: int, seed: int = 1111,
                commit_every: int = 1000) -> dict[str, Any]:
    """Chép ``n`` mẫu ngẫu nhiên của LMDB ``src`` sang LMDB mới ``out_dir``.

    Dùng để chấm model trên ảnh **train** (evaluate không augment, model ở chế độ eval) và so
    với val: nếu accuracy trên tập con này cao hơn val thì "loss train > val_loss" chỉ là do
    augment/BatchNorm lúc train, không phải val dễ hơn train.

    Chỉ số chọn = ``random.Random(seed).sample(range(1, N + 1), n)`` xếp tăng, nên cùng seed
    cho cùng tập con; ``n >= N`` thì lấy hết. Mẫu được đánh số lại 1..n, chép nguyên bytes ảnh,
    nhãn và ``meta-*`` (nếu có). ``out_dir/sample_info.json`` ghi nguồn, seed và chỉ số gốc.
    Dừng (``SystemExit``) nếu thiếu nguồn hoặc ``out_dir`` đã có LMDB: ghi chồng sẽ để lại
    khoá thừa và sample_info lệch dữ liệu.
    """
    src, out_dir = Path(src), Path(out_dir)
    if n <= 0:
        raise SystemExit(f"--n phải > 0 (đang là {n})")
    if not (src / "data.mdb").exists():
        raise SystemExit(f"không thấy LMDB nguồn: {src}/data.mdb")
    if (out_dir / "data.mdb").exists():
        raise SystemExit(f"đã có LMDB ở {out_dir} — xoá thư mục này rồi chạy lại")

    env = lmdb.open(str(src), readonly=True, lock=False, readahead=False)
    try:
        with env.begin() as txn:
            total = int(txn.get(b"num-samples") or 0)
            if n >= total:
                picked = list(range(1, total + 1))
            else:
                picked = sorted(random.Random(seed).sample(range(1, total + 1), n))
            # Đọc hết vào bộ nhớ trước khi ghi: ~3k ảnh ≈ 100 MB, và tránh mở hai env cùng lúc.
            records = [(txn.get(f"label-{i:09d}".encode()).decode("utf-8"),
                        bytes(txn.get(f"image-{i:09d}".encode())), read_meta(txn, i))
                       for i in picked]
    finally:
        env.close()

    written = _write_records(out_dir, records, commit_every=commit_every,
                             map_size=_map_size(len(img) for _, img, _ in records))
    info = {"source": str(src), "seed": seed, "requested": n, "source_samples": total,
            "num_samples": written, "indices": picked}
    (out_dir / "sample_info.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"out": str(out_dir), **info}


def iter_lmdb(out_dir: Path | str) -> Iterator[tuple[int, str, bytes]]:
    """Đọc lại LMDB: sinh ``(idx, label, image_bytes)``."""
    env = lmdb.open(str(out_dir), readonly=True, lock=False, readahead=False)
    try:
        with env.begin() as txn:
            n = int(txn.get("num-samples".encode()) or 0)
            for i in range(1, n + 1):
                label = txn.get(f"label-{i:09d}".encode()).decode("utf-8")
                img = txn.get(f"image-{i:09d}".encode())
                yield i, label, img
    finally:
        env.close()


def run(
    subset: str,
    *,
    data_root: Path | str = DEFAULT_DATA_ROOT,
    split_csv: Path | str | None = None,
    out_dir: Path | str | None = None,
    name: str = "trademark",
    limit: int = 0,
    map_size: int | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    data_root = Path(data_root)
    split_csv = Path(split_csv) if split_csv else split_csv_path(data_root, subset)
    out_dir = Path(out_dir) if out_dir else lmdb_path(data_root, subset, name)

    with split_csv.open(encoding="utf-8", newline="") as fh:
        rows = [dict(r) for r in csv.DictReader(fh)]
    if limit:
        rows = rows[:limit]

    res = create_lmdb(rows, out_dir, data_root=data_root, map_size=map_size)
    res.update({"subset": subset, "input": str(split_csv), "requested": len(rows)})
    log(f"[lmdb] {subset}: num_samples={res['num_samples']} "
        f"(yêu cầu {len(rows)}) -> {res['out']}")
    return res


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Đóng gói split -> LMDB đúng định dạng parseq (nhánh 05).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--subset", required=True,
                    choices=["train", "val", "test_us", "test_vn", "train_sample"])
    ap.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    ap.add_argument("--name", default="trademark", help="tên train_dir cho subset=train")
    ap.add_argument("--split-csv", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--map-size", type=int, default=None)
    ap.add_argument("--sample-from", default=None,
                    help="LMDB nguồn để lấy mẫu ngẫu nhiên (chỉ với --subset train_sample)")
    ap.add_argument("--n", type=int, default=2846, help="số mẫu lấy (mặc định = cỡ tập val)")
    ap.add_argument("--seed", type=int, default=1111)
    return ap


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    # train_sample chỉ sinh từ một LMDB có sẵn; ngược lại --sample-from với subset khác sẽ ghi
    # đè lmdb/val hoặc lmdb/test/* thật bằng tập con của train.
    if a.sample_from or a.subset == "train_sample":
        if not (a.sample_from and a.subset == "train_sample"):
            raise SystemExit("--sample-from chỉ dùng với --subset train_sample (và ngược lại)")
        out = Path(a.out) if a.out else lmdb_path(a.data_root, a.subset)
        res = sample_lmdb(a.sample_from, out, n=a.n, seed=a.seed)
        print(f"[lmdb] train_sample: {res['num_samples']}/{res['source_samples']} mẫu "
              f"(seed {a.seed}) -> {res['out']}")
        return 0
    run(a.subset, data_root=a.data_root, split_csv=a.split_csv, out_dir=a.out,
        name=a.name, limit=a.limit, map_size=a.map_size)
    return 0


if __name__ == "__main__":
    sys.exit(main())
