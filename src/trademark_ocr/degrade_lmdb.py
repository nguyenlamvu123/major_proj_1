"""Nhánh 30 — thí nghiệm T1: thu ảnh một LMDB về cỡ và kiểu nén của thumbnail WIPO.

Câu hỏi: ảnh VN (thumbnail WIPO, nằm trong khung 200×200, JPEG quality 75, trung vị ~3,9 KB)
có phải một nguyên nhân làm accuracy VN thấp không? Cách trả lời: dựng bản test US với ảnh
thu về đúng kiểu đó, chấm lại cùng checkpoint, so từng mẫu với bản gốc. Nếu accuracy US gần
như không đổi thì cỡ ảnh WIPO không phải nguyên nhân (mọi model đều resize về 32×128).

Thông số mặc định đo trên 400 ảnh đầu của ``data/raw/images_vn`` ngày 22/12/2026: 400/400 là
JPEG, quality ước lượng từ bảng lượng tử = 75; rộng tối đa 200, cao tối đa 200.

Mỗi ảnh: ``Image.convert("RGB")`` (đúng cách ``strhub`` ``LmdbDataset`` đọc ảnh, nên model thấy
cùng nội dung như ảnh gốc), thu sao cho cạnh dài ≤ ``box`` (giữ tỉ lệ, không phóng to, LANCZOS),
nén JPEG ``quality``. Nhãn, meta, thứ tự mẫu giữ nguyên.

CLI::

    python3 -m trademark_ocr.degrade_lmdb --src data/lmdb/test/test_us \
        --dst data/t1_wipo200/lmdb/test/test_us --box 200 --quality 75
"""

from __future__ import annotations

import argparse
import io
import json
import statistics
import sys
from pathlib import Path
from typing import Any

import lmdb
from PIL import Image


class DegradeError(Exception):
    """Lỗi đầu vào/đầu ra; ``main`` in ra stderr và thoát 1."""


def degrade_image(data: bytes, *, box: int = 200, quality: int = 75) -> tuple[bytes, tuple[int, int], bool]:
    """Ảnh (bytes bất kỳ định dạng PIL đọc được) → ``(jpeg_bytes, (w, h) mới, có thu nhỏ không)``.

    Before:
    - PNG 600×250, box 200
    After:
    - JPEG 200×83 (cạnh dài về 200, cạnh còn lại làm tròn, tối thiểu 1 px)
    """
    im = Image.open(io.BytesIO(data)).convert("RGB")
    w, h = im.size
    resized = max(w, h) > box
    if resized:
        scale = box / max(w, h)
        # round() rồi chặn dưới 1: ảnh rất dẹt (1000×3) không được ra cạnh 0 px.
        im = im.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality)
    return buf.getvalue(), im.size, resized


def run(src: Path | str, dst: Path | str, *, box: int = 200, quality: int = 75,
        commit_every: int = 1000) -> dict[str, Any]:
    """Dựng LMDB ``dst`` từ ``src``. Trả tóm tắt chỉ gồm số đếm/kích thước (không nhãn)."""
    src, dst = Path(src), Path(dst)
    if not (src / "data.mdb").exists():
        raise DegradeError(f"nguồn {src} không có data.mdb")
    if (dst / "data.mdb").exists():
        # Không bao giờ ghi đè: gõ nhầm --dst vào data/lmdb/test/... là phá bộ test thật.
        raise DegradeError(f"đích {dst} đã có LMDB (data.mdb); chọn thư mục khác hoặc tự xoá trước")
    env_in = lmdb.open(str(src), readonly=True, lock=False, readahead=False)
    try:
        with env_in.begin() as txn_in:
            raw_n = txn_in.get(b"num-samples")
            if raw_n is None:
                raise DegradeError(f"nguồn {src} không có num-samples (LMDB dựng dở hoặc không phải của parseq)")
            n = int(raw_n)
            dst.mkdir(parents=True, exist_ok=True)
            env_out = lmdb.open(str(dst), map_size=max(1 << 28, env_in.info()["map_size"]))
            stats = {"w0": [], "h0": [], "w1": [], "h1": [], "bytes": [], "resized": 0}
            # Transaction quản lý tay, num-samples ghi ở lô CUỐI — cùng quy ước với
            # build_lmdb.create_lmdb: dừng giữa chừng thì đích thiếu num-samples và parseq báo lỗi.
            txn = env_out.begin(write=True)
            try:
                for i in range(1, n + 1):
                    img = txn_in.get(f"image-{i:09d}".encode())
                    w0, h0 = Image.open(io.BytesIO(img)).size
                    out, (w1, h1), resized = degrade_image(img, box=box, quality=quality)
                    txn.put(f"image-{i:09d}".encode(), out)
                    txn.put(f"label-{i:09d}".encode(), txn_in.get(f"label-{i:09d}".encode()))
                    meta = txn_in.get(f"meta-{i:09d}".encode())
                    if meta is not None:
                        txn.put(f"meta-{i:09d}".encode(), meta)
                    for k, v in (("w0", w0), ("h0", h0), ("w1", w1), ("h1", h1), ("bytes", len(out))):
                        stats[k].append(v)
                    stats["resized"] += resized
                    if commit_every and i % commit_every == 0:
                        txn.commit()
                        txn = env_out.begin(write=True)
                txn.put(b"num-samples", str(n).encode())
                txn.commit()
            except BaseException:
                txn.abort()
                raise
            finally:
                env_out.sync()
                env_out.close()
    finally:
        env_in.close()
    med = (lambda xs: statistics.median(xs) if xs else None)
    return {"src": str(src), "dst": str(dst), "box": box, "quality": quality, "n": n,
            "resized": stats["resized"], "kept_size": n - stats["resized"],
            "median_size_before": [med(stats["w0"]), med(stats["h0"])],
            "median_size_after": [med(stats["w1"]), med(stats["h1"])],
            "median_bytes_after": med(stats["bytes"])}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--src", required=True, help="thư mục LMDB nguồn (có data.mdb)")
    ap.add_argument("--dst", required=True, help="thư mục LMDB đích (chưa có data.mdb)")
    ap.add_argument("--box", type=int, default=200, help="cạnh dài tối đa, px (thumbnail WIPO: 200)")
    ap.add_argument("--quality", type=int, default=75, help="JPEG quality (thumbnail WIPO: 75)")
    return ap


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    try:
        summary = run(a.src, a.dst, box=a.box, quality=a.quality)
    except DegradeError as exc:
        print(f"[degrade_lmdb] lỗi: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
