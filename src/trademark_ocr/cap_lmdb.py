"""Nhánh 32: bản sao LMDB, chỉ thu những ảnh có cạnh dài quá ``max_side`` (sửa lỗi OOM khi train).

Sự cố ngày 22/12/2026, thí nghiệm K train trên ``data/lmdb/train/trademark``:

* LMDB có ảnh cực lớn. Ảnh lớn nhất 19.565×8.161 px (160 Mpx), 71 ảnh trên 50 Mpx, 695 ảnh trên
  4 Mpx, trong khi trung vị chỉ 0,15 Mpx.
* strhub ``SceneTextDataModule.get_transform`` chạy ``rand_augment_transform()`` TRƯỚC ``Resize``, nên
  mỗi phép biến đổi sao chép cả bức ảnh gốc. Đo được: 4 ảnh lớn nhất qua augment đẩy một tiến trình
  lên 5,65 GB (thu về cạnh 2.048 trước thì còn 1,7 GB). Kernel OOM-killer đã giết một
  ``pt_data_worker`` đang chiếm 7,96 GB RAM ẩn danh.
* Không sửa ``third_party/parseq`` (phụ thuộc ngoài, không được đụng). Thay vào đó dựng một bản sao
  LMDB: ảnh có cạnh dài > ``max_side`` được ``convert("RGB")`` (đúng cách ``LmdbDataset`` đọc ảnh), thu
  giữ tỉ lệ bằng LANCZOS, rồi lưu PNG (không mất dữ liệu). Mọi ảnh khác chép nguyên từng byte. Nhãn,
  meta và thứ tự mẫu giữ nguyên, nên run đang dở có thể resume trên bản sao.

Mọi model đều resize về 32×128 hoặc 50×200, nên ảnh đã thu cho ra đầu vào gần như y hệt. Phần khác
duy nhất là cường độ augment theo pixel (vd bán kính blur) trên khoảng 1,4% số ảnh.

CLI::

    python3 -m trademark_ocr.cap_lmdb --src data/lmdb/train/trademark \\
        --dst data/lmdb_cap2048/train/trademark --max-side 2048
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path
from typing import Any

import lmdb
from PIL import Image


class CapError(Exception):
    """Lỗi đầu vào/đầu ra; ``main`` in ra stderr và thoát 1."""


def cap_image(data: bytes, *, max_side: int) -> tuple[bytes, tuple[int, int], tuple[int, int]] | None:
    """Ảnh có cạnh dài > ``max_side``: trả ``(png_bytes, cỡ cũ, cỡ mới)``. Ảnh không vượt ngưỡng: ``None``.

    Before:
    - PNG 3000×1000, max_side 2048
    After:
    - PNG RGB 2048×683
    """
    im = Image.open(io.BytesIO(data))      # mở lười: chỉ đọc header, chưa giải nén
    w, h = im.size
    if max(w, h) <= max_side:
        return None
    scale = max_side / max(w, h)
    new = (max(1, round(w * scale)), max(1, round(h * scale)))
    # ImageFile.draft(): JPEG có thể giải nén thẳng ở cỡ nhỏ hơn (1/2, 1/4, 1/8), đỡ RAM với ảnh khổng lồ.
    im.draft("RGB", new)
    out = im.convert("RGB").resize(new, Image.LANCZOS)
    buf = io.BytesIO()
    out.save(buf, "PNG")
    return buf.getvalue(), (w, h), out.size


def run(src: Path | str, dst: Path | str, *, max_side: int = 2048, commit_every: int = 1000) -> dict[str, Any]:
    """Dựng LMDB ``dst`` từ ``src``. Trả tóm tắt chỉ gồm số đếm (không có nhãn)."""
    src, dst = Path(src), Path(dst)
    if not (src / "data.mdb").exists():
        raise CapError(f"nguồn {src} không có data.mdb")
    if (dst / "data.mdb").exists():
        raise CapError(f"đích {dst} đã có LMDB (data.mdb); chọn thư mục khác hoặc tự xoá trước")
    # Ảnh tới 160 Mpx vượt ngưỡng chống "decompression bomb" của PIL (89 Mpx cảnh báo, 179 Mpx lỗi).
    # Công cụ này cố ý xử lý đúng các ảnh đó, nên tắt ngưỡng trong phạm vi lời gọi rồi trả lại.
    old_limit = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = None
    env_in = lmdb.open(str(src), readonly=True, lock=False, readahead=False)
    try:
        with env_in.begin() as txn_in:
            raw_n = txn_in.get(b"num-samples")
            if raw_n is None:
                raise CapError(f"nguồn {src} không có num-samples (LMDB dựng dở hoặc không phải của parseq)")
            n = int(raw_n)
            dst.mkdir(parents=True, exist_ok=True)
            env_out = lmdb.open(str(dst), map_size=max(1 << 28, env_in.info()["map_size"]))
            capped = 0
            bytes_before = bytes_after = 0
            # Transaction quản lý tay, num-samples ghi ở lô CUỐI: cùng quy ước với
            # build_lmdb.create_lmdb, dừng giữa chừng thì đích thiếu num-samples và parseq báo lỗi.
            txn = env_out.begin(write=True)
            try:
                for i in range(1, n + 1):
                    img = txn_in.get(f"image-{i:09d}".encode())
                    res = cap_image(img, max_side=max_side)
                    if res is not None:
                        new_bytes, (w0, h0), (w1, h1) = res
                        # Log, một dòng cho mỗi ảnh thật sự bị đổi (chỉ chỉ số mẫu + cỡ, không nhãn).
                        print(f"[CAP] mẫu {i}: {w0}x{h0} -> {w1}x{h1} (cạnh dài > {max_side}), "
                              f"{len(img)} -> {len(new_bytes)} byte", file=sys.stderr)
                        capped += 1
                        bytes_before += len(img)
                        bytes_after += len(new_bytes)
                        img = new_bytes
                    txn.put(f"image-{i:09d}".encode(), img)
                    txn.put(f"label-{i:09d}".encode(), txn_in.get(f"label-{i:09d}".encode()))
                    meta = txn_in.get(f"meta-{i:09d}".encode())
                    if meta is not None:
                        txn.put(f"meta-{i:09d}".encode(), meta)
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
        Image.MAX_IMAGE_PIXELS = old_limit
    return {"src": str(src), "dst": str(dst), "max_side": max_side, "n": n, "capped": capped,
            "kept": n - capped, "capped_bytes_before": bytes_before, "capped_bytes_after": bytes_after}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--src", required=True, help="thư mục LMDB nguồn (có data.mdb)")
    ap.add_argument("--dst", required=True, help="thư mục LMDB đích (chưa có data.mdb)")
    ap.add_argument("--max-side", type=int, default=2048, help="cạnh dài tối đa, px; ảnh lớn hơn mới bị thu")
    return ap


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    try:
        summary = run(a.src, a.dst, max_side=a.max_side)
    except CapError as exc:
        print(f"[cap_lmdb] lỗi: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
