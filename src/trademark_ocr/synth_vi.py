"""Nhánh 31 — thí nghiệm T2: ảnh chữ Việt tổng hợp, đủ mẫu cho từng chữ có dấu.

Vì sao (sổ ghi nhận 22/12/2026, mục 3): train US (51.230 nhãn) chỉ có 19/134 chữ Việt, 115 chữ
chưa từng xuất hiện; 1.000 nhãn VN thật cho mỗi chữ 1–9 lượt. Kết quả: model gần như không bao giờ
phát ra chữ có dấu (``parseq_ft`` phát 11 chữ Việt trên 2.998 cần ở VN 2.000), kể cả sau C/C2.

Cách làm:

* :func:`make_labels` sinh nhãn từ âm tiết ghép theo luật (phụ âm đầu + nguyên âm + âm cuối). Mỗi
  âm tiết nhắm vào chữ Việt đang ít lượt nhất, nên cả 67 chữ (đ + 66 nguyên âm có dấu) phủ đều.
  Không dùng nhãn thật, không tải dữ liệu ngoài. Nhãn viết HOA, giữ dấu — cùng quy ước USPTO mà
  model đã học (bài học C2: nhãn hoa/thường lẫn lộn làm model quên US).
* Chữ vẽ lên ảnh có ba kiểu: HOA, Hoa đầu từ, thường (ảnh nhãn hiệu thật có chữ thường).
* :func:`render_text` vẽ bằng font hỗ trợ tiếng Việt, màu/nền/đệm/nghiêng/mờ ngẫu nhiên;
  :func:`build` nén JPEG và ghi LMDB đúng định dạng parseq kèm ``stats.json`` (số lượt từng chữ).
* :func:`make_mix_layout` dựng ``<root>/lmdb/train/mix/{us,synth}`` và ``<root>/lmdb/val`` bằng
  symlink để train trên US + tổng hợp mà không chép 2,1 GB LMDB US; val chỉ có US nên VN 2.000
  vẫn là tập test zero-shot sạch.

CLI::

    python3 -m trademark_ocr.synth_vi build --out data/t2_synth/synth_train --n 20000 --seed 2212
    python3 -m trademark_ocr.synth_vi layout --root data/t2_synth \\
        --us-train data/lmdb/train/trademark --synth-train data/t2_synth/synth_train --us-val data/lmdb/val
"""

from __future__ import annotations

import argparse
import io
import json
import random
import statistics
import subprocess
import sys
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from trademark_ocr.charset import CHARSET_VI

#: 67 chữ Việt viết thường ngoài ASCII: đ + ă â ê ô ơ ư + 12 nguyên âm × 5 thanh
VN_LOWER: tuple[str, ...] = tuple(c for c in CHARSET_VI if not c.isascii() and c.islower())
_VN_VOWELS = tuple(c for c in VN_LOWER if c != "đ")
_ASCII_VOWELS = tuple("aeiouy")
# Phụ âm đầu / âm cuối tiếng Việt (rút gọn). "đ" không nằm ở đây: nó được chọn khi "đ" là chữ đang
# thiếu lượt nhất, để số lượt của "đ" cũng được cân bằng như các nguyên âm.
_ONSETS = ("", "b", "c", "ch", "d", "g", "h", "k", "kh", "l", "m", "n", "ng", "nh", "ph", "qu",
           "r", "s", "t", "th", "tr", "v", "x")
_CODAS = ("", "", "", "c", "ch", "m", "n", "ng", "nh", "p", "t", "i", "o", "u", "y")
_STYLES = ("upper", "title", "lower")
_STYLE_WEIGHTS = (2, 1, 1)


class SynthError(Exception):
    """Lỗi đầu vào/đầu ra; CLI in ra stderr và thoát 1."""


@dataclass(frozen=True)
class Item:
    """Một mẫu tổng hợp: ``label`` (HOA, NFC, ghi vào LMDB), ``style``, ``text`` (chữ vẽ lên ảnh)."""

    label: str
    style: str
    text: str


def _nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def _syllable(rng: random.Random, target: str) -> str:
    if target == "đ":
        onset, vowel = "đ", rng.choice(_VN_VOWELS + _ASCII_VOWELS)
    else:
        onset, vowel = rng.choice(_ONSETS), target
    return onset + vowel + rng.choice(_CODAS)


def make_labels(n: int, *, seed: int, max_len: int = 25) -> list[Item]:
    """Sinh ``n`` mẫu, tất định theo ``seed``.

    Mỗi âm tiết nhắm vào chữ Việt có ít lượt nhất tính tới lúc đó (hoà thì chọn ngẫu nhiên), nên
    chữ hiếm như ỹ, ỵ, ẳ có cùng lượng mẫu với chữ thường gặp.

    Before:
    - seed 1, nhãn thứ nhất
    After:
    - Item(label="NGHỸT KHẲ", style="title", text="Nghỹt Khẳ")  (ví dụ hình dạng, không phải giá trị thật)
    """
    rng = random.Random(seed)
    counts: Counter[str] = Counter({c: 0 for c in VN_LOWER})
    items: list[Item] = []
    while len(items) < n:
        k = rng.choices((1, 2, 3, 4), weights=(2, 4, 3, 1))[0]
        delta: Counter[str] = Counter()
        parts = []
        for _ in range(k):
            # Ưu tiên chữ ít lượt nhất, tính cả lượt đã dùng trong nhãn đang dựng (delta).
            target = min(VN_LOWER, key=lambda c: (counts[c] + delta[c], rng.random()))
            syl = _syllable(rng, target)
            delta.update(c for c in syl if c in counts)
            parts.append(syl)
        if rng.random() < 0.1:   # đôi khi có số hoặc ký hiệu như nhãn hiệu thật
            parts.insert(rng.randrange(len(parts) + 1), rng.choice(("&", "-", str(rng.randint(1, 999)))))
        lower = _nfc(" ".join(parts))
        label = _nfc(lower.upper())
        if len(label) > max_len:
            continue                 # bỏ nhãn quá dài, không cộng lượt của nó
        counts.update(delta)
        style = rng.choices(_STYLES, weights=_STYLE_WEIGHTS)[0]
        text = {"upper": label, "title": _nfc(lower.title()), "lower": lower}[style]
        items.append(Item(label=label, style=style, text=text))
    return items


def _luminance(rgb: tuple[int, int, int]) -> float:
    r, g, b = (v / 255 for v in rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _colors(rng: random.Random) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """(nền, chữ) ngẫu nhiên, chênh độ sáng ≥ 0,5 để chữ luôn đọc được."""
    while True:
        bg = tuple(rng.randint(0, 255) for _ in range(3))
        fg = tuple(rng.randint(0, 255) for _ in range(3))
        if abs(_luminance(bg) - _luminance(fg)) >= 0.5:
            return bg, fg  # type: ignore[return-value]


def render_text(text: str, font_path: str | Path, *, seed: int):
    """Vẽ ``text`` thành ảnh RGB một dòng: cỡ chữ 28–56 px, đệm, màu ngẫu nhiên; 30% nghiêng ±3°,
    30% làm mờ nhẹ."""
    from PIL import Image, ImageDraw, ImageFilter, ImageFont

    rng = random.Random(seed)
    font = ImageFont.truetype(str(font_path), rng.randint(28, 56))
    left, top, right, bottom = font.getbbox(text)
    pad_x, pad_y = rng.randint(4, 24), rng.randint(4, 16)
    bg, fg = _colors(rng)
    im = Image.new("RGB", (right - left + 2 * pad_x, bottom - top + 2 * pad_y), bg)
    # Trừ left/top của bbox: dấu trên chữ HOA (Ế, Ỹ) nằm cao hơn đường cơ sở, không được bị cắt.
    ImageDraw.Draw(im).text((pad_x - left, pad_y - top), text, font=font, fill=fg)
    if rng.random() < 0.3:
        im = im.rotate(rng.uniform(-3, 3), resample=Image.BICUBIC, expand=True, fillcolor=bg)
    if rng.random() < 0.3:
        im = im.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.0)))
    return im


def encode_jpeg(im, quality: int) -> bytes:
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality)
    return buf.getvalue()


def font_supports(font_path: str | Path, chars: str) -> bool:
    """Font có glyph cho mọi ký tự (trừ khoảng trắng) không: so mặt nạ từng ký tự với mặt nạ của
    một ký tự chắc chắn thiếu (vùng riêng U+E000) — ký tự thiếu glyph vẽ ra đúng ô .notdef đó."""
    from PIL import ImageFont

    font = ImageFont.truetype(str(font_path), 32)
    missing = font.getmask("\ue000")
    sig_missing = (missing.size, bytes(missing))
    for ch in set(chars) - {" "}:
        m = font.getmask(ch)
        if (m.size, bytes(m)) == sig_missing:
            return False
    return True


def find_fonts() -> list[str]:
    """Font hệ thống hỗ trợ tiếng Việt (``fc-list :lang=vi``) có đủ glyph cho 134 chữ Việt."""
    out = subprocess.run(["fc-list", ":lang=vi", "file"], capture_output=True, text=True, check=True).stdout
    paths = sorted({line.split(":")[0].strip() for line in out.splitlines() if line.strip()})
    need = "".join(VN_LOWER) + "".join(VN_LOWER).upper()
    return [p for p in paths if p.lower().endswith((".ttf", ".otf")) and font_supports(p, need)]


def build(out_dir: Path | str, *, n: int, seed: int, fonts: Sequence[str | Path],
          quality: tuple[int, int] = (60, 95), commit_every: int = 1000) -> dict:
    """Ghi LMDB ``n`` ảnh tổng hợp vào ``out_dir`` + ``stats.json``. Trả thống kê."""
    import lmdb

    out_dir = Path(out_dir)
    if (out_dir / "data.mdb").exists():
        raise SynthError(f"{out_dir} đã có LMDB (data.mdb); chọn thư mục khác hoặc tự xoá trước")
    if not fonts:
        raise SynthError("không có font nào")
    items = make_labels(n, seed=seed)
    rng = random.Random(seed + 1)          # luồng ngẫu nhiên riêng cho phần vẽ, tách khỏi nhãn
    out_dir.mkdir(parents=True, exist_ok=True)
    env = lmdb.open(str(out_dir), map_size=max(1 << 28, n * 64 * 1024))
    heights, widths = [], []
    # Transaction quản lý tay, num-samples ghi ở lô CUỐI (cùng quy ước build_lmdb.create_lmdb).
    txn = env.begin(write=True)
    try:
        for i, it in enumerate(items, start=1):
            font = Path(fonts[rng.randrange(len(fonts))])
            im = render_text(it.text, font, seed=rng.randrange(2 ** 31))
            widths.append(im.width); heights.append(im.height)
            txn.put(f"image-{i:09d}".encode(), encode_jpeg(im, rng.randint(*quality)))
            txn.put(f"label-{i:09d}".encode(), it.label.encode("utf-8"))
            meta = {"source": "synth_vi", "font": font.name, "style": it.style}
            txn.put(f"meta-{i:09d}".encode(), json.dumps(meta, ensure_ascii=False).encode("utf-8"))
            if commit_every and i % commit_every == 0:
                txn.commit()
                txn = env.begin(write=True)
        txn.put(b"num-samples", str(len(items)).encode())
        txn.commit()
    except BaseException:
        txn.abort()
        raise
    finally:
        env.sync()
        env.close()
    vn_upper = [c.upper() for c in VN_LOWER]
    cnt = Counter(c for it in items for c in it.label if c in vn_upper)
    per = [cnt[c] for c in vn_upper]
    stats = {"n": len(items), "seed": seed, "fonts": sorted({Path(f).name for f in fonts}),
             "styles": dict(Counter(it.style for it in items)),
             "vn_letter_counts": {c: cnt[c] for c in vn_upper},
             "vn_letter_min": min(per), "vn_letter_max": max(per),
             "median_size": [statistics.median(widths), statistics.median(heights)]}
    (out_dir / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return stats


def make_mix_layout(root: Path | str, *, us_train: Path | str, synth_train: Path | str,
                    us_val: Path | str) -> Path:
    """Dựng ``<root>/lmdb/train/mix/{us,synth}`` và ``<root>/lmdb/val`` bằng symlink tuyệt đối.

    strhub ``build_tree_dataset`` tìm ``**/data.mdb`` bằng ``glob`` (đi qua symlink thư mục) và
    gộp thành ConcatDataset, nên run thấy US + tổng hợp như một tập train.
    """
    root = Path(root)
    lm = root / "lmdb"
    if lm.exists():
        raise SynthError(f"{lm} đã có; không dựng đè bố cục của run khác")
    srcs = {"us": Path(us_train), "synth": Path(synth_train), "val": Path(us_val)}
    for name, p in srcs.items():
        if not (p / "data.mdb").exists():
            raise SynthError(f"{name}: {p} không có data.mdb")
    (lm / "train" / "mix").mkdir(parents=True)
    (lm / "train" / "mix" / "us").symlink_to(srcs["us"].resolve(), target_is_directory=True)
    (lm / "train" / "mix" / "synth").symlink_to(srcs["synth"].resolve(), target_is_directory=True)
    (lm / "val").symlink_to(srcs["val"].resolve(), target_is_directory=True)
    return lm


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="sinh LMDB ảnh tổng hợp")
    b.add_argument("--out", required=True)
    b.add_argument("--n", type=int, required=True)
    b.add_argument("--seed", type=int, required=True)
    b.add_argument("--font", action="append", default=None,
                   help="đường dẫn font (lặp lại được); bỏ trống = mọi font hệ thống đủ glyph tiếng Việt")
    lay = sub.add_parser("layout", help="dựng bố cục LMDB train/mix + val bằng symlink")
    lay.add_argument("--root", required=True)
    lay.add_argument("--us-train", required=True)
    lay.add_argument("--synth-train", required=True)
    lay.add_argument("--us-val", required=True)
    return ap


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    try:
        if a.cmd == "build":
            fonts = a.font or find_fonts()
            stats = build(a.out, n=a.n, seed=a.seed, fonts=fonts)
            # Nhãn tổng hợp không phải dữ liệu thật, nhưng vẫn chỉ in số đếm cho gọn log.
            print(json.dumps({k: stats[k] for k in ("n", "seed", "fonts", "styles", "vn_letter_min",
                                                    "vn_letter_max", "median_size")}, ensure_ascii=False))
        else:
            lm = make_mix_layout(a.root, us_train=a.us_train, synth_train=a.synth_train, us_val=a.us_val)
            print(f"[synth_vi] bố cục: {lm}")
    except SynthError as exc:
        print(f"[synth_vi] lỗi: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
