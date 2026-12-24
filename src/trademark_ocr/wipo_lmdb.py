"""Dữ liệu train W1 từ lượt cào toàn kho WIPO Publish IP Vietnam (thí nghiệm W1, 23/12/2026).

Vì sao có module này
--------------------
Train US gần như không có chữ Việt (19/134 lớp, 274 lượt), nên cả 5 model đúng 0% ở các nhãn VN có
chữ chưa học, và T2 (ảnh tổng hợp, 2 epoch) chưa sửa được. Lượt cào WIPO (``wipo_crawl``, xong
23/12/2026) có 992.820 bản ghi kèm thumbnail; sau khi lọc còn khoảng 781.000 mẫu cùng miền với tập
test VN. Module này dựng một tập train con từ đó, đồng thời giữ cho tập test VN 2.000 không bị rò vào:

- **Nhãn**: chữ nhãn đăng ký (``word_mark``) chuẩn hoá NFC, gộp khoảng trắng, **viết HOA** (người
  dùng chốt 23/12/2026: train US toàn chữ HOA và ``parseq_ft`` không bao giờ phát chữ thường). Bỏ nhãn
  rỗng, dài hơn 25 ký tự hoặc có ký tự ngoài bảng 217.
- **Chống rò rỉ** test: bỏ serial của VN 2.000 (gồm bộ 1b), bỏ nhãn trùng khoá (:func:`mark_key`) với
  VN 2.000, và bỏ ảnh trùng hoặc gần trùng ảnh test (:class:`NearDupChecker`).
- **Chọn mẫu**: mỗi khoá nhãn một mẫu; nhãn có chữ Việt hiếm luôn được lấy trước (:func:`order_pools`).
- **Dữ liệu cá nhân**: rows.jsonl có tên chủ đơn (có cá nhân). LMDB chỉ ghi ảnh, nhãn và meta
  ``{source, serial_number}``; không chép chủ đơn hay trường nào khác.

Call stack (CLI)::

    main
      -> build_parser
      -> build                       (lệnh build)
           -> scan_rows -> normalize_label, mark_key
           -> order_pools -> take(.., NearDupChecker)
           -> _write_lmdb
      -> subset_lmdb                 (lệnh subset: lấy n mẫu US từ data/lmdb_cap2048)
      -> make_layout                 (lệnh layout: train/mix/{wipo,us}, val/{us,vn})

Ví dụ::

    python -m trademark_ocr.wipo_lmdb build --run <wipo_crawl>/data/raw/wipo_publish/trademarks/dt=2026-12-17/run=220021 \\
        --out data/w1_wipo/wipo --exclude-csv data/raw/vn_marks.csv --ref-lmdb data/lmdb/test/test_vn \\
        --n-vn 40000 --n-plain 20000 --seed 2312
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import random
import sys
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Sequence

from trademark_ocr.charset import CHARSET_VI

_CHARSET = frozenset(CHARSET_VI)
#: chữ Việt trong bảng ký tự: ký tự ngoài ASCII là chữ cái (bỏ dấu nháy cong ’)
VN_LETTERS = frozenset(c for c in CHARSET_VI if not c.isascii() and c.isalpha())


class WipoError(Exception):
    """Lỗi dữ liệu vào / đích không hợp lệ; CLI in ra stderr và thoát 1."""


@dataclass(frozen=True)
class Candidate:
    """Một mẫu WIPO đủ điều kiện train: serial, nhãn đã chuẩn hoá (HOA, NFC), file ảnh."""

    serial: str
    label: str
    image: Path


def _classify(mark: str | None, max_len: int) -> tuple[str | None, str | None]:
    """(nhãn, None) nếu dùng được, ngược lại (None, lý do: no_mark | too_long | bad_char)."""
    s = " ".join(unicodedata.normalize("NFC", mark or "").split())
    if not s:
        return None, "no_mark"
    # Viết HOA có thể đổi độ dài ("ß" -> "SS") và sinh tổ hợp mới, nên NFC lại rồi mới đo / so bảng.
    s = unicodedata.normalize("NFC", s.upper())
    if len(s) > max_len:
        return None, "too_long"
    if not set(s) <= _CHARSET:
        return None, "bad_char"
    return s, None


def normalize_label(mark: str | None, max_len: int = 25) -> str | None:
    """Chữ nhãn WIPO -> nhãn train; ``None`` nếu rỗng, dài hơn ``max_len`` hoặc có ký tự ngoài bảng.

    Before:
    - "  abc  def ", "vie\\u0323\\u0302t nam" (NFD), "straße"

    After:
    - "ABC DEF", "VIỆT NAM" (NFC), "STRASSE"
    """
    return _classify(mark, max_len)[0]


def mark_key(mark: str) -> str:
    """Khoá khử trùng nhãn, cùng quy tắc với ``fetch_vn``: NFC, bỏ mọi khoảng trắng, viết HOA.

    Before:
    - "Việt  Nam ", "a b\\tc"

    After:
    - "VIỆTNAM", "ABC"
    """
    return "".join(unicodedata.normalize("NFC", mark).split()).upper()


def _image_index(images_dir: Path) -> dict[str, Path]:
    # Ảnh lưu phẳng <serial>.<đuôi> (~992.000 file); một lần scandir rẻ hơn nhiều so với stat từng serial.
    index: dict[str, Path] = {}
    for e in sorted(os.scandir(images_dir), key=lambda e: e.name):
        if e.is_file():
            index.setdefault(e.name.rsplit(".", 1)[0], Path(e.path))
    return index


def scan_rows(rows_jsonl: Path | str, images_dir: Path | str, *, exclude_serials: set[str],
              exclude_keys: set[str], max_len: int = 25) -> tuple[list[Candidate], dict[str, int]]:
    """Đọc ``rows.jsonl`` của một lượt cào, trả các mẫu dùng được (theo thứ tự file) và số hàng bị bỏ.

    Thứ tự xét lý do: không có chữ nhãn -> không có ảnh -> quá dài / ký tự lạ -> serial bị loại ->
    nhãn trùng khoá bị loại. Mỗi hàng chỉ được đếm ở lý do đầu tiên nó chạm.
    """
    index = _image_index(Path(images_dir))
    counts = Counter({k: 0 for k in ("rows", "no_mark", "no_image", "too_long", "bad_char",
                                     "excluded_serial", "excluded_mark", "kept")})
    cands: list[Candidate] = []
    with open(rows_jsonl, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            counts["rows"] += 1
            r = json.loads(line)
            serial = str(r["serial_number"])
            label, reason = _classify(r.get("word_mark"), max_len)
            if reason == "no_mark":
                counts["no_mark"] += 1
            elif serial not in index:
                counts["no_image"] += 1
            elif reason:
                counts[reason] += 1
            elif serial in exclude_serials:
                counts["excluded_serial"] += 1
            elif mark_key(label) in exclude_keys:
                counts["excluded_mark"] += 1
            else:
                counts["kept"] += 1
                cands.append(Candidate(serial, label, index[serial]))
    return cands, dict(counts)


@dataclass
class Pools:
    """Thứ tự lấy mẫu: ``vn`` (nhãn có chữ Việt, nhãn chứa chữ hiếm đứng đầu) và ``plain``."""

    vn: list[Candidate]
    plain: list[Candidate]
    #: chữ Việt có số lượt (trong nhóm vn, sau khử trùng) > 0 và < rare_below, xếp theo mã ký tự
    rare: list[str] = field(default_factory=list)
    #: số mẫu bị bỏ vì trùng khoá nhãn với một mẫu khác
    deduped_away: int = 0


def order_pools(cands: Sequence[Candidate], *, seed: int, rare_below: int) -> Pools:
    """Khử trùng (mỗi khoá nhãn một mẫu, chọn ngẫu nhiên theo seed) rồi xếp thứ tự lấy mẫu.

    Nhãn chứa ít nhất một chữ hiếm đứng trước, xáo trong nhóm; phần còn lại xáo theo sau. Lấy
    ``take(pools.vn, n)`` vì thế luôn giữ hết nhãn có chữ hiếm (khi n đủ lớn).
    """
    rng = random.Random(seed)
    groups: dict[str, list[Candidate]] = {}
    for c in cands:
        groups.setdefault(mark_key(c.label), []).append(c)
    # dict giữ thứ tự khoá xuất hiện đầu tiên -> kết quả chỉ phụ thuộc file vào và seed
    deduped = [g[0] if len(g) == 1 else rng.choice(g) for g in groups.values()]
    vn = [c for c in deduped if any(ch in VN_LETTERS for ch in c.label)]
    plain = [c for c in deduped if not any(ch in VN_LETTERS for ch in c.label)]
    letters = Counter(ch for c in vn for ch in c.label if ch in VN_LETTERS)
    rare = sorted(ch for ch, n in letters.items() if n < rare_below)
    rare_set = set(rare)
    must = [c for c in vn if rare_set & set(c.label)]
    rest = [c for c in vn if not rare_set & set(c.label)]
    rng.shuffle(must)
    rng.shuffle(rest)
    rng.shuffle(plain)
    return Pools(vn=must + rest, plain=plain, rare=rare, deduped_away=len(cands) - len(deduped))


def take(ordered: Iterable[Candidate], n: int,
         check: Callable[[Candidate], str | None] | None = None) -> tuple[list[Candidate], Counter]:
    """Lấy tối đa ``n`` mẫu theo thứ tự, bỏ mẫu mà ``check`` trả lý do; thiếu mẫu thì lấy hết, không lỗi."""
    taken: list[Candidate] = []
    rejected: Counter = Counter()
    if n <= 0:
        return taken, rejected
    for c in ordered:
        reason = check(c) if check else None
        if reason:
            rejected[reason] += 1
            continue
        taken.append(c)
        if len(taken) >= n:
            break
    return taken, rejected


class NearDupChecker:
    """Báo ảnh trùng hoặc gần trùng một ảnh tham chiếu (ảnh tập test VN).

    Hai tiêu chí:

    - trùng từng byte (sha256);
    - cùng tỉ lệ khung (lệch ≤ ``aspect_tol``) và tương quan Pearson giữa hai ảnh xám 32×32
      ≥ ``min_corr``. Bắt được ảnh nén lại hoặc đổi cỡ của cùng một logo.

    Không dùng hash kiểu dHash: rất nhiều nhãn là chữ nhỏ trên nền trắng, mã hash gần như toàn bit 0
    nên các ảnh khác nhau trông "trùng" nhau. Ảnh gần phẳng (độ lệch chuẩn ~0) không có tương quan
    xác định, nên chỉ bị loại khi trùng từng byte.
    """

    _SIZE = 32
    _FLAT = 1e-3

    def __init__(self, ref_images: Iterable[bytes], *, min_corr: float = 0.95, aspect_tol: float = 0.1):
        import numpy as np

        self.min_corr = min_corr
        self.aspect_tol = aspect_tol
        self._sha: set[str] = set()
        vecs, aspects = [], []
        for data in ref_images:
            self._sha.add(hashlib.sha256(data).hexdigest())
            feat = self._features(data)
            if feat is not None and feat[1] is not None:
                aspects.append(feat[0])
                vecs.append(feat[1])
        self._aspects = np.asarray(aspects, dtype=np.float32)
        self._vecs = (np.stack(vecs) if vecs else np.zeros((0, self._SIZE * self._SIZE), dtype=np.float32))

    @classmethod
    def _features(cls, data: bytes):
        """(tỉ lệ rộng/cao, vector xám 32×32 đã trừ trung bình và chuẩn hoá về độ dài 1 | None nếu phẳng);
        ``None`` nếu không đọc được ảnh."""
        import numpy as np
        from PIL import Image

        try:
            with Image.open(io.BytesIO(data)) as im:
                im.load()
                aspect = im.width / im.height
                gray = im.convert("L").resize((cls._SIZE, cls._SIZE), Image.BILINEAR)
        except Exception:  # ảnh hỏng / không phải ảnh: mọi lỗi giải mã của PIL đều coi như nhau
            return None
        v = np.asarray(gray, dtype=np.float32).ravel() / 255.0
        v -= v.mean()
        norm = float(np.linalg.norm(v))
        return aspect, (v / norm if norm > cls._FLAT else None)

    def __call__(self, data: bytes) -> str | None:
        """``"bad_image"`` | ``"near_dup"`` | ``None`` (dùng được)."""
        import numpy as np

        feat = self._features(data)
        if feat is None:
            return "bad_image"
        if hashlib.sha256(data).hexdigest() in self._sha:
            return "near_dup"
        aspect, vec = feat
        if vec is None or not len(self._vecs):
            return None
        close = np.abs(self._aspects - aspect) <= self.aspect_tol * self._aspects
        if not close.any():
            return None
        return "near_dup" if float((self._vecs[close] @ vec).max()) >= self.min_corr else None


def _read_lmdb_images(path: Path | str) -> list[bytes]:
    import lmdb

    env = lmdb.open(str(path), readonly=True, lock=False, readahead=False, meminit=False)
    try:
        with env.begin() as txn:
            raw = txn.get(b"num-samples")
            if raw is None:
                raise WipoError(f"{path}: LMDB thiếu khoá num-samples")
            return [txn.get(f"image-{i:09d}".encode()) for i in range(1, int(raw) + 1)]
    finally:
        env.close()


def _read_exclude_csv(path: Path | str) -> tuple[set[str], set[str]]:
    serials, keys = set(), set()
    with open(path, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            if r.get("serial_number"):
                serials.add(r["serial_number"].strip())
            if r.get("word_mark"):
                keys.add(mark_key(r["word_mark"]))
    return serials, keys


def _refuse_existing(dst: Path) -> None:
    if (dst / "data.mdb").exists():
        raise WipoError(f"đã có LMDB ở {dst}; xoá thư mục cũ nếu muốn dựng lại")


def _write_lmdb(dst: Path, items: Iterable[tuple[bytes, str, bytes | None]], *, size_hint: int,
                commit_every: int = 1000) -> int:
    """Ghi (ảnh, nhãn, meta-json | None) thành LMDB định dạng strhub, trả số mẫu đã ghi.

    ``items`` có thể là generator: mỗi mẫu được ghi rồi bỏ ngay, nên bộ nhớ không tăng theo số mẫu
    (W2 ghi ~586.000 ảnh, ~3,8 GB). ``size_hint`` là tổng byte ước lượng của mọi mẫu, dùng đặt
    ``map_size`` (gấp đôi + 16 MB dư cho cấu trúc B-tree của LMDB). num-samples ghi sau cùng để LMDB
    dựng dở (bị ngắt giữa chừng) bị strhub/evaluate từ chối thay vì đọc thiếu.
    """
    import lmdb

    dst.mkdir(parents=True, exist_ok=True)
    env = lmdb.open(str(dst), map_size=max(1 << 26, 2 * size_hint + (1 << 24)))
    n = 0
    try:
        txn = env.begin(write=True)
        for n, (img, lab, meta) in enumerate(items, 1):
            txn.put(f"image-{n:09d}".encode(), img)
            txn.put(f"label-{n:09d}".encode(), lab.encode("utf-8"))
            if meta is not None:
                txn.put(f"meta-{n:09d}".encode(), meta)
            if n % commit_every == 0:
                txn.commit()
                txn = env.begin(write=True)
        txn.put(b"num-samples", str(n).encode())
        txn.commit()
    finally:
        env.close()
    return n


def build(run_dir: Path | str, out_dir: Path | str, *, exclude_csv: Path | str, ref_lmdbs: Sequence[Path | str],
          n_vn: int, n_plain: int, seed: int, rare_below: int = 700, min_corr: float = 0.95,
          max_len: int = 25, commit_every: int = 1000) -> dict:
    """Dựng LMDB train W1 từ thư mục một lượt cào (``rows.jsonl`` + ``images/``).

    Lấy ``n_vn`` mẫu có chữ Việt và ``n_plain`` mẫu không dấu (thiếu thì lấy hết), bỏ ảnh hỏng và ảnh
    trùng ``ref_lmdbs``. Ảnh giữ nguyên byte thumbnail gốc. Ghi ``stats.json`` cạnh ``data.mdb`` (chỉ
    số đếm, không có nhãn) và trả cùng nội dung đó.
    """
    run_dir, out_dir = Path(run_dir), Path(out_dir)
    _refuse_existing(out_dir)
    excl_serials, excl_keys = _read_exclude_csv(exclude_csv)
    cands, scan = scan_rows(run_dir / "rows.jsonl", run_dir / "images", exclude_serials=excl_serials,
                            exclude_keys=excl_keys, max_len=max_len)
    pools = order_pools(cands, seed=seed, rare_below=rare_below)
    checker = NearDupChecker((img for p in ref_lmdbs for img in _read_lmdb_images(p)), min_corr=min_corr)

    # Hai lượt đọc ảnh: lượt chọn chỉ đọc để kiểm rồi bỏ byte; lượt ghi đọc lại từng ảnh. Giữ byte của
    # mọi mẫu đã chọn (bản W1) cần ~3,8 GB RAM khi W2 lấy cả kho; đọc lại tốn thêm I/O nhưng ảnh nhỏ
    # (~6,5 KB) và đã nằm trong page cache của lượt chọn.
    def check(c: Candidate) -> str | None:
        return checker(c.image.read_bytes())

    vn, rej_vn = take(pools.vn, n_vn, check)
    plain, rej_plain = take(pools.plain, n_plain, check)
    items = vn + plain
    random.Random(seed + 1).shuffle(items)  # trộn hai nhóm; strhub cũng xáo, đây chỉ để file tái lập được
    size_hint = sum(c.image.stat().st_size + len(c.label.encode()) + 64 for c in items)  # 64 ~ meta-json
    _write_lmdb(out_dir, ((c.image.read_bytes(), c.label,
                           json.dumps({"source": "wipo", "serial_number": c.serial}).encode()) for c in items),
                size_hint=size_hint, commit_every=commit_every)
    letters = Counter(ch for c in items for ch in c.label if ch in VN_LETTERS)
    stats = {
        "n": len(items), "n_vn": len(vn), "n_plain": len(plain), "seed": seed, "rare_below": rare_below,
        "min_corr": min_corr, "max_len": max_len, "scan": scan, "deduped_away": pools.deduped_away,
        "pool_vn": len(pools.vn), "pool_plain": len(pools.plain), "rare_letters": pools.rare,
        "rejected": dict(rej_vn + rej_plain), "n_ref_images": len(checker._sha),
        "vn_letter_counts": dict(sorted(letters.items())), "run_dir": str(run_dir),
    }
    (out_dir / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return stats


def subset_lmdb(src: Path | str, dst: Path | str, *, n: int, seed: int, commit_every: int = 1000) -> dict:
    """Chép ``n`` mẫu ngẫu nhiên (theo seed) của LMDB ``src`` sang ``dst``, giữ nguyên byte ảnh/nhãn/meta."""
    import lmdb

    dst = Path(dst)
    _refuse_existing(dst)
    env = lmdb.open(str(src), readonly=True, lock=False, readahead=False, meminit=False)
    try:
        with env.begin() as txn:
            raw = txn.get(b"num-samples")
            if raw is None:
                raise WipoError(f"{src}: LMDB thiếu khoá num-samples")
            total = int(raw)
            if n > total:
                raise WipoError(f"{src}: chỉ có {total} mẫu, không lấy được {n}")
            # thứ tự tăng dần theo chỉ số nguồn: đọc tuần tự nhanh hơn, strhub xáo lại khi train
            idx = sorted(random.Random(seed).sample(range(1, total + 1), n))
            items = [(txn.get(f"image-{i:09d}".encode()), txn.get(f"label-{i:09d}".encode()).decode("utf-8"),
                      txn.get(f"meta-{i:09d}".encode())) for i in idx]
    finally:
        env.close()
    size_hint = sum(len(img) + len(lab.encode()) + len(meta or b"") for img, lab, meta in items)
    _write_lmdb(dst, items, size_hint=size_hint, commit_every=commit_every)
    return {"n": n, "src_total": total}


def make_layout(root: Path | str, *, wipo: Path | str, us: Path | str, val_us: Path | str,
                val_vn: Path | str) -> dict:
    """Bố cục strhub cho W1 bằng symlink tuyệt đối: ``lmdb/train/mix/{wipo,us}``, ``lmdb/val/{us,vn}``."""
    root = Path(root)
    if (root / "lmdb").exists():
        raise WipoError(f"đã có {root / 'lmdb'}; xoá nếu muốn dựng lại")
    links = {Path("train/mix/wipo"): wipo, Path("train/mix/us"): us, Path("val/us"): val_us, Path("val/vn"): val_vn}
    # Kiểm hết đích trước khi tạo gì, để lỗi không để lại bố cục dở.
    for target in links.values():
        if not (Path(target) / "data.mdb").exists():
            raise WipoError(f"không thấy LMDB ở {target}")
    for rel, target in links.items():
        link = root / "lmdb" / rel
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(Path(target).resolve(), target_is_directory=True)
    return {"root": str(root / "lmdb"), "links": len(links)}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m trademark_ocr.wipo_lmdb", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="dựng LMDB train từ một lượt cào WIPO")
    b.add_argument("--run", required=True, help="thư mục run=... có rows.jsonl và images/")
    b.add_argument("--out", required=True)
    b.add_argument("--exclude-csv", required=True, help="CSV có serial_number, word_mark cần loại (VN 2.000)")
    b.add_argument("--ref-lmdb", action="append", default=[], help="LMDB ảnh test để loại ảnh trùng (lặp được)")
    b.add_argument("--n-vn", type=int, required=True)
    b.add_argument("--n-plain", type=int, required=True)
    b.add_argument("--seed", type=int, required=True)
    b.add_argument("--rare-below", type=int, default=700)
    b.add_argument("--min-corr", type=float, default=0.95)
    s = sub.add_parser("subset", help="lấy n mẫu ngẫu nhiên của một LMDB")
    s.add_argument("--src", required=True)
    s.add_argument("--dst", required=True)
    s.add_argument("--n", type=int, required=True)
    s.add_argument("--seed", type=int, required=True)
    lay = sub.add_parser("layout", help="dựng bố cục train/mix + val bằng symlink")
    lay.add_argument("--root", required=True)
    for name in ("wipo", "us", "val-us", "val-vn"):
        lay.add_argument(f"--{name}", required=True)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    try:
        if a.cmd == "build":
            res = build(a.run, a.out, exclude_csv=a.exclude_csv, ref_lmdbs=a.ref_lmdb, n_vn=a.n_vn,
                        n_plain=a.n_plain, seed=a.seed, rare_below=a.rare_below, min_corr=a.min_corr)
            res = {k: v for k, v in res.items() if k != "vn_letter_counts"}
        elif a.cmd == "subset":
            res = subset_lmdb(a.src, a.dst, n=a.n, seed=a.seed)
        else:
            res = make_layout(a.root, wipo=a.wipo, us=a.us, val_us=a.val_us, val_vn=a.val_vn)
    except WipoError as exc:
        print(f"[wipo_lmdb] lỗi: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(res, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
