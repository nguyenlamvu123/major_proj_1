"""EDA nhãn của bộ dữ liệu thật (split CSV): thành phần chữ hoa/thường, dấu, độ dài, nguồn, ngày.

Trả lời câu hỏi ở buổi checkpoint 1 "thị trường đăng ký? ngôn ngữ nhãn?" bằng số liệu của
chính các tập đem train/test, thay vì bản thử nghiệm 5.000 ảnh ở nhánh 06.

Đầu vào: ``<DATA_ROOT>/processed/split_<tập>.csv`` (cột ``word_mark``; ``publication_date`` và
``drawing_kind`` nếu có). Đầu ra: ``label_stats.md`` (dán thẳng vào báo cáo, số kiểu Việt Nam)
và ``label_stats.json`` cạnh nó.

Có thể đọc thẳng LMDB (không cần split CSV đầy đủ) bằng ``--from-lmdb``; khi đó ``drawing_kind``
lấy từ khoá ``meta-*`` do :mod:`trademark_ocr.build_lmdb` ghi, còn ``publication_date`` không có
nên cột ngày để "–". Dùng cách này khi chỉ có LMDB đầy đủ trên máy chấm.

CLI
---
    python3 -m trademark_ocr.label_stats --data-root data --out reports/label_stats.md
    python3 -m trademark_ocr.label_stats --from-lmdb --lmdb-root data/lmdb --out reports/label_stats.md
    python3 -m trademark_ocr.label_stats --subsets train,val_vn,train_vn   # tập VN của nhánh 19
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

from trademark_ocr import DEFAULT_DATA_ROOT
from trademark_ocr.charset import CHARSET_VI, contains_only_supported
from trademark_ocr.metrics import has_diacritics

DEFAULT_SUBSETS: tuple[str, ...] = ("train", "val", "test_us", "test_vn")
SOURCE_US = "USPTO (Hoa Kỳ)"
SOURCE_VN = "Cục SHTT Việt Nam (WIPO Publish)"


def source_of(subset: str) -> str:
    """Tập ``*vn`` (test_vn, train_vn, val_vn) lấy từ WIPO Publish; mọi tập khác từ USPTO."""
    return SOURCE_VN if subset.endswith("vn") else SOURCE_US


def profile(rows: Sequence[dict[str, str]], *, max_len: int = 25,
            charset: str = CHARSET_VI) -> dict[str, Any]:
    """Đếm thành phần nhãn của một tập.

    ``no_lowercase`` = nhãn không có chữ cái thường nào (``s == s.upper()``, gồm cả nhãn chỉ có
    số) — đúng thứ model học được từ USPTO; ``has_diacritics`` gồm cả ``đ``. Tập rỗng trả các
    trường độ dài/ngày là ``None`` thay vì chia cho 0.
    """
    labels = [r.get("word_mark", "") for r in rows]
    n = len(labels)
    lens = [len(s) for s in labels]
    dates = sorted(r["publication_date"] for r in rows if r.get("publication_date"))
    no_lower = sum(s == s.upper() for s in labels)
    return {
        "n": n,
        "no_lowercase": no_lower,
        "has_lowercase": n - no_lower,
        "has_diacritics": sum(has_diacritics(s) for s in labels),
        "ascii_only": sum(s.isascii() for s in labels),
        "len_min": min(lens) if lens else None,
        "len_mean": round(sum(lens) / n, 2) if n else None,
        "len_max": max(lens) if lens else None,
        "too_long": sum(x > max_len for x in lens),
        "out_of_charset": sum(not contains_only_supported(s, charset) for s in labels),
        "date_min": dates[0] if dates else None,
        "date_max": dates[-1] if dates else None,
        "drawing_kind": dict(sorted(Counter(r["drawing_kind"] for r in rows
                                            if r.get("drawing_kind")).items())),
    }


def _int(n: int) -> str:
    """1234 -> "1.234" (dấu chấm ngăn nghìn)."""
    return f"{n:,}".replace(",", ".")


def _count_pct(a: int, n: int) -> str:
    """(3, 4) -> "3 (75,00%)". Hai chữ số thập phân: 51.227/51.230 phải ra 99,99%, không phải 100%."""
    pct = f"{100 * a / n:.2f}".replace(".", ",")
    return f"{_int(a)} ({pct}%)"


def lmdb_dir(lmdb_root: Path | str, subset: str) -> Path:
    """Thư mục LMDB của một tập, theo quy ước :func:`trademark_ocr.build_lmdb.lmdb_path`.

    ``train`` -> ``<root>/train/trademark``; ``val`` -> ``<root>/val``;
    ``test_*`` -> ``<root>/test/<tập>``. Các tên của nhánh 19 (``train_vn``, ``val_vn``)
    trỏ tới ``train/vn`` / ``val/vn``; ``mix`` trỏ tới ``train/mix``.
    """
    root = Path(lmdb_root)
    aliases = {"train_vn": ("train", "vn"), "val_vn": ("val", "vn"), "mix": ("train", "mix")}
    if subset in aliases:
        return root.joinpath(*aliases[subset])
    if subset == "train":
        return root / "train" / "trademark"
    if subset == "val":
        return root / "val"
    if subset.startswith("test"):
        return root / "test" / subset
    return root / "train" / subset


def read_lmdb_rows(lmdb_root: Path | str, subset: str) -> list[dict[str, str]] | None:
    """Đọc nhãn (và ``drawing_kind``) từ LMDB; ``None`` khi thư mục không tồn tại.

    Không đọc ảnh. ``publication_date`` không được lưu trong LMDB nên không có trong rows.
    """
    path = lmdb_dir(lmdb_root, subset)
    if not path.exists():
        return None
    import lmdb

    rows: list[dict[str, str]] = []
    env = lmdb.open(str(path), readonly=True, lock=False, readahead=False, meminit=False)
    try:
        with env.begin() as txn:
            n = int(txn.get(b"num-samples") or 0)
            for i in range(1, n + 1):
                label = txn.get(f"label-{i:09d}".encode())
                if label is None:       # LMDB dở dang: bỏ qua thay vì crash
                    continue
                row: dict[str, str] = {"word_mark": label.decode("utf-8")}
                raw = txn.get(f"meta-{i:09d}".encode())
                if raw:
                    meta = json.loads(raw.decode("utf-8"))
                    row.update({k: str(v) for k, v in meta.items() if v is not None})
                rows.append(row)
    finally:
        env.close()
    return rows


def _date(iso: str) -> str:
    """"2026-10-20" -> "20/10/2026"; giá trị không đúng dạng ISO giữ nguyên."""
    parts = iso.split("-")
    return f"{parts[2]}/{parts[1]}/{parts[0]}" if len(parts) == 3 else iso


def render_markdown(stats: dict[str, Any]) -> str:
    max_len = stats["max_len"]
    lines = ["# Thành phần nhãn theo tập dữ liệu", "",
             "| Tập | Nguồn | n | Không có chữ thường | Có chữ thường | Có dấu | Chỉ ASCII | "
             f"Độ dài TB (min–max) | > {max_len} ký tự | Ngoài bảng ký tự | Ngày công bố |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for subset, s in stats["subsets"].items():
        n = s["n"]
        if not n:
            lines.append(f"| {subset} | {s['source']} | 0 |" + " – |" * 8)
            continue
        if s["date_min"] is None:
            dates = "–"
        elif s["date_min"] == s["date_max"]:
            dates = _date(s["date_min"])
        else:
            dates = f"{_date(s['date_min'])} – {_date(s['date_max'])}"
        mean = f"{s['len_mean']:.2f}".replace(".", ",")
        cells = [subset, s["source"], _int(n),
                 *(_count_pct(s[k], n) for k in ("no_lowercase", "has_lowercase",
                                                 "has_diacritics", "ascii_only")),
                 f"{mean} ({s['len_min']}–{s['len_max']})",
                 _count_pct(s["too_long"], n), _count_pct(s["out_of_charset"], n), dates]
        lines.append("| " + " | ".join(cells) + " |")
    if stats["missing"]:
        files = ", ".join(f"`split_{m}.csv`" for m in stats["missing"])
        lines += ["", f"_Không thấy file: {files}._"]
    kinds = sorted({k for s in stats["subsets"].values() for k in s["drawing_kind"]})
    if kinds:
        lines += ["", "## Loại nhãn hiệu (`drawing_kind`)", "",
                  "| Tập | " + " | ".join(kinds) + " |", "|---" * (len(kinds) + 1) + "|"]
        for subset, s in stats["subsets"].items():
            if s["drawing_kind"]:
                lines.append(f"| {subset} | "
                             + " | ".join(_int(s["drawing_kind"].get(k, 0)) for k in kinds) + " |")
    lines += ["", "_Có dấu: có ít nhất một ký tự mang dấu (kể cả đ/Đ và dấu không thuộc tiếng "
              "Việt như É, Ñ). Không có chữ "
              "thường: nhãn không chứa chữ cái thường nào, gồm cả nhãn chỉ có số. Ngày công bố "
              "lấy từ cột `publication_date` (USPTO Official Gazette); tập VN không có cột này "
              "nên để \"–\"._"]
    return "\n".join(lines) + "\n"


def run(*, data_root: Path | str = DEFAULT_DATA_ROOT, subsets: Sequence[str] = DEFAULT_SUBSETS,
        out: Path | str = "reports/label_stats.md", max_len: int = 25,
        from_lmdb: bool = False, lmdb_root: Path | str | None = None) -> dict[str, Any]:
    """Thống kê các tập có nguồn; tập thiếu ghi vào ``missing`` (không dừng).

    ``from_lmdb=True`` đọc thẳng ``<lmdb_root>/<tập>`` thay vì ``processed/split_<tập>.csv``.
    """
    proc = Path(data_root) / "processed"
    root = Path(lmdb_root) if lmdb_root is not None else Path(data_root) / "lmdb"
    stats: dict[str, Any] = {"max_len": max_len, "missing": [], "subsets": {}}
    for subset in subsets:
        if from_lmdb:
            rows = read_lmdb_rows(root, subset)
            if rows is None:
                stats["missing"].append(subset)
                continue
        else:
            path = proc / f"split_{subset}.csv"
            if not path.exists():
                stats["missing"].append(subset)
                continue
            with path.open(encoding="utf-8", newline="") as fh:
                rows = list(csv.DictReader(fh))
        stats["subsets"][subset] = {"source": source_of(subset),
                                    **profile(rows, max_len=max_len)}
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_markdown(stats), encoding="utf-8")
    out.with_suffix(".json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n",
                                        encoding="utf-8")
    return stats


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Thành phần nhãn (hoa/thường, dấu, độ dài, nguồn, ngày) của các tập split.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    ap.add_argument("--subsets", default=",".join(DEFAULT_SUBSETS),
                    help="các tập, đọc processed/split_<tập>.csv")
    ap.add_argument("--out", default="reports/label_stats.md", help="file .md; .json ghi cạnh")
    ap.add_argument("--max-len", type=int, default=25, help="max_label_length của model")
    ap.add_argument("--from-lmdb", action="store_true",
                    help="đọc nhãn trực tiếp từ LMDB thay vì CSV split (không có ngày công bố)")
    ap.add_argument("--lmdb-root", default=None,
                    help="thư mục chứa train/, val/, test/ (mặc định <data-root>/lmdb)")
    return ap


def main(argv: "list[str] | None" = None) -> int:
    a = build_parser().parse_args(argv)
    stats = run(data_root=a.data_root, subsets=[s for s in a.subsets.split(",") if s],
                out=a.out, max_len=a.max_len, from_lmdb=a.from_lmdb, lmdb_root=a.lmdb_root)
    print(f"[label_stats] {len(stats['subsets'])} tập -> {a.out}"
          + (f" (thiếu: {', '.join(stats['missing'])})" if stats["missing"] else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
