"""Nhánh 13 — phân tích lỗi từ báo cáo từng mẫu của nhánh 10.

Đầu vào: ``reports/<model>_<domain>.csv`` (cột ``pred,gt,correct,ned,char_err``).
Đầu ra: các hình PNG ``err_*.png`` (mặc định ``processed/eda_figures``) + dict tổng hợp.

Hàm thuần (test offline được):
- ``load_pairs(paths)``     : đọc CSV -> list[(pred, gt)]
- ``by_length(pairs, bins)``: độ chính xác & char-accuracy theo độ dài nhãn thật
- ``top_errors(pairs, k)``  : k mẫu lỗi nặng nhất (edit distance giảm dần)
- ``char_confusions(pairs)``: các cặp ký tự hay bị thay thế (gt -> pred)
- ``classify(pred, gt)``    : nguyên nhân sai của một mẫu (xem :data:`CAUSES`)
- ``char_class_recall(pairs)``: recall theo loại ký tự (HOA/thường/có dấu/số/khoảng trắng/khác)
- ``label_group(gt)``       : loại nhãn thật (xem :data:`LABEL_GROUPS`)
- ``tally(pairs)``          : số mẫu đúng ở 3 mức so khớp strict / nocase / base
- ``summarize(paths)``      : accuracy, nguyên nhân sai, accuracy theo loại nhãn và theo
  ``drawing_kind``, recall theo loại ký tự cho TỪNG báo cáo (model × tập)
  -> ``err_summary.md/json``

Thước đo chính (từ 11/12/2026) là accuracy **bỏ hoa/thường** (``nocase``): nhãn USPTO luôn viết
HOA kể cả khi ảnh có chữ thường, nên model train trên US không thể học hoa/thường; strict vẫn
được báo làm số phụ.

Vẽ hình dùng backend ``Agg`` (headless), không phụ thuộc seaborn.

CLI
---
    python3 -m trademark_ocr.error_analysis --reports reports/ --top-k 12
    # chỉ model chính, chỉ bảng tổng hợp (không cần matplotlib):
    python3 -m trademark_ocr.error_analysis --reports reports/ --out-dir reports/figures \
        --models parseq_ft --no-plot
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Sequence

from trademark_ocr.charset import CHARSET_VI, contains_only_supported
from trademark_ocr.metrics import MATCH_LEVELS, edit_distance, evaluate_metrics, has_diacritics

DEFAULT_BINS: tuple[int, ...] = (0, 5, 8, 12, 16, 20, 25, 30, 10 ** 9)
_REPORT_RE = re.compile(r"^(?P<model>.+)_(?P<domain>us|vn)\.csv$")

#: nguyên nhân sai, theo THỨ TỰ xét (mẫu thuộc nhóm đầu tiên khớp) — xem :func:`classify`
CAUSES: tuple[str, ...] = ("correct", "too_long", "out_of_charset", "case_only",
                           "diacritics_only", "other")
CAUSE_LABELS: dict[str, str] = {
    "correct": "đúng", "too_long": "quá dài (> {max_len} ký tự)",
    "out_of_charset": "ngoài bảng ký tự", "case_only": "chỉ sai hoa/thường",
    # Nhóm này so khớp sau khi bỏ CẢ dấu lẫn hoa/thường (mức "base"), nên có thể chứa mẫu vừa
    # sai dấu vừa sai hoa/thường; tên cũ "chỉ sai dấu" đọc nhầm thành "chỉ có dấu sai".
    "diacritics_only": "sai dấu (có thể kèm hoa/thường)", "other": "sai khác",
}
#: loại nhãn thật, theo THỨ TỰ hiển thị — xem :func:`label_group` (thứ tự xét khác thứ tự này)
LABEL_GROUPS: tuple[str, ...] = ("plain", "lower", "diacritics", "too_long", "out_of_charset")
LABEL_GROUP_LABELS: dict[str, str] = {
    "plain": "không chữ thường, không dấu", "lower": "có chữ thường, không dấu",
    "diacritics": "có dấu", "too_long": "quá dài (> {max_len} ký tự)",
    "out_of_charset": "ngoài bảng ký tự",
}
#: ba mức so khớp đếm trong :func:`tally`; "nocase" là thước đo chính
MATCH_KEYS: tuple[str, ...] = ("strict", "nocase", "base")
#: tên cột cho mẫu có ô ``drawing_kind`` trống (vd metadata USPTO 2013–2014 không có mã)
EMPTY_KIND_LABEL = "(không ghi)"
#: loại ký tự cho recall — xem :func:`char_class`
CHAR_CLASSES: tuple[str, ...] = ("upper", "lower", "diacritic", "digit", "space", "other")
CHAR_CLASS_LABELS: dict[str, str] = {
    "upper": "HOA", "lower": "thường", "diacritic": "có dấu", "digit": "số",
    "space": "khoảng trắng", "other": "khác",
}


def discover_reports(reports_dir: "Path | str") -> list[Path]:
    """Các CSV báo cáo ``<model>_<domain>.csv`` (bỏ ``domain_shift.csv``)."""
    out: list[Path] = []
    for p in sorted(Path(reports_dir).glob("*.csv")):
        m = _REPORT_RE.match(p.name)
        if m and m.group("model") != "domain_shift":
            out.append(p)
    return out


def load_pairs(paths: "Iterable[Path | str]") -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for p in paths:
        with Path(p).open(encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                pairs.append((row.get("pred", ""), row.get("gt", "")))
    return pairs


def by_length(pairs: Sequence[tuple[str, str]],
              bins: Sequence[int] = DEFAULT_BINS) -> list[dict[str, Any]]:
    """Gom theo độ dài *nhãn thật* (gt): n, acc, char_acc."""
    out: list[dict[str, Any]] = []
    for lo, hi in zip(bins, bins[1:]):
        grp = [(p, g) for p, g in pairs if lo <= len(g) < hi]
        if not grp:
            continue
        m = evaluate_metrics([p for p, _ in grp], [g for _, g in grp])
        out.append({"bucket": f"{lo}-{hi - 1}" if hi < 10 ** 9 else f"{lo}+",
                    "lo": lo, "hi": hi, "n": len(grp),
                    "acc": m["accuracy"], "char_acc": m["char_accuracy"]})
    return out


def top_errors(pairs: Sequence[tuple[str, str]], k: int = 10) -> list[dict[str, Any]]:
    """k mẫu lỗi nặng nhất (edit distance giảm dần; chỉ lấy mẫu sai)."""
    scored: list[dict[str, Any]] = []
    for pred, gt in pairs:
        d = edit_distance(pred, gt)
        if d > 0:
            denom = max(len(pred), len(gt))
            scored.append({"pred": pred, "gt": gt, "dist": d,
                           "ned": d / denom if denom else 0.0})
    scored.sort(key=lambda r: (r["dist"], r["ned"]), reverse=True)
    return scored[:k]


def char_confusions(pairs: Sequence[tuple[str, str]],
                    top: int = 15) -> list[tuple[str, str, int]]:
    """Cặp thay thế ``(gt_char, pred_char)`` hay gặp nhất (chỉ op 'replace')."""
    import difflib
    c: Counter[tuple[str, str]] = Counter()
    for pred, gt in pairs:
        sm = difflib.SequenceMatcher(a=gt, b=pred, autojunk=False)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "replace" and (i2 - i1) == (j2 - j1):
                for gc, pc in zip(gt[i1:i2], pred[j1:j2]):
                    if gc != pc:
                        c[(gc, pc)] += 1
    return [(g, p, n) for (g, p), n in c.most_common(top)]


def classify(pred: str, gt: str, *, max_len: int = 25, charset: str = CHARSET_VI) -> str:
    """Nguyên nhân sai của một mẫu; mỗi mẫu thuộc đúng một nhóm trong :data:`CAUSES`.

    Thứ tự xét có chủ ý: hai nhóm "ngoài phạm vi" (quá dài, ngoài bảng ký tự) đứng trước vì
    model **không thể** đọc đúng các mẫu đó dù đọc tốt đến đâu, nên không được tính vào lỗi
    quy ước (hoa/thường) hay lỗi dấu. "sai khác" là phần còn lại: lỗi đọc hình ảnh thật sự.
    """
    if pred == gt:
        return "correct"
    if len(gt) > max_len:
        return "too_long"
    if not contains_only_supported(gt, charset):
        return "out_of_charset"
    if MATCH_LEVELS["nocase"](pred) == MATCH_LEVELS["nocase"](gt):
        return "case_only"
    if MATCH_LEVELS["base"](pred) == MATCH_LEVELS["base"](gt):
        return "diacritics_only"
    return "other"


def char_class(ch: str) -> str:
    """Loại ký tự; chữ có dấu (kể cả đ/Đ) xếp riêng trước khi xét hoa/thường.

    Chữ không có hoa/thường (vd chữ Hán) rơi vào "other", không bị tính là chữ thường.
    """
    if ch.isspace():
        return "space"
    if ch.isdigit():
        return "digit"
    if has_diacritics(ch):
        return "diacritic"
    if ch.isupper():
        return "upper"
    if ch.islower():
        return "lower"
    return "other"


def char_class_recall(pairs: Sequence[tuple[str, str]]) -> dict[str, dict[str, int]]:
    """Mỗi loại ký tự: ``n`` ký tự trong nhãn thật, ``hit`` ký tự được đọc ra y hệt.

    Căn nhãn thật với dự đoán bằng ``difflib`` (khối "equal", giống :func:`char_confusions`),
    so khớp phân biệt hoa/thường và dấu.
    """
    import difflib
    out = {c: {"n": 0, "hit": 0} for c in CHAR_CLASSES}
    for pred, gt in pairs:
        matched = [False] * len(gt)
        sm = difflib.SequenceMatcher(a=gt, b=pred, autojunk=False)
        for block in sm.get_matching_blocks():
            for i in range(block.a, block.a + block.size):
                matched[i] = True
        for ch, ok in zip(gt, matched):
            c = char_class(ch)
            out[c]["n"] += 1
            out[c]["hit"] += int(ok)
    return out


def label_group(gt: str, *, max_len: int = 25, charset: str = CHARSET_VI) -> str:
    """Loại nhãn thật; mỗi nhãn thuộc đúng một nhóm trong :data:`LABEL_GROUPS`.

    Thứ tự xét: quá dài -> ngoài bảng ký tự -> có dấu -> có chữ thường -> còn lại ("plain").
    Hai nhóm ngoài phạm vi đứng trước vì model không thể đọc đúng chúng dù nhãn có dấu hay
    chữ thường. "có dấu" xét trước "có chữ thường" vì nhãn có dấu thường cũng có chữ thường,
    và chính phần dấu là thứ model chưa học (bỏ hoa/thường vẫn sai). "plain" gồm cả nhãn chỉ
    có số hoặc ký hiệu, nên gọi là "không chữ thường" chứ không phải "toàn HOA".
    """
    if len(gt) > max_len:
        return "too_long"
    if not contains_only_supported(gt, charset):
        return "out_of_charset"
    if has_diacritics(gt):
        return "diacritics"
    if gt != gt.upper():
        return "lower"
    return "plain"


def tally(pairs: Sequence[tuple[str, str]]) -> dict[str, int]:
    """``n`` và số mẫu đúng ở từng mức so khớp: strict, nocase (bỏ hoa/thường), base (bỏ thêm dấu)."""
    out = {"n": len(pairs), "strict": 0, "nocase": 0, "base": 0}
    for pred, gt in pairs:
        out["strict"] += int(pred == gt)
        for level in ("nocase", "base"):
            norm = MATCH_LEVELS[level]
            out[level] += int(norm(pred) == norm(gt))
    return out


def _read_rows(path: "Path | str") -> list[tuple[str, str, str]]:
    """``(pred, gt, drawing_kind)`` của một báo cáo; CSV không có cột ``drawing_kind`` -> ``""``."""
    with Path(path).open(encoding="utf-8", newline="") as fh:
        return [(r.get("pred", ""), r.get("gt", ""), r.get("drawing_kind") or "")
                for r in csv.DictReader(fh)]


def summarize(paths: Iterable[Path], *, max_len: int = 25) -> list[dict[str, Any]]:
    """Một dòng cho mỗi báo cáo ``<model>_<domain>.csv``.

    Gồm: ``accuracy`` (số mẫu đúng ở 3 mức so khớp), ``causes`` (nguyên nhân sai),
    ``label_groups`` (:func:`tally` theo loại nhãn thật), ``drawing_kind`` (:func:`tally` theo
    loại hình USPTO; ``{}`` khi mọi ô trống, vd tập VN) và ``char_recall``.
    Khác các hình ``err_*.png`` (gộp mọi báo cáo được chọn), bảng này tách theo model × tập.
    """
    rows: list[dict[str, Any]] = []
    for p in paths:
        m = _REPORT_RE.match(Path(p).name)
        records = _read_rows(p)
        pairs = [(pred, gt) for pred, gt, _ in records]
        causes = {c: 0 for c in CAUSES}
        groups: dict[str, list[tuple[str, str]]] = {g: [] for g in LABEL_GROUPS}
        kinds: dict[str, list[tuple[str, str]]] = {}
        for pred, gt, kind in records:
            causes[classify(pred, gt, max_len=max_len)] += 1
            groups[label_group(gt, max_len=max_len)].append((pred, gt))
            kinds.setdefault(kind, []).append((pred, gt))
        # Toàn bộ ô trống nghĩa là tập không có loại hình (VN), không phải một loại "(không ghi)".
        if set(kinds) == {""}:
            kinds = {}
        acc = tally(pairs)
        rows.append({"model": m.group("model"), "domain": m.group("domain").upper(),
                     "n": len(pairs), "accuracy": {k: acc[k] for k in MATCH_KEYS},
                     "causes": causes,
                     "label_groups": {g: tally(v) for g, v in groups.items()},
                     "drawing_kind": {k: tally(v) for k, v in kinds.items()},
                     "char_recall": char_class_recall(pairs)})
    return rows


def _pct1(a: int, n: int) -> str:
    return f"{100 * a / n:.1f}".replace(".", ",") + "%"


def _pct2(a: int, n: int) -> str:
    return f"{100 * a / n:.2f}".replace(".", ",") + "%"


def _count(n: int) -> str:
    return f"{n:,}".replace(",", ".")                  # 1234 -> 1.234


def _nocase_cell(t: dict[str, int], level: str = "nocase") -> str:
    """Ô ``"63,0% (874)"``: accuracy ở mức ``level`` và số mẫu; nhóm rỗng -> ``"–"``."""
    return f"{_pct1(t[level], t['n'])} ({_count(t['n'])})" if t["n"] else "–"


def render_summary(rows: Sequence[dict[str, Any]], *, max_len: int = 25) -> str:
    lines = ["# Phân tích lỗi theo model", ""]
    if not rows:
        lines.append("_Không có báo cáo nào khớp bộ lọc (--models/--domains)._")
        return "\n".join(lines) + "\n"
    lines += ["## Accuracy", "",
              "| model | tập | n | bỏ hoa/thường (chính) | strict | bỏ dấu + hoa/thường |",
              "|---" * 6 + "|"]
    for r in rows:
        n = r["n"]
        cells = [f"{r['accuracy'][k]} ({_pct2(r['accuracy'][k], n)})" if n else "–"
                 for k in ("nocase", "strict", "base")]
        lines.append(f"| {r['model']} | {r['domain']} | {n} | " + " | ".join(cells) + " |")
    lines += ["", "_Thước đo chính là \"bỏ hoa/thường\": nhãn USPTO luôn viết HOA, kể cả khi ảnh "
              "có chữ thường, nên model train trên US không học được hoa/thường. \"strict\" so "
              "khớp cả hoa/thường lẫn dấu; \"bỏ dấu + hoa/thường\" bỏ thêm mọi dấu (đ→d)._", ""]
    heads = [CAUSE_LABELS[c].format(max_len=max_len) for c in CAUSES]
    lines += ["## Nguyên nhân sai", "",
              "| model | tập | n | " + " | ".join(heads) + " |",
              "|---" * (len(CAUSES) + 3) + "|"]
    for r in rows:
        n = r["n"]
        cells = [f"{r['causes'][c]} ({_pct1(r['causes'][c], n)})" if n else "–" for c in CAUSES]
        lines.append(f"| {r['model']} | {r['domain']} | {n} | " + " | ".join(cells) + " |")
    lines += ["", "_Mỗi mẫu thuộc đúng một nhóm, xét lần lượt từ trái sang phải. \"quá dài\" và "
              "\"ngoài bảng ký tự\" là mẫu model không thể đọc đúng. \"chỉ sai hoa/thường\" đúng "
              "khi bỏ hoa/thường. \"sai dấu (có thể kèm hoa/thường)\" đúng khi bỏ cả dấu lẫn "
              "hoa/thường. \"sai khác\" là phần còn lại: đọc sai hình ảnh, hoặc nhãn không khớp "
              "chữ trên ảnh._", ""]
    lines += _render_label_groups(rows, max_len=max_len)
    lines += _render_drawing_kinds(rows)
    lines += ["## Recall theo loại ký tự", "",
              "| model | tập | " + " | ".join(CHAR_CLASS_LABELS[c] for c in CHAR_CLASSES) + " |",
              "|---" * (len(CHAR_CLASSES) + 2) + "|"]
    for r in rows:
        cells = []
        for c in CHAR_CLASSES:
            v = r["char_recall"][c]
            cells.append(f"{_pct1(v['hit'], v['n'])} ({_count(v['n'])})" if v["n"] else "–")
        lines.append(f"| {r['model']} | {r['domain']} | " + " | ".join(cells) + " |")
    lines += ["", "_Recall = tỉ lệ ký tự của nhãn thật được đọc ra đúng y hệt (phân biệt hoa/thường "
              "và dấu), sau khi căn nhãn thật với dự đoán bằng difflib; số trong ngoặc là số ký tự "
              "của loại đó. \"có dấu\" gồm mọi chữ mang dấu, kể cả đ/Đ._"]
    return "\n".join(lines) + "\n"


def _render_label_groups(rows: Sequence[dict[str, Any]], *, max_len: int) -> list[str]:
    # Cột "có dấu, chấm bỏ dấu" lặp lại nhóm "có dấu" ở mức base: bỏ hoa/thường thì nhóm này
    # gần như luôn sai, chỉ mức base mới cho thấy model đọc đúng bao nhiêu phần chữ gốc.
    heads = [LABEL_GROUP_LABELS[g].format(max_len=max_len) for g in LABEL_GROUPS]
    heads.insert(3, "có dấu, chấm bỏ dấu")
    lines = ["## Accuracy theo loại nhãn", "",
             "| model | tập | " + " | ".join(heads) + " |", "|---" * (len(heads) + 2) + "|"]
    for r in rows:
        grp = r["label_groups"]
        cells = [_nocase_cell(grp[g]) for g in LABEL_GROUPS]
        cells.insert(3, _nocase_cell(grp["diacritics"], "base"))
        lines.append(f"| {r['model']} | {r['domain']} | " + " | ".join(cells) + " |")
    lines += ["", "_Nhóm theo nhãn thật; mỗi mẫu thuộc đúng một nhóm, xét lần lượt: quá dài → "
              "ngoài bảng ký tự → có dấu → có chữ thường → còn lại. Ô = accuracy bỏ hoa/thường "
              "(số mẫu). Cột \"có dấu, chấm bỏ dấu\" chấm cùng nhóm \"có dấu\" nhưng bỏ thêm "
              "dấu. Model không thể đọc đúng hai nhóm \"quá dài\" và \"ngoài bảng ký tự\"._", ""]
    return lines


def _render_drawing_kinds(rows: Sequence[dict[str, Any]]) -> list[str]:
    """Bảng accuracy theo ``drawing_kind``; không báo cáo nào có loại hình -> không in mục này."""
    listed = [r for r in rows if r["drawing_kind"]]
    if not listed:
        return []
    # Cột xếp theo tổng số mẫu giảm dần (loại phổ biến nhất đứng đầu), hoà thì theo tên để
    # thứ tự cột không phụ thuộc thứ tự đọc báo cáo.
    totals: Counter[str] = Counter()
    for r in listed:
        for k, t in r["drawing_kind"].items():
            totals[k] += t["n"]
    kinds = sorted(totals, key=lambda k: (-totals[k], k))
    heads = [k or EMPTY_KIND_LABEL for k in kinds]
    lines = ["## Accuracy theo loại hình (drawing_kind)", "",
             "| model | tập | " + " | ".join(heads) + " |", "|---" * (len(heads) + 2) + "|"]
    for r in listed:
        cells = [_nocase_cell(r["drawing_kind"][k]) if k in r["drawing_kind"] else "–"
                 for k in kinds]
        lines.append(f"| {r['model']} | {r['domain']} | " + " | ".join(cells) + " |")
    lines += ["", "_Loại hình USPTO ghi kèm mỗi nhãn (cột `drawing_kind`): standard_character là "
              "chữ đánh máy, stylized_words là chữ cách điệu, design_with_words là chữ kèm hình "
              "(logo). Ô = accuracy bỏ hoa/thường (số mẫu); \"–\" là báo cáo không có loại đó. "
              "Chỉ liệt kê báo cáo có giá trị `drawing_kind`._", ""]
    return lines


# ------------------------------- vẽ hình -------------------------------

def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_by_length(stats: Sequence[dict[str, Any]], out_path: "Path | str") -> Path:
    plt = _plt()
    labels = [s["bucket"] for s in stats]
    x = list(range(len(labels)))
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar([i - 0.2 for i in x], [s["acc"] * 100 for s in stats], width=0.4, label="accuracy")
    ax.bar([i + 0.2 for i in x], [s["char_acc"] * 100 for s in stats], width=0.4,
           label="char-accuracy")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("độ dài nhãn (gt)")
    ax.set_ylabel("%")
    ax.set_title("Độ chính xác theo độ dài nhãn")
    ax.legend()
    for i, s in enumerate(stats):
        ax.text(i, 2, f"n={int(s['n'])}", ha="center", fontsize=7)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def plot_top_errors(rows: Sequence[dict[str, Any]], out_path: "Path | str",
                    title: str = "Top lỗi nặng nhất (gt vs pred)") -> Path:
    plt = _plt()

    def trunc(s: object, n: int = 34) -> str:
        s = str(s)
        return s if len(s) <= n else s[: n - 1] + "…"

    fig, ax = plt.subplots(figsize=(11, 0.42 * len(rows) + 1.2))
    ax.axis("off")
    ax.set_title(title, fontsize=12, pad=8)
    ax.text(0.02, 0.99, "gt", fontsize=9, weight="bold", va="top")
    ax.text(0.52, 0.99, "pred", fontsize=9, weight="bold", va="top")
    ax.text(0.98, 0.99, "d", fontsize=9, weight="bold", va="top", ha="right")
    y = 0.93
    step = 1.0 / (len(rows) + 2)
    for r in rows:
        ax.text(0.02, y, trunc(r["gt"]), fontsize=8.5, va="top")
        ax.text(0.52, y, trunc(r["pred"]), fontsize=8.5, va="top", color="#b00020")
        ax.text(0.98, y, str(r["dist"]), fontsize=8.5, va="top", ha="right")
        y -= step
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def plot_confusions(conf: Sequence[tuple[str, str, int]], out_path: "Path | str") -> Path:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    if conf:
        labels = [f"{g}→{p}" for g, p, _ in conf][::-1]
        vals = [n for _, _, n in conf][::-1]
        ax.barh(labels, vals, color="#444")
        ax.set_xlabel("số lần")
        ax.set_title("Thay thế ký tự hay gặp (gt → pred)")
    else:
        ax.axis("off")
        ax.text(0.5, 0.5, "không có dữ liệu", ha="center")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def analyze(*, reports_dir: "Path | str" = "reports/",
            out_dir: "Path | str | None" = None, top_k: int = 10,
            models: "Sequence[str] | None" = None, domains: "Sequence[str] | None" = None,
            plot: bool = True, max_len: int = 25, log=print) -> dict[str, Any]:
    """Sinh ``err_summary.md/json`` (tách theo model × tập) và các hình ``err_*.png`` (gộp các
    báo cáo được chọn; ``plot=False`` thì bỏ hình). ``models``/``domains`` lọc báo cáo.

    Dict trả về giữ nguyên dạng cũ; bảng tách theo model đọc ở ``err_summary.json``."""
    fig_dir = Path(out_dir) if out_dir else Path("processed") / "eda_figures"
    paths = [p for p in discover_reports(reports_dir)
             if (not models or _REPORT_RE.match(p.name).group("model") in models)
             and (not domains or _REPORT_RE.match(p.name).group("domain") in domains)]
    summary = summarize(paths, max_len=max_len)
    fig_dir.mkdir(parents=True, exist_ok=True)
    (fig_dir / "err_summary.md").write_text(render_summary(summary, max_len=max_len),
                                            encoding="utf-8")
    (fig_dir / "err_summary.json").write_text(json.dumps(
        {"max_len": max_len, "reports": [str(p) for p in paths], "rows": summary},
        ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pairs = load_pairs(paths)
    if not pairs or not plot:
        if not pairs:
            log("[err] không thấy báo cáo nào -> không sinh hình")
        return {"n": len(pairs), "figures": {}, "reports": [str(p) for p in paths]}

    stats = by_length(pairs)
    tops = top_errors(pairs, top_k)
    conf = char_confusions(pairs)
    m = evaluate_metrics([p for p, _ in pairs], [g for _, g in pairs])

    figs = {
        "by_length": str(plot_by_length(stats, fig_dir / "err_by_length.png")),
        "top_errors": str(plot_top_errors(tops, fig_dir / "err_top_samples.png")),
        "confusions": str(plot_confusions(conf, fig_dir / "err_char_confusions.png")),
    }
    log(f"[err] n={m['n']:.0f} acc={m['accuracy']:.4f} CER={m['cer']:.4f} | "
        f"{len(tops)} top lỗi, {len(conf)} cặp thay thế")
    for k, v in figs.items():
        log(f"[err] {k}: {v}")
    return {"n": int(m["n"]), "metrics": m, "by_length": stats, "top_errors": tops,
            "confusions": conf, "figures": figs, "reports": [str(p) for p in paths]}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Phân tích lỗi từ reports/ (nhánh 13).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--reports", default="reports/")
    ap.add_argument("--out-dir", default=None, help="mặc định processed/eda_figures")
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--models", default="", help="chỉ các model này, vd parseq_ft,trba_ft")
    ap.add_argument("--domains", default="", help="chỉ các tập này: us, vn hoặc us,vn")
    ap.add_argument("--max-len", type=int, default=25, help="max_label_length của model")
    ap.add_argument("--no-plot", dest="plot", action="store_false",
                    help="chỉ ghi err_summary.md/json, không vẽ hình (không cần matplotlib)")
    return ap


def main(argv: "list[str] | None" = None) -> int:
    a = build_parser().parse_args(argv)
    analyze(reports_dir=a.reports, out_dir=a.out_dir, top_k=a.top_k,
            models=[m for m in a.models.split(",") if m] or None,
            domains=[d for d in a.domains.split(",") if d] or None,
            plot=a.plot, max_len=a.max_len)
    return 0


if __name__ == "__main__":
    sys.exit(main())
