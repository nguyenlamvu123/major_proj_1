"""Nhánh C (báo cáo mục 1.4): fine-tune 2 giai đoạn 51.230 US → 1.000 VN.

Giai đoạn 1 là E1 (CRNN train từ đầu 50 epoch trên US, ``scripts/10_train_scratch_50ep.sh``).
Giai đoạn 2 nạp checkpoint E1 rồi train tiếp chỉ trên 1.000 VN của thiết kế 1b, chọn checkpoint
theo 500 VN val. Module này giữ hai chính sách riêng của nhánh C; lệnh chạy đủ bước nằm ở
``scripts/12_finetune_crnn_vn.sh`` (hướng dẫn: ``docs/p4_finetune_vn.md``).

- :func:`prepare` dựng ``<out>/train/vn`` + ``<out>/val/vn`` bằng bản CHÉP từ ``lmdb_vn``. Không
  dùng thẳng ``lmdb_vn``: parseq lấy MỌI ``data.mdb`` dưới ``<root>/val`` làm val, mà
  ``lmdb_vn/val`` có cả ``us/`` (val của nhánh B) — chọn checkpoint sẽ nghiêng về US. Chép chứ
  không symlink vì ổ ngoài vfat của máy chạy không tạo được symlink (1.500 ảnh, vài chục MB).
- :func:`pick_ckpt` chọn checkpoint để chấm: ``val_accuracy`` (trên val VN) cao nhất.

CLI
---
    python3 -m trademark_ocr.finetune_vn prepare --lmdb-vn data/lmdb_vn --out data/lmdb_ft_vn
    python3 -m trademark_ocr.finetune_vn pick-ckpt data/runs/crnn_ft_vn/<giờ> --json-out pick.json
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path
from typing import Any

#: thư mục con của lmdb_vn mà nhánh C dùng: train 1.000 VN, val 500 VN (thiết kế 1b)
SUBSETS = ("train/vn", "val/vn")

# parseq/train.py đặt tên '{epoch}-{step}-{val_accuracy:.4f}-{val_NED:.4f}', Lightning chèn "tên="
# -> "epoch=7-step=128-val_accuracy=55.5000-val_NED=80.0000.ckpt" (có thể thêm "-v1" khi trùng tên)
_SCORED = re.compile(r"epoch=(\d+)-step=\d+-val_accuracy=([0-9]+(?:\.[0-9]+)?)-val_NED=([0-9]+(?:\.[0-9]+)?)")


def _count(lmdb_dir: Path, max_len: int) -> dict[str, int]:
    """Số mẫu và số mẫu parseq dùng được: parseq bỏ nhãn dài hơn ``max_label_length`` khi nạp."""
    import lmdb

    env = lmdb.open(str(lmdb_dir), readonly=True, lock=False, readahead=False, meminit=False)
    try:
        with env.begin() as txn:
            n = int(txn.get(b"num-samples") or 0)
            usable = sum(len(txn.get(f"label-{i:09d}".encode()).decode("utf-8")) <= max_len
                         for i in range(1, n + 1))
    finally:
        env.close()
    return {"n": n, "usable": usable, "too_long": n - usable}


def prepare(lmdb_vn: Path | str, out: Path | str, *, max_len: int = 25) -> dict[str, Any]:
    """Chép ``<lmdb_vn>/{train,val}/vn/data.mdb`` sang ``<out>`` rồi ghi ``<out>/layout_ft.json``.

    Kiểm hết trước khi ghi: thiếu nguồn, ``out`` trùng nguồn, hoặc ``out`` đã có LMDB khác ngoài
    hai tập trên thì dừng (``SystemExit``) mà không đụng file nào. Chạy lại thì thay bản cũ — kể
    cả khi bản cũ là symlink (xoá link rồi chép, không ghi xuyên qua link vào nguồn).
    """
    src, dst = Path(lmdb_vn), Path(out)
    if dst.resolve() == src.resolve():
        raise SystemExit(f"--out {dst} trùng --lmdb-vn: prepare xoá file đích trước khi chép")
    missing = [src / s / "data.mdb" for s in SUBSETS if not (src / s / "data.mdb").is_file()]
    if missing:
        raise SystemExit("thiếu " + ", ".join(map(str, missing))
                         + " — dựng dữ liệu VN 1b trước (docs/p4_finetune_vn.md)")
    wanted = {dst / s / "data.mdb" for s in SUBSETS}
    # parseq lấy mọi data.mdb dưới <root>/val (và <root>/train/vn/**): LMDB thừa sẽ lẫn vào train/val
    extra = sorted(p for d in (dst / "val", dst / "train" / "vn") if d.exists()
                   for p in d.rglob("data.mdb") if p not in wanted)
    if extra:
        raise SystemExit(f"{dst} có LMDB ngoài train/vn, val/vn: {', '.join(map(str, extra))} — val "
                         "của nhánh C chỉ được có VN; xoá tay hoặc chọn --out khác")
    for s in SUBSETS:
        target = dst / s / "data.mdb"
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_symlink() or target.exists():
            target.unlink()
        shutil.copyfile(src / s / "data.mdb", target)
    report = {"source": str(src), "out": str(dst), "max_len": max_len,
              "train": _count(dst / "train" / "vn", max_len), "val": _count(dst / "val" / "vn", max_len)}
    (dst / "layout_ft.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                        encoding="utf-8")
    t, v = report["train"], report["val"]
    print(f"[finetune_vn] train/vn {t['n']} mẫu ({t['usable']} dùng được, ≤{max_len} ký tự), "
          f"val/vn {v['n']} mẫu ({v['usable']} dùng được) -> {dst}")
    return report


def pick_ckpt(run_dir: Path | str) -> dict[str, Any]:
    """Checkpoint để chấm theo chính sách nhánh C, đọc từ TÊN file (không cần torch).

    Chọn ``val_accuracy`` cao nhất (val của run này là 500 VN); hoà thì ``val_NED`` cao hơn; vẫn
    hoà thì epoch SỚM hơn — fine-tune 1.000 mẫu dễ khớp quá, cùng điểm thì lấy bản train ít hơn.
    Không có checkpoint nào mang điểm (Lightning chưa ghi top-k) thì dùng ``last.ckpt`` với
    ``reason="no_scored_ckpt"``; không có gì thì ``path=None``, ``reason="no_ckpt"``.
    """
    ckpt_dir = Path(run_dir) / "checkpoints"
    scored = []
    for p in sorted(ckpt_dir.glob("*.ckpt")):
        m = _SCORED.search(p.name)
        if m:
            # khoá so sánh: acc lớn, NED lớn, epoch nhỏ (-epoch lớn); p cuối để hoà tuyệt đối vẫn cố định
            scored.append((float(m.group(2)), float(m.group(3)), -int(m.group(1)), str(p)))
    if scored:
        acc, ned, neg_epoch, path = max(scored)
        return {"path": path, "reason": "best_val_accuracy", "val_accuracy": acc, "val_NED": ned,
                "epoch": -neg_epoch, "n_scored": len(scored)}
    none = {"val_accuracy": None, "val_NED": None, "epoch": None, "n_scored": 0}
    last = ckpt_dir / "last.ckpt"
    if last.is_file():
        return {"path": str(last), "reason": "no_scored_ckpt", **none}
    return {"path": None, "reason": "no_ckpt", **none}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Nhánh C: fine-tune 2 giai đoạn US -> VN (báo cáo 1.4)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    pp = sub.add_parser("prepare", help="chép lmdb_vn/{train,val}/vn sang thư mục riêng của nhánh C")
    pp.add_argument("--lmdb-vn", required=True, help="thư mục có train/vn và val/vn (dữ liệu 1b)")
    pp.add_argument("--out", required=True, help="thư mục đích, dùng làm data.root_dir khi train")
    pp.add_argument("--max-len", type=int, default=25, help="max_label_length của model")
    kp = sub.add_parser("pick-ckpt", help="in đường dẫn checkpoint val VN tốt nhất của một run")
    kp.add_argument("run_dir")
    kp.add_argument("--json-out", default=None, help="ghi chi tiết lựa chọn ra JSON")
    return ap


def main(argv: "list[str] | None" = None) -> int:
    a = build_parser().parse_args(argv)
    if a.cmd == "prepare":
        prepare(a.lmdb_vn, a.out, max_len=a.max_len)
        return 0
    pick = pick_ckpt(a.run_dir)
    if a.json_out:
        Path(a.json_out).write_text(json.dumps(pick, ensure_ascii=False, indent=2) + "\n",
                                    encoding="utf-8")
    if pick["path"] is None:
        raise SystemExit(f"không có checkpoint nào trong {Path(a.run_dir) / 'checkpoints'}")
    # stdout chỉ có đường dẫn: scripts/12 đọc bằng $(...)
    print(pick["path"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
