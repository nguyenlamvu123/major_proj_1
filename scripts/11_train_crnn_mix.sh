#!/usr/bin/env bash
# =====================================================================
# E2 — CRNN train TỪ ĐẦU trên US + VN trộn, cùng ngân sách epoch với E1.
#
#   bash scripts/11_train_crnn_mix.sh --epochs 50 --batch-size 64 --num-workers 2
#
# Vì sao dùng CRNN: E1 (nhánh 18) là CRNN from-scratch trên US. Giữ nguyên kiến trúc,
# chỉ đổi dữ liệu train (thêm VN) để tách ảnh hưởng của DỮ LIỆU khỏi kiến trúc.
#
# Dữ liệu: `DATA_ROOT/lmdb_vn/train/mix` + `DATA_ROOT/lmdb_vn/val`, dựng bằng
#   python -m trademark_ocr.fetch_vn --pool ...
#   python -m trademark_ocr.vn_train split ...
#   python -m trademark_ocr.build_lmdb ...
#   python -m trademark_ocr.vn_train layout --repeat 2
# (xem docs/p3_train_vn.md bước 1–4). Không trộn 1.000 mẫu từ test vào train: thiết kế
# của nhánh 19 crawl pool riêng để test VN 2.000 mẫu vẫn sạch.
#
# Chấm: sau khi train, chấm test_us và test_vn bằng evaluate.py với --data-root "$DATA_ROOT"
# (thư mục CHA của lmdb/: evaluate.py tự nối lmdb/test/<tập>; lmdb_vn không chứa tập test).
# Lệnh đầy đủ ở docs/p3_train_vn.md bước 8.
# =====================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${DATA_ROOT:-$REPO_ROOT/data}"
EPOCHS=50
BATCH=64
WORKERS=2
RUNS="${RUNS:-$DATA_ROOT/runs}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --epochs)       EPOCHS="$2"; shift 2 ;;
    --batch-size)   BATCH="$2"; shift 2 ;;
    --num-workers)  WORKERS="$2"; shift 2 ;;
    --data-root)    DATA_ROOT="$2"; shift 2 ;;
    -*) echo "tham số lạ: $1" >&2; exit 2 ;;
    *)  echo "tham số lạ: $1" >&2; exit 2 ;;
  esac
done

LMDB_VN="$DATA_ROOT/lmdb_vn"
if [[ ! -d "$LMDB_VN/train/mix" || ! -d "$LMDB_VN/val" ]]; then
  echo "[11] thiếu $LMDB_VN/train/mix hoặc $LMDB_VN/val" >&2
  echo "[11] dựng dữ liệu VN trước: docs/p3_train_vn.md bước 1–4" >&2
  exit 1
fi

export DATA_ROOT
STAMP="$(date +%Y-%m-%d_%H-%M-%S)"
# 05_train.sh tự kiểm LMDB và truyền data.root_dir/data.train_dir; model vẫn tên 'crnn'
# để checkpoint dùng đúng lớp CRNN khi evaluate.
exec bash "$REPO_ROOT/scripts/05_train.sh" crnn \
  --accelerator cpu --devices 1 \
  --max-epochs "$EPOCHS" --batch-size "$BATCH" --num-workers "$WORKERS" \
  data.root_dir="\"$LMDB_VN\"" data.train_dir=mix \
  hydra.run.dir="$RUNS/crnn_mix/$STAMP"
