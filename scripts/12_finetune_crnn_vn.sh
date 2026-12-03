#!/usr/bin/env bash
# =====================================================================
# Nhánh C (báo cáo mục 1.4): fine-tune 2 giai đoạn  51.230 US → 1.000 VN, val 500 VN.
#
#   bash scripts/12_finetune_crnn_vn.sh --data-root <ROOT> \
#     --lmdb-vn <repo>/data/lmdb_vn --eval-data-root <repo>/data [--dry-run]
#
# Giai đoạn 1 = E1: CRNN train từ đầu 50 epoch trên US (scripts/10_train_scratch_50ep.sh) —
#   KHÔNG train lại. Mặc định lấy run E1 mới nhất trong <ROOT>/runs/crnn (run có status.log do
#   script 10 tạo) và bắt buộc run đó đã DONE; hoặc chỉ định --init <file .ckpt | run dir E1>.
# Giai đoạn 2 = nạp last.ckpt của E1 (tm_crnn_ft_vn, init_from) rồi train trên lmdb_vn/train/vn
#   (1.000 VN của 1b), val CHỈ 500 VN (lmdb_vn/val/vn). Dữ liệu được chép sang <ROOT>/lmdb_ft_vn
#   (python -m trademark_ocr.finetune_vn prepare) vì lmdb_vn/val còn chứa val US của nhánh B.
# Cùng ngân sách với B (scripts/11, mix = US + VN×2, 50 epoch): mặc định 100 epoch, để mỗi mẫu
#   VN được thấy 100 lần như ở B, còn US đã thấy 50 epoch ở E1.
# Chấm: checkpoint val VN tốt nhất (finetune_vn pick-ckpt) và last.ckpt, trên test_us và test_vn
#   ở <eval-data-root>/lmdb/test (test_vn = holdout 500 mẫu của 1b) -> <run>/eval_<best|last>_<tập>.csv.
#   Chấm không đụng reports/.
# =====================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-$(command -v python3 || command -v python)}"
DATA_ROOT="${DATA_ROOT:-$REPO_ROOT/data}"
LMDB_VN=""
FT_ROOT=""
EVAL_DATA_ROOT=""
INIT=""
EPOCHS=100
BATCH=64
WORKERS=2
LR=""
DO_EVAL=1
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --data-root)      DATA_ROOT="$2"; shift 2 ;;
    --lmdb-vn)        LMDB_VN="$2"; shift 2 ;;
    --ft-root)        FT_ROOT="$2"; shift 2 ;;
    --eval-data-root) EVAL_DATA_ROOT="$2"; shift 2 ;;
    --init)           INIT="$2"; shift 2 ;;
    --epochs)         EPOCHS="$2"; shift 2 ;;
    --batch-size)     BATCH="$2"; shift 2 ;;
    --num-workers)    WORKERS="$2"; shift 2 ;;
    --lr)             LR="$2"; shift 2 ;;
    --no-eval)        DO_EVAL=0; shift ;;
    --dry-run)        DRY_RUN=1; shift ;;
    *) echo "tham số lạ: $1" >&2; exit 2 ;;
  esac
done
# mặc định tính SAU khi đọc --data-root, để cả bộ đường dẫn đi theo cùng một DATA_ROOT
LMDB_VN="${LMDB_VN:-$DATA_ROOT/lmdb_vn}"
FT_ROOT="${FT_ROOT:-$DATA_ROOT/lmdb_ft_vn}"
EVAL_DATA_ROOT="${EVAL_DATA_ROOT:-$DATA_ROOT}"

export DATA_ROOT
export PYTHONPATH="$REPO_ROOT/compat:$REPO_ROOT/src:$REPO_ROOT/third_party/parseq${PYTHONPATH:+:$PYTHONPATH}"
die() { echo "[12] $*" >&2; exit 1; }

# --- giai đoạn 1: checkpoint E1 -------------------------------------------------------------
if [[ -n "$INIT" ]]; then
  if [[ -d "$INIT" ]]; then
    [[ -f "$INIT/DONE" ]] || die "run $INIT chưa có DONE (E1 chưa train xong) — đợi xong hoặc trỏ --init tới một file .ckpt"
    CKPT="$INIT/checkpoints/last.ckpt"
  else
    CKPT="$INIT"
  fi
else
  # Chỉ xét run MỚI NHẤT do script 10 tạo (có status.log; run 8 epoch của 05/09 không có). Run đó
  # chưa DONE thì dừng chứ không lùi về run cũ hơn: E1 trong báo cáo là run mới nhất.
  shopt -s nullglob
  cand=("$DATA_ROOT/runs/crnn"/*/)
  shopt -u nullglob
  E1=""
  for ((i=${#cand[@]}-1; i>=0; i--)); do
    d="${cand[i]%/}"
    if [[ -f "$d/status.log" ]]; then E1="$d"; break; fi
  done
  [[ -n "$E1" ]] || die "không thấy run E1 (scripts/10_train_scratch_50ep.sh) trong $DATA_ROOT/runs/crnn — truyền --init <file .ckpt | run dir E1>"
  [[ -f "$E1/DONE" ]] || die "run E1 mới nhất $E1 chưa có DONE (đang train hoặc đã dừng) — đợi xong hoặc truyền --init"
  CKPT="$E1/checkpoints/last.ckpt"
fi
[[ -f "$CKPT" ]] || die "không thấy checkpoint $CKPT"
echo "[12] giai đoạn 1 (E1): $CKPT"

# --- kiểm dữ liệu TRƯỚC khi train: sai đường dẫn chấm mà đợi train xong mới biết là mất một lượt
if [[ $DO_EVAL -eq 1 ]]; then
  for s in test_us test_vn; do
    [[ -d "$EVAL_DATA_ROOT/lmdb/test/$s" ]] || die "thiếu $EVAL_DATA_ROOT/lmdb/test/$s — --eval-data-root phải là thư mục CHA của lmdb/ (evaluate.py tự nối lmdb/test/<tập>)"
  done
fi
for s in train/vn val/vn; do
  [[ -f "$LMDB_VN/$s/data.mdb" ]] || die "thiếu $LMDB_VN/$s/data.mdb — dựng dữ liệu VN 1b trước (docs/p4_finetune_vn.md)"
done

RUN="$DATA_ROOT/runs/crnn_ft_vn/$(date +%Y-%m-%d_%H-%M-%S)"
echo "[12] run=$RUN"
echo "[12] dữ liệu: train/vn + val/vn từ $LMDB_VN -> $FT_ROOT"
echo "[12] epochs=$EPOCHS  batch=$BATCH  workers=$WORKERS  lr=${LR:-theo config}"
if [[ $DRY_RUN -eq 1 ]]; then
  echo "[12] dry-run: dừng trước khi chép dữ liệu, train và chấm"
  exit 0
fi

# --- giai đoạn 2: fine-tune trên VN ------------------------------------------------------------
"$PYTHON" -m trademark_ocr.finetune_vn prepare --lmdb-vn "$LMDB_VN" --out "$FT_ROOT"

train_args=(crnn_ft_vn --accelerator cpu --devices 1 --max-epochs "$EPOCHS"
            --batch-size "$BATCH" --num-workers "$WORKERS")
[[ -n "$LR" ]] && train_args+=(--lr "$LR")
# bọc "…": Hydra cần khi đường dẫn có dấu cách (ổ ngoài, Google Drive)
train_args+=("model.init_from=\"$CKPT\"" "data.root_dir=\"$FT_ROOT\"" "hydra.run.dir=\"$RUN\"")
rc=0
bash "$REPO_ROOT/scripts/05_train.sh" "${train_args[@]}" || rc=$?
[[ $rc -eq 0 ]] || die "train lỗi rc=$rc — xem log ở trên; không ghi DONE, không chấm"
touch "$RUN/DONE"
echo "[12] train xong: $RUN"

BEST="$("$PYTHON" -m trademark_ocr.finetune_vn pick-ckpt "$RUN" --json-out "$RUN/pick_ckpt.json")"
LAST="$RUN/checkpoints/last.ckpt"
if [[ "$BEST" == "$LAST" ]]; then
  echo "[12] checkpoint chọn theo val VN: $BEST (không có checkpoint mang val_accuracy, dùng last.ckpt)"
else
  echo "[12] checkpoint chọn theo val VN: $BEST"
fi

if [[ $DO_EVAL -eq 0 ]]; then
  echo "[12] --no-eval: bỏ qua chấm"
else
  # best là kết quả chính của nhánh C; last để đối chiếu (B/E1 chấm last.ckpt). Trùng file thì chấm một lần.
  tags=(best); ckpts=("$BEST")
  if [[ "$BEST" != "$LAST" && -f "$LAST" ]]; then tags+=(last); ckpts+=("$LAST"); fi
  failed=0
  for k in "${!tags[@]}"; do
    for s in test_us test_vn; do
      echo "[12] chấm ${tags[k]} $s"
      "$PYTHON" -m trademark_ocr.evaluate --ckpt "${ckpts[k]}" --subset "$s" \
        --out "$RUN/eval_${tags[k]}_${s}.csv" --data-root "$EVAL_DATA_ROOT" \
        --device cpu --batch-size 16 --num-workers 0 \
        || { echo "[12] chấm ${tags[k]} $s lỗi" >&2; failed=1; }
    done
  done
  [[ $failed -eq 0 ]] || die "có lượt chấm lỗi (train vẫn DONE): chạy lại riêng lệnh evaluate theo docs/p4_finetune_vn.md"
fi
echo "[12] hoàn tất: $RUN"
