#!/usr/bin/env bash
# =====================================================================
# Nhánh C (báo cáo mục 1.4): fine-tune 2 giai đoạn  51.230 US → 1.000 VN, val 500 VN.
#
#   bash scripts/12_finetune_vn.sh --data-root <ROOT> \
#     --lmdb-vn <repo>/data/lmdb_vn --eval-data-root <repo>/data [--model parseq|crnn] [--dry-run]
#
# --model parseq (mặc định, người dùng chốt 03/12/2026): PARSeq có pretrained.
#   Giai đoạn 1 = parseq_ft (pretrained baudm/parseq → 51.230 US, dòng PARSeq-FT của báo cáo) —
#   KHÔNG train lại. Mặc định lấy run mới nhất trong <ROOT>/runs/parseq_ft và bắt buộc run đó đã
#   DONE. Giai đoạn 2 = tm_parseq_ft_vn, mặc định 30 epoch, run ở <ROOT>/runs/parseq_ft_vn_c.
# --model crnn: giai đoạn 1 = E1 (CRNN từ đầu 50 epoch, scripts/10_train_scratch_50ep.sh; chỉ xét
#   run có status.log do script 10 tạo). Giai đoạn 2 = tm_crnn_ft_vn, mặc định 100 epoch để mỗi
#   mẫu VN được thấy 100 lần như ở B (mix = US + VN×2, 50 epoch). Run ở <ROOT>/runs/crnn_ft_vn.
# Cả hai: --init <file .ckpt | run dir giai đoạn 1> thay cho cách tự tìm; giai đoạn 2 nạp
#   last.ckpt của giai đoạn 1 (init_from) rồi train trên lmdb_vn/train/vn (1.000 VN của 1b), val
#   CHỈ 500 VN (lmdb_vn/val/vn). Dữ liệu được chép sang <ROOT>/lmdb_ft_vn
#   (python -m trademark_ocr.finetune_vn prepare) vì lmdb_vn/val còn chứa val US của nhánh B.
# Chấm: checkpoint val VN tốt nhất (finetune_vn pick-ckpt) và last.ckpt, trên test_us và test_vn
#   ở <eval-data-root>/lmdb/test (test_vn = holdout 500 mẫu của 1b) -> <run>/eval_<best|last>_<tập>.csv.
#   Chấm không đụng reports/.
# C2 (hướng 2, 11/12/2026):
#   --upper-labels   viết HOA nhãn VN train/val (giữ dấu), cùng quy ước với nhãn USPTO mà giai đoạn 1
#                    đã học; test giữ nhãn gốc (thước đo chính bỏ hoa/thường tự viết HOA hai phía).
#   --us-mix N       trộn N mẫu US (seed 1111) từ --us-lmdb (mặc định <ROOT>/lmdb/train/trademark,
#                    chính tập giai đoạn 1 đã train) vào train/vn/us để giảm quên US; val vẫn chỉ VN.
#   Có cờ thì thư mục dữ liệu và run thêm hậu tố _hoa / _us<N> (vd lmdb_ft_vn_hoa_us788,
#   runs/parseq_ft_vn_c_hoa_us788) để không đè lên dữ liệu và run C cũ.
#   Lưu ý lr: parseq nhân model.lr với batch/256 (strhub/models/base.py), nhưng lr của SWA (25% epoch
#   cuối) lấy model.lr CHƯA nhân (train.py). Giảm batch vì thế không làm model học nhiều hơn, còn làm
#   lr giai đoạn SWA vượt đỉnh lr; muốn thêm bước cập nhật thì tăng --epochs, giữ batch 64.
# =====================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-$(command -v python3 || command -v python)}"
DATA_ROOT="${DATA_ROOT:-$REPO_ROOT/data}"
LMDB_VN=""
FT_ROOT=""
EVAL_DATA_ROOT=""
INIT=""
MODEL=parseq
EPOCHS=""
BATCH=64
WORKERS=2
LR=""
UPPER=0
US_MIX=0
US_LMDB=""
DO_EVAL=1
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --data-root)      DATA_ROOT="$2"; shift 2 ;;
    --lmdb-vn)        LMDB_VN="$2"; shift 2 ;;
    --ft-root)        FT_ROOT="$2"; shift 2 ;;
    --eval-data-root) EVAL_DATA_ROOT="$2"; shift 2 ;;
    --model)          MODEL="$2"; shift 2 ;;
    --init)           INIT="$2"; shift 2 ;;
    --epochs)         EPOCHS="$2"; shift 2 ;;
    --batch-size)     BATCH="$2"; shift 2 ;;
    --num-workers)    WORKERS="$2"; shift 2 ;;
    --lr)             LR="$2"; shift 2 ;;
    --upper-labels)   UPPER=1; shift ;;
    --us-mix)         US_MIX="$2"; shift 2 ;;
    --us-lmdb)        US_LMDB="$2"; shift 2 ;;
    --no-eval)        DO_EVAL=0; shift ;;
    --dry-run)        DRY_RUN=1; shift ;;
    *) echo "tham số lạ: $1" >&2; exit 2 ;;
  esac
done
# so sánh số của bash với chuỗi lạ thì lỗi giữa chừng hoặc coi như 0 (chạy C mà tưởng có trộn US)
[[ "$US_MIX" =~ ^[0-9]+$ ]] || { echo "[12] --us-mix phải là số nguyên ≥ 0: $US_MIX" >&2; exit 2; }
US_MIX=$((10#$US_MIX))
SUFFIX=""
[[ $UPPER -eq 1 ]] && SUFFIX+="_hoa"
[[ $US_MIX -gt 0 ]] && SUFFIX+="_us$US_MIX"
# mặc định tính SAU khi đọc --data-root, để cả bộ đường dẫn đi theo cùng một DATA_ROOT
LMDB_VN="${LMDB_VN:-$DATA_ROOT/lmdb_vn}"
FT_ROOT="${FT_ROOT:-$DATA_ROOT/lmdb_ft_vn$SUFFIX}"
US_LMDB="${US_LMDB:-$DATA_ROOT/lmdb/train/trademark}"
EVAL_DATA_ROOT="${EVAL_DATA_ROOT:-$DATA_ROOT}"
# Mỗi mô hình có giai đoạn 1 riêng: tên hiển thị, thư mục run, config giai đoạn 2, thư mục run nhánh C.
case "$MODEL" in
  parseq) S1_NAME=parseq_ft; S1_DIR=parseq_ft; S1_HINT="run parseq_ft (scripts/05_train.sh parseq_ft)"
          FT_MODEL=parseq_ft_vn; RUN_PARENT=parseq_ft_vn_c; EPOCHS="${EPOCHS:-30}" ;;
  crnn)   S1_NAME=E1; S1_DIR=crnn; S1_HINT="run E1 (scripts/10_train_scratch_50ep.sh)"
          FT_MODEL=crnn_ft_vn; RUN_PARENT=crnn_ft_vn; EPOCHS="${EPOCHS:-100}" ;;
  *) echo "[12] --model phải là parseq hoặc crnn: $MODEL" >&2; exit 2 ;;
esac
RUN_PARENT+="$SUFFIX"

export DATA_ROOT
export PYTHONPATH="$REPO_ROOT/compat:$REPO_ROOT/src:$REPO_ROOT/third_party/parseq${PYTHONPATH:+:$PYTHONPATH}"
die() { echo "[12] $*" >&2; exit 1; }

# --- giai đoạn 1: checkpoint parseq_ft | E1 ---------------------------------------------------
if [[ -n "$INIT" ]]; then
  if [[ -d "$INIT" ]]; then
    [[ -f "$INIT/DONE" ]] || die "run $INIT chưa có DONE ($S1_NAME chưa train xong) — đợi xong hoặc trỏ --init tới một file .ckpt"
    CKPT="$INIT/checkpoints/last.ckpt"
  else
    CKPT="$INIT"
  fi
else
  # Chỉ xét run MỚI NHẤT; run đó chưa DONE thì dừng chứ không lùi về run cũ hơn: giai đoạn 1 trong
  # báo cáo là run mới nhất. Glob [0-9]* = thư mục ngày giờ của hydra; bỏ "multirun/" (sweep) vì
  # tên đó xếp sau mọi ngày giờ. CRNN còn phải là run do script 10 tạo (có status.log; run crnn
  # 8 epoch của 05/09 không có).
  shopt -s nullglob
  cand=("$DATA_ROOT/runs/$S1_DIR"/[0-9]*/)
  shopt -u nullglob
  S1=""
  for ((i=${#cand[@]}-1; i>=0; i--)); do
    d="${cand[i]%/}"
    if [[ "$MODEL" != crnn || -f "$d/status.log" ]]; then S1="$d"; break; fi
  done
  [[ -n "$S1" ]] || die "không thấy $S1_HINT trong $DATA_ROOT/runs/$S1_DIR — truyền --init <file .ckpt | run dir $S1_NAME>"
  [[ -f "$S1/DONE" ]] || die "run $S1_NAME mới nhất $S1 chưa có DONE (đang train hoặc đã dừng) — đợi xong hoặc truyền --init"
  CKPT="$S1/checkpoints/last.ckpt"
fi
[[ -f "$CKPT" ]] || die "không thấy checkpoint $CKPT"
echo "[12] giai đoạn 1 ($S1_NAME): $CKPT"

# --- kiểm dữ liệu TRƯỚC khi train: sai đường dẫn chấm mà đợi train xong mới biết là mất một lượt
if [[ $DO_EVAL -eq 1 ]]; then
  for s in test_us test_vn; do
    [[ -d "$EVAL_DATA_ROOT/lmdb/test/$s" ]] || die "thiếu $EVAL_DATA_ROOT/lmdb/test/$s — --eval-data-root phải là thư mục CHA của lmdb/ (evaluate.py tự nối lmdb/test/<tập>)"
  done
fi
for s in train/vn val/vn; do
  [[ -f "$LMDB_VN/$s/data.mdb" ]] || die "thiếu $LMDB_VN/$s/data.mdb — dựng dữ liệu VN 1b trước (docs/p4_finetune_vn.md)"
done
if [[ $US_MIX -gt 0 ]]; then
  [[ -f "$US_LMDB/data.mdb" ]] || die "thiếu $US_LMDB/data.mdb — --us-lmdb phải là LMDB train US (tập giai đoạn 1 đã train)"
fi

RUN="$DATA_ROOT/runs/$RUN_PARENT/$(date +%Y-%m-%d_%H-%M-%S)"
echo "[12] run=$RUN"
echo "[12] dữ liệu: train/vn + val/vn từ $LMDB_VN -> $FT_ROOT"
[[ $UPPER -eq 1 ]] && echo "[12] nhãn VN viết HOA (giữ dấu) ở train/vn và val/vn; test giữ nhãn gốc"
[[ $US_MIX -gt 0 ]] && echo "[12] trộn US: $US_MIX mẫu từ $US_LMDB -> train/vn/us (val chỉ có VN)"
echo "[12] epochs=$EPOCHS  batch=$BATCH  workers=$WORKERS  lr=${LR:-theo config}"
if [[ $DRY_RUN -eq 1 ]]; then
  echo "[12] dry-run: dừng trước khi chép dữ liệu, train và chấm"
  exit 0
fi

# --- giai đoạn 2: fine-tune trên VN ------------------------------------------------------------
prep_args=(--lmdb-vn "$LMDB_VN" --out "$FT_ROOT")
[[ $UPPER -eq 1 ]] && prep_args+=(--upper)
[[ $US_MIX -gt 0 ]] && prep_args+=(--us-lmdb "$US_LMDB" --us-n "$US_MIX")
"$PYTHON" -m trademark_ocr.finetune_vn prepare "${prep_args[@]}"

train_args=("$FT_MODEL" --accelerator cpu --devices 1 --max-epochs "$EPOCHS"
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
