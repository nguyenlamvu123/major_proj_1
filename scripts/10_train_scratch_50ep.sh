#!/usr/bin/env bash
# =====================================================================
# Baseline CRNN train TỪ ĐẦU, mặc định 50 epoch, có auto-resume + snapshot 3 giờ/lần.
#
#   bash scripts/10_train_scratch_50ep.sh \
#     --data-root /media/.../trademark_scratch \
#     --lmdb /tmp/opencode/tm_lmdb \
#     --epochs 50 --batch-size 64 --num-workers 4
#
# Vì sao cần script này (thay vì gọi 05_train.sh một lần):
#   - 50 epoch trên CPU chạy qua nhiều giờ; nếu crash (OOM, mất điện tạm thời, người dùng
#     đóng terminal) thì lần chạy sau tự nạp `checkpoints/last.ckpt` và train tiếp.
#   - `ckpt_path` của Lightning khôi phục cả optimizer/scheduler/epoch; `hydra.run.dir` giữ
#     nguyên thư mục run, không đẻ run rỗng.
#   - Mỗi 3 giờ ghi một snapshot (process, epoch gần nhất, RAM/CPU, dung lượng đĩa) vào
#     `$RUN/status.log` để người dùng/agent đọc lại khi quay về.
#   - Khi xong: ghi DONE, chấm test US + VN bằng `trademark_ocr.evaluate` (không đụng reports/).
#
# Không dùng symlink trong DATA_ROOT: ổ ngoài của máy này là vfat (không tạo được symlink).
# Vì vậy `--lmdb` phải trỏ tới thư mục thật chứa train/ và val/ (có thể là symlink trên ext4).
# =====================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-$(command -v python3 || command -v python)}"
DATA_ROOT="${DATA_ROOT:-$REPO_ROOT/data}"
LMDB="${LMDB:-/tmp/opencode/tm_lmdb}"
EPOCHS=50
BATCH=64
WORKERS=4
ATTEMPTS=5
STATUS_EVERY=10800          # 3 giờ
MODEL=crnn
TAG="scratch50"
DO_EVAL=1

while [[ $# -gt 0 ]]; do
  case "$1" in
    --data-root)    DATA_ROOT="$2"; shift 2 ;;
    --lmdb)         LMDB="$2"; shift 2 ;;
    --epochs)       EPOCHS="$2"; shift 2 ;;
    --batch-size)   BATCH="$2"; shift 2 ;;
    --num-workers)  WORKERS="$2"; shift 2 ;;
    --attempts)     ATTEMPTS="$2"; shift 2 ;;
    --status-every) STATUS_EVERY="$2"; shift 2 ;;
    --tag)          TAG="$2"; shift 2 ;;
    --no-eval)      DO_EVAL=0; shift ;;
    -*) echo "tham số lạ: $1" >&2; exit 2 ;;
    *)  echo "tham số lạ: $1" >&2; exit 2 ;;
  esac
done

export DATA_ROOT
export PYTHONPATH="$REPO_ROOT/compat:$REPO_ROOT/src:$REPO_ROOT/third_party/parseq${PYTHONPATH:+:$PYTHONPATH}"

if [[ ! -d "$LMDB/train/trademark" || ! -d "$LMDB/val" ]]; then
  echo "[10] thiếu LMDB đầy đủ: $LMDB/train/trademark hoặc $LMDB/val" >&2
  exit 1
fi

STAMP="$(date +%Y-%m-%d_%H-%M-%S)"
RUN="$DATA_ROOT/runs/$MODEL/$STAMP"
LOG_DIR="$DATA_ROOT/logs"
mkdir -p "$RUN" "$LOG_DIR"
LOG="$LOG_DIR/${MODEL}_${TAG}_${STAMP}.log"
STATUS="$RUN/status.log"
: > "$STATUS"

snapshot() {
  local pid="${MAIN_PID:-}"
  [[ -n "$pid" ]] || pid="$(cat "$RUN/main.pid" 2>/dev/null || true)"
  {
    echo "===== $(date '+%Y-%m-%d %H:%M:%S %Z') ====="
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
      echo "process: alive (pid $pid, $(ps -o etime= -p "$pid" | tr -d ' ') elapsed)"
      ps -o pid,etime,%cpu,rss,cmd -p "$pid" | tail -1
    else
      echo "process: not running"
    fi
    echo "epochs/checkpoints:"
    ls -lh "$RUN/checkpoints" 2>/dev/null | tail -6 || echo "  (chưa có checkpoint)"
    echo "disk: $(df -h "$DATA_ROOT" | tail -1)"
    echo "ram:  $(free -h | awk 'NR==2{print "used "$3" / "$2", available "$7}')"
    if [[ -f "$LOG" ]]; then
      echo "tail log:"
      tail -n 8 "$LOG" | sed 's/^/  /'
    fi
  } >> "$STATUS" 2>&1
}

monitor() {
  while true; do
    snapshot
    sleep "$STATUS_EVERY"
  done
}
monitor &
MON_PID=$!
trap 'kill "$MON_PID" 2>/dev/null || true' EXIT

echo "[10] run=$RUN"
echo "[10] log=$LOG"
echo "[10] data=$LMDB  epochs=$EPOCHS  batch=$BATCH  workers=$WORKERS"
snapshot

ok=0
for ((attempt=1; attempt<=ATTEMPTS; attempt++)); do
  echo "[10] ===== attempt $attempt/$ATTEMPTS ($(date '+%F %T')) ====="
  cmd=("$PYTHON" "$REPO_ROOT/third_party/parseq/train.py"
       --config-dir "$REPO_ROOT/configs/hydra" --config-name "tm_$MODEL"
       "trainer.accelerator=cpu" "trainer.devices=1"
       "trainer.max_epochs=$EPOCHS"
       "model.batch_size=$BATCH" "data.num_workers=$WORKERS"
       "data.root_dir=\"$LMDB\"")
  if [[ -f "$RUN/checkpoints/last.ckpt" ]]; then
    cmd+=("ckpt_path=\"$RUN/checkpoints/last.ckpt\"" "hydra.run.dir=\"$RUN\"")
    echo "[10] resume từ $RUN/checkpoints/last.ckpt"
  else
    cmd+=("hydra.run.dir=\"$RUN\"")
  fi

  set +e
  "${cmd[@]}" >> "$LOG" 2>&1 &
  MAIN_PID=$!
  echo "$MAIN_PID" > "$RUN/main.pid"
  set -e
  echo "[10] pid=$MAIN_PID"
  wait "$MAIN_PID"; rc=$?
  echo "[10] attempt $attempt kết thúc rc=$rc lúc $(date '+%F %T')"
  if [[ $rc -eq 0 ]]; then ok=1; break; fi
  snapshot
  sleep 60
done

if [[ $ok -ne 1 ]]; then
  echo "[10] THẤT BẠI sau $ATTEMPTS lần; xem $LOG" | tee -a "$STATUS"
  exit 1
fi

touch "$RUN/DONE"
echo "[10] train xong $EPOCHS epoch: $RUN" | tee -a "$STATUS"

if [[ "$DO_EVAL" -eq 1 ]]; then
  CKPT="$RUN/checkpoints/last.ckpt"
  # evaluate.py nhận DATA_ROOT rồi tự thêm /lmdb/<tập>. Nếu --lmdb không tên là "lmdb",
  # phải trỏ EVAL_DATA_ROOT tới thư mục cha có symlink lmdb -> thư mục đó.
  EVAL_DATA_ROOT="${EVAL_DATA_ROOT:-$(dirname "$LMDB")}"
  if [[ -f "$CKPT" ]]; then
    for subset in test_us test_vn; do
      echo "[10] eval $subset ..."
      "$PYTHON" -m trademark_ocr.evaluate \
        --ckpt "$CKPT" --subset "$subset" \
        --out "$RUN/eval_${subset}.csv" \
        --data-root "$EVAL_DATA_ROOT" --device cpu --batch-size 16 --num-workers 0 \
        >> "$LOG" 2>&1 || echo "[10] eval $subset lỗi (không chặn DONE)"
    done
  fi
fi

snapshot
echo "[10] hoàn tất: $RUN" | tee -a "$STATUS"
