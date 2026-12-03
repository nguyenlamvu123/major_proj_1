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
#   - 50 epoch trên CPU chạy qua nhiều giờ. Train crash (OOM, lỗi tạm) thì script tự thử lại
#     tối đa --attempts lần trong cùng run dir, nạp `checkpoints/last.ckpt` nếu đã có.
#   - Script bị dừng hẳn (mất điện, đóng terminal, kill) thì chạy lại đúng lệnh cũ: script tự
#     tiếp run MỚI NHẤT do nó tạo (có status.log) nếu run đó chưa DONE. Muốn bắt đầu lại từ
#     đầu (ví dụ đổi epoch/batch) thì thêm --fresh.
#   - `ckpt_path` của Lightning khôi phục cả optimizer/scheduler/epoch; `hydra.run.dir` giữ
#     nguyên thư mục run, không đẻ run rỗng.
#   - Mỗi 3 giờ ghi một snapshot (process, epoch gần nhất, RAM/CPU, dung lượng đĩa) vào
#     `$RUN/status.log` để người dùng/agent đọc lại khi quay về.
#   - Khi xong: ghi DONE, chấm test US + VN bằng `trademark_ocr.evaluate` (không đụng reports/).
#
# Dừng: `kill <pid script>` (in ở dòng "[10] script pid=") hoặc `pkill -f 10_train_scratch_50ep`.
# Script dừng luôn train.py rồi thoát, không thử lại; chạy lại script để train tiếp.
# ĐỪNG kill riêng pid train.py: script coi đó là crash và tự thử lại.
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
RETRY_SLEEP=60              # nghỉ giữa hai lần thử: để RAM/đĩa hồi lại sau OOM
FRESH=0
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
    --retry-sleep)  RETRY_SLEEP="$2"; shift 2 ;;
    --fresh)        FRESH=1; shift ;;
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

# pid trong main.pid còn sống VÀ đúng là train.py: pid của run đã chết có thể bị hệ điều hành
# cấp lại cho tiến trình khác, chỉ kiểm `kill -0` sẽ chặn resume oan.
train_alive() {
  local pid="$1"
  [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null \
    && ps -o args= -p "$pid" 2>/dev/null | grep -q "train.py"
}

# Run cần tiếp: chỉ xét run MỚI NHẤT do script này tạo (đánh dấu bằng status.log, run của
# 05_train.sh/09 không có file này). Run đó đã DONE thì mở run mới, không lục lại run dở
# cũ hơn — run dở đã bị thay bằng run sau thì người dùng không còn muốn nó.
RUN=""
if [[ $FRESH -eq 0 ]]; then
  shopt -s nullglob
  cand=("$DATA_ROOT/runs/$MODEL"/*/)
  shopt -u nullglob
  for ((i=${#cand[@]}-1; i>=0; i--)); do       # tên run là timestamp: cuối danh sách = mới nhất
    d="${cand[i]%/}"
    [[ -f "$d/status.log" ]] || continue
    [[ -f "$d/DONE" ]] || RUN="$d"
    break
  done
fi
if [[ -n "$RUN" ]]; then
  old_pid="$(cat "$RUN/main.pid" 2>/dev/null || true)"
  if train_alive "$old_pid"; then
    echo "[10] run $RUN đang chạy (pid $old_pid) — dừng nó trước, hoặc thêm --fresh để mở run mới" >&2
    exit 1
  fi
  if [[ -f "$RUN/checkpoints/last.ckpt" ]]; then
    echo "[A2] tiếp run dang dở $RUN từ last.ckpt"
  else
    echo "[A2] tiếp run dang dở $RUN (chưa có last.ckpt nên train lại từ đầu trong cùng run)"
  fi
fi

STAMP="$(date +%Y-%m-%d_%H-%M-%S)"
RESUMED=1
if [[ -z "$RUN" ]]; then RUN="$DATA_ROOT/runs/$MODEL/$STAMP"; RESUMED=0; fi
LOG_DIR="$DATA_ROOT/logs"
mkdir -p "$RUN" "$LOG_DIR"
LOG="$LOG_DIR/${MODEL}_${TAG}_${STAMP}.log"
STATUS="$RUN/status.log"
# Run tiếp thì giữ status.log cũ (lịch sử snapshot của các lần trước), chỉ run mới mới tạo trắng.
[[ $RESUMED -eq 1 ]] || : > "$STATUS"

snapshot() {
  local pid="${MAIN_PID:-}"
  [[ -n "$pid" ]] || pid="$(cat "$RUN/main.pid" 2>/dev/null || true)"
  {
    echo "===== $(date '+%Y-%m-%d %H:%M:%S %Z') ====="
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
      echo "process: alive (pid $pid, $(ps -o etime= -p "$pid" | tr -d ' ') elapsed)"
      ps -o pid,etime,%cpu,rss,cmd -p "$pid" | tail -1 || true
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
  # sleep chạy nền + wait để TERM từ script cha cắt ngay giấc ngủ 3 giờ, không để sleep mồ côi.
  local sleep_pid=""
  trap 'kill "$sleep_pid" 2>/dev/null; exit 0' TERM
  while true; do
    snapshot
    sleep "$STATUS_EVERY" & sleep_pid=$!
    wait "$sleep_pid"
  done
}
# Monitor chỉ ghi vào status.log: tách khỏi stdout/stderr để không giữ pipe/terminal của người gọi.
monitor </dev/null >/dev/null 2>&1 &
MON_PID=$!

MAIN_PID=""
STOP_RC=0
# Dừng theo yêu cầu (kill/pkill script, Ctrl-C): dừng luôn train.py chạy nền; vòng lặp thấy
# STOP_RC thì thoát chứ không coi là crash để thử lại.
on_stop() {
  STOP_RC="$1"
  if [[ -n "$MAIN_PID" ]]; then kill -TERM "$MAIN_PID" 2>/dev/null || true; fi
}
trap 'on_stop 143' TERM
trap 'on_stop 130' INT
cleanup() {
  kill "$MON_PID" 2>/dev/null || true
  if [[ -n "$MAIN_PID" ]] && kill -0 "$MAIN_PID" 2>/dev/null; then kill -TERM "$MAIN_PID" 2>/dev/null || true; fi
}
trap cleanup EXIT

echo "[10] run=$RUN"
echo "[10] log=$LOG"
echo "[10] data=$LMDB  epochs=$EPOCHS  batch=$BATCH  workers=$WORKERS"
echo "[10] script pid=$$"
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

  "${cmd[@]}" >> "$LOG" 2>&1 &
  MAIN_PID=$!
  # tín hiệu đến trước khi có MAIN_PID thì on_stop chưa kill được ai: dừng train.py vừa khởi động
  if [[ $STOP_RC -ne 0 ]]; then kill -TERM "$MAIN_PID" 2>/dev/null || true; fi
  echo "$MAIN_PID" > "$RUN/main.pid"
  echo "[10] pid=$MAIN_PID"
  # `|| rc=$?`: dưới `set -e`, `wait` trả mã khác 0 (train crash) sẽ giết luôn script và vòng
  # thử lại không bao giờ chạy. Tín hiệu dừng cũng làm `wait` trả về sớm (>128) rồi chạy trap.
  rc=0
  wait "$MAIN_PID" || rc=$?
  if [[ $STOP_RC -ne 0 ]]; then
    wait "$MAIN_PID" 2>/dev/null || true       # đợi train.py thoát hẳn sau TERM
    echo "[A3] nhận tín hiệu dừng: đã dừng train pid $MAIN_PID, không thử lại; chạy lại script để train tiếp run này"
    exit "$STOP_RC"
  fi
  echo "[10] attempt $attempt kết thúc rc=$rc lúc $(date '+%F %T')"
  if [[ $rc -eq 0 ]]; then ok=1; break; fi
  snapshot
  if (( attempt < ATTEMPTS )); then
    if [[ -f "$RUN/checkpoints/last.ckpt" ]]; then
      echo "[A1] attempt $attempt lỗi rc=$rc: thử lại sau $RETRY_SLEEP giây, train tiếp từ last.ckpt"
    else
      echo "[A1] attempt $attempt lỗi rc=$rc: thử lại sau $RETRY_SLEEP giây, chưa có last.ckpt nên train lại từ đầu trong cùng run"
    fi
    # sleep nền + wait: tín hiệu dừng trong lúc nghỉ được xử lý ngay, không đợi hết RETRY_SLEEP
    sleep "$RETRY_SLEEP" & wait $! || true
    if [[ $STOP_RC -ne 0 ]]; then
      echo "[A3] nhận tín hiệu dừng trong lúc chờ thử lại: không thử lại; chạy lại script để train tiếp run này"
      exit "$STOP_RC"
    fi
  fi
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
