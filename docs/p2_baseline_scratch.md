# P2 — Baseline train từ đầu và kiểm tra "loss train > val_loss"

*Nhánh `18-baseline-scratch`. Code đã chuẩn bị, **chưa chạy**. Viết ngày 01/12/2026.*

- **Mục đích:** trả lời hai góp ý ở buổi trình bày checkpoint 1:
  - #3 "nên thử nghiệm 1 kiến trúc train từ đầu để làm baseline";
  - #6 "crnn: val tốt hơn train??".
- **Người đọc:** người chạy thí nghiệm trên máy CPU (hoặc Colab).
- **Phạm vi:** một run train mới (`crnn` từ đầu, 8 epoch) và các lượt chấm trên tập con của train.
  Không đổi dữ liệu và không đổi các run cũ.

## Vì sao cần

| Góp ý | Hiện trạng | Thí nghiệm này bổ sung |
|---|---|---|
| #3 baseline từ đầu | Báo cáo kết luận "fine-tune thắng train từ đầu" bằng cách so `svtrctc` (từ đầu, 10 epoch) với `crnn_ft` (20 epoch). Hai bên khác cả kiến trúc lẫn số epoch, nên chưa đủ căn cứ. | Cặp **cùng kiến trúc, cùng cấu hình**: `crnn` từ đầu và `crnn_ft` (run `crnn_ft/2026-11-04_21-58-41`), đều 8 epoch, batch 64. `configs/hydra/tm_crnn.yaml` và `tm_crnn_ft.yaml` chỉ khác nhau ở phần khởi tạo trọng số. |
| #6 val tốt hơn train | Loss train tính trên ảnh đã augment, lấy trung bình cả epoch, với BatchNorm ở chế độ train. Accuracy trên tập train thì chưa từng được đo. | Chấm từng checkpoint trên **2.846 ảnh train**, không augment và ở chế độ eval, đúng cách chấm val. Nếu accuracy trên tập này ≥ val, câu hỏi được trả lời bằng số liệu. |

## A. Train `crnn` từ đầu (cặp với `crnn_ft` 8 epoch)

**Ước tính:** khoảng 2,5 giờ CPU. Con số này suy từ `crnn_ft` 8 epoch trên máy chính; máy yếu hơn sẽ lâu hơn.

```bash
cd <repo>
bash scripts/09_full_pipeline_cpu.sh --only setup          # máy chưa có .venv
bash scripts/09_full_pipeline_cpu.sh --dry-run --accelerator cpu --only train \
     --models crnn --max-epochs 8 --batch-size 64           # phải ra: train:crnn | run | từ đầu, 8 epoch, batch 64
bash scripts/09_full_pipeline_cpu.sh --accelerator cpu --only train \
     --models crnn --max-epochs 8 --batch-size 64
```

- **Không đặt `--max-hours`:** pipeline sẽ tự cắt bớt số epoch theo ngân sách, và khi đó cặp so sánh không còn cùng 8 epoch.
- **Bị ngắt giữa chừng** (OOM, tắt máy): chạy lại đúng lệnh trên. Pipeline sẽ train tiếp chính run đó, giữ nguyên 8 epoch và batch 64.
- **Run bị ghi `UNDERTRAINED`** (val gần 0% sau 8 epoch) thì đó vẫn là một kết quả hợp lệ của baseline. Khi đó `06_eval.sh` sẽ bỏ qua run này, nên phải chấm trực tiếp:
  ```bash
  CK=$(ls -dt data/runs/crnn/*/checkpoints/last.ckpt | head -1)
  for s in test_us test_vn; do
    .venv/bin/python -m trademark_ocr.evaluate --ckpt "$CK" --subset $s \
      --out reports/crnn_${s#test_}.csv --device cpu --batch-size 8 --num-workers 0
  done
  ```

**Chấm test** (khoảng 3–4 phút CPU; tự vẽ lại `final_summary.md` và các đồ thị):

```bash
bash scripts/06_eval.sh --only crnn
```

**Ghi vào báo cáo:** điền một bảng cặp như sau.

| | `crnn` (từ đầu) | `crnn_ft` (pretrained) | Chênh |
|---|---|---|---|
| Cấu hình | 8 epoch, batch 64 | 8 epoch, batch 64 (run `2026-11-04_21-58-41`) | — |
| val_accuracy tốt nhất | ⟨`reports/figures/train_curves.md`⟩ | 74,07% | |
| Test US / VN | ⟨`reports/final_summary.md`⟩ | 73,0% / 18,3% (`docs/nhat_ky_chay.md`, lần 1) | |

Muốn chấm lại `crnn_ft` 8 epoch bằng code hiện tại thì dùng lệnh dưới. Không dùng `06_eval.sh`, vì script này luôn chọn run `crnn_ft` mới nhất (bản 20 epoch).

```bash
mkdir -p reports/pair
for s in test_us test_vn; do
  .venv/bin/python -m trademark_ocr.evaluate \
    --ckpt data/runs/crnn_ft/2026-11-04_21-58-41/checkpoints/last.ckpt --subset $s \
    --out reports/pair/crnn_ft_8ep_${s#test_}.csv --device cpu --batch-size 8 --num-workers 0
done
```

## B. Chấm trên tập con của train (góp ý #6)

1. **Lấy tập con.** Lấy 2.846 mẫu ngẫu nhiên (bằng cỡ tập val) từ LMDB train, seed 1111. Kết quả ghi vào `data/lmdb/test/train_sample/` kèm `sample_info.json`, trong đó có chỉ số gốc của từng mẫu.
   ```bash
   .venv/bin/python -m trademark_ocr.build_lmdb --subset train_sample \
     --sample-from data/lmdb/train/trademark --n 2846 --seed 1111
   ```
   Chạy lại lần nữa thì lệnh dừng với thông báo "đã có LMDB". Muốn lấy lại tập con thì xoá thư mục `data/lmdb/test/train_sample` trước.
2. **Chấm từng model.** CSV được ghi vào thư mục con `reports/train_sample/`. `report.py` và bước lưu trữ của `06_eval.sh` chỉ đụng tới file `reports/*_us.csv` và `*_vn.csv`, nên thư mục con này không lẫn vào bảng test.
   ```bash
   for m in crnn_ft parseq_ft trba_ft svtrctc crnn; do
     CK=$(ls -dt data/runs/$m/*/checkpoints/last.ckpt 2>/dev/null | head -1); [ -z "$CK" ] && continue
     .venv/bin/python -m trademark_ocr.evaluate --ckpt "$CK" --subset train_sample \
       --out reports/train_sample/$m.csv --device cpu --batch-size 8 --num-workers 0
   done
   .venv/bin/python - <<'PY'
   import json, glob, os
   for p in sorted(glob.glob("reports/train_sample/*.summary.json")):
       d = json.load(open(p))
       print(f"{os.path.basename(p).split('.')[0]:10s} train(không augment) acc={d['accuracy']*100:.2f}%  1-NED={d['one_minus_ned']*100:.2f}%")
   PY
   ```
3. **So với val.** Đặt cạnh val_accuracy của **chính checkpoint đó**, lấy ở cột "Checkpoint đem chấm test" trong báo cáo mục 2.5. Cách đọc:
   - **Accuracy train-sample ≥ val:** model không kém hơn trên train. Loss train cao hơn chỉ vì cách đo lúc train (augment, trung bình cả epoch, BatchNorm ở chế độ train). Không có điều gì bất thường.
   - **Accuracy train-sample < val rõ rệt:** cần điều tra tiếp, ví dụ nhãn train bẩn hơn val, hoặc lỗi khi chia tập.

**Lưu ý về CRNN:** CRNN của parseq **không có dropout**. Báo cáo hiện ghi "có dropout" ở bảng mục 2.5; nhánh `17-bao-cao-gop-y` đã sửa câu này.

## C. Chạy 50 epoch tự động (qua đêm, có resume + snapshot)

Cặp so sánh chính vẫn là **8 epoch** (cùng ngân sách với `crnn_ft`). Nếu có thời gian chạy dài hơn, dùng script dưới để chạy **50 epoch** — đây là baseline mạnh hơn, không thay đổi kết luận của cặp 8 epoch.

```bash
ROOT=/media/zaibachkhoa/AC84-F995/trademark_scratch   # checkpoint/log (ổ ngoài)
LMDB=/tmp/opencode/tm_lmdb                            # symlink tới <repo>/data/lmdb
DATA_ROOT="$ROOT" bash scripts/10_train_scratch_50ep.sh \
  --data-root "$ROOT" --lmdb "$LMDB" \
  --epochs 50 --batch-size 64 --num-workers 2
```

- **Tự thử lại khi train crash:** script thử lại trong cùng run, nạp `checkpoints/last.ckpt` nếu đã có (khôi phục optimizer/scheduler/epoch), tối đa `--attempts` lần (mặc định 5), nghỉ `--retry-sleep` giây (mặc định 60) giữa hai lần. Mỗi lần thử lại in một dòng `[A1]`.
- **Chạy lại sau khi script bị dừng hẳn** (mất điện, đóng terminal, `kill`): chạy lại đúng lệnh cũ. Script tự tiếp run mới nhất do nó tạo nếu run đó chưa có `DONE` (in dòng `[A2]`). Muốn bắt đầu lại từ đầu, ví dụ khi đổi epoch hay batch, thì thêm `--fresh`. Nếu run đó vẫn đang chạy thì script từ chối và thoát 1.
- **Thời gian (máy 4 nhân/8 luồng, CPU):** đo thực tế epoch 0 mất ~28 phút (801 batch + val 2.846 ảnh), nên 50 epoch ước khoảng **22–24 giờ**. Checkpoint top-3 + `last` ~130 MB mỗi file.
- **Snapshot 3 giờ/lần:** `$RUN/status.log` ghi process còn sống, checkpoint gần nhất, RAM/CPU, dung lượng đĩa và 8 dòng log cuối.
- **Khi xong:** ghi `DONE`; tự chấm `test_us` + `test_vn` ra `$RUN/eval_*.csv` (không đụng `reports/`).
- **Ổ ngoài vfat không tạo được symlink**, nên `--lmdb` phải trỏ tới thư mục thật (hoặc symlink nằm trên ext4, ví dụ `/tmp/opencode/tm_lmdb`).
- Chạy nền, sống sau khi đóng terminal:
  ```bash
  setsid nohup env DATA_ROOT="$ROOT" bash scripts/10_train_scratch_50ep.sh \
    --data-root "$ROOT" --lmdb "$LMDB" --epochs 50 --batch-size 64 --num-workers 2 \
    >> "$ROOT/logs/nohup_scratch50.log" 2>&1 < /dev/null &
  ```
- **Dừng:** `kill <pid script>` (pid in ở dòng `[10] script pid=`), hoặc `pkill -f 10_train_scratch_50ep`. Script dừng luôn `train.py` rồi thoát với mã 143, không thử lại (in dòng `[A3]`). **Đừng kill riêng pid `train.py`** (dòng `[10] pid=`): script coi đó là crash và tự thử lại.
- **Đang có run 50 epoch chạy bằng bản script cũ** thì đừng `git pull`/`checkout` nhánh này vào đúng thư mục đó cho tới khi run xong: bash đọc script dần trong lúc chạy, sửa file giữa chừng có thể làm script chạy sai. Bản cũ không tự thử lại; nếu nó chết, chạy bản mới là tiếp được run đó từ `last.ckpt`.

## Bước tiếp theo

| Việc | Người làm | Khi nào |
|---|---|---|
| Chạy mục A (một đêm CPU) và mục B (khoảng 20 phút CPU) | người chạy thí nghiệm | trước buổi checkpoint 2 |
| Điền bảng cặp và kết quả train-sample vào `BAO_CAO_TONG_KET_DAT_LIEU_HUAN_LUYEN.md` (mục 2.4, nhận xét 2 và ô giải thích ở 2.5) | người viết báo cáo | sau khi chạy |
