# Bàn giao nhánh C (fine-tune 2 giai đoạn, PARSeq): 03/12/2026

- **Mục đích:** báo cho AI hoặc người đang chạy E1/B trên máy kia biết nhánh C đã được làm gì, đang chạy ở đâu, kết quả sẽ về dạng nào và việc gì còn lại.
- **Người đọc:** AI hoặc người trên máy chạy E1 (CRNN từ đầu, 50 epoch) và B (chia `test_vn` 2.000 theo thiết kế 1b).
- **Phạm vi:** nhánh C của bảng "Thiết kế nên chạy (3 nhánh, cùng ngân sách)", báo cáo mục 1.4. Không đụng tới E1/B.

## 1. Tóm tắt

| Mục | Nội dung |
|---|---|
| Mô hình | **PARSeq có pretrained.** Người dùng chốt ngày 03/12; khớp với dòng C gốc của bảng 1.4 (`tm_parseq_ft_vn`) |
| Giai đoạn 1 | `parseq_ft` (pretrained `baudm/parseq` → 51.230 US, 7 epoch), run `data/runs/parseq_ft/2026-11-05_20-59-08`, `last.ckpt`. Đây là checkpoint báo cáo dùng cho PARSeq-FT (US 88,69%, VN 2.000 là 27,60%). **Không train lại** |
| Giai đoạn 2 | Fine-tune **30 epoch** trên `train/vn` (1.000 VN của 1b); val **chỉ** `val/vn` (500 VN); lr 1,4e-4 theo config (giả định, chưa dò); batch 64 |
| Test | `test_us` (2.847) + `test_vn` 500 mẫu holdout của 1b, **cùng bộ test với B** |
| Chọn checkpoint | `val_accuracy` cao nhất trên val 500 VN (`pick_ckpt.json`). Chấm cả `best` và `last` |
| Trạng thái | Hẹn chạy trên máy admin3t lúc **17:56 ngày 03/12/2026**, ước xong khoảng 19:00. **Máy kia không cần chạy C** |

## 2. Code: nhánh `20-finetune-vn` (đã push)

- Nhánh tách từ `19-train-vn` (1fe648a). Đã thử `git merge-tree`: gộp sạch với `19-train-vn` (a4709e8, đã có 19-fix) và với `18-baseline-scratch-fix`.
- **Các file chính:**
  - `scripts/12_finetune_vn.sh`: tuỳ chọn `--model parseq|crnn`, mặc định `parseq`.
    - Tự lấy run `parseq_ft` mới nhất, bắt buộc có `DONE`, bỏ qua `multirun/`.
    - Chép dữ liệu, train, ghi `DONE`, chọn checkpoint, rồi chấm.
  - `src/trademark_ocr/finetune_vn.py`:
    - `prepare` chép `train/vn` và `val/vn` sang `lmdb_ft_vn`, để val không lẫn US.
    - `pick-ckpt` chọn checkpoint theo val VN.
  - `configs/hydra/tm_crnn_ft_vn.yaml`: chỉ dùng cho biến thể `--model crnn` (giai đoạn 1 = E1).
  - `docs/p4_finetune_vn.md`: hướng dẫn đầy đủ.
- **Test:**
  - Golden testcase139–164.
  - Toàn bộ golden test của nhánh (125 test) pass trên admin3t, với torch 2.15 CPU.

## 3. Dữ liệu C đã dùng

- **Nguồn:** bản xuất Google Drive của máy kia (`data-20261203T052740Z-1-00{1,2}`) cùng ba file `processed/split_vn_{train,val,test}_1b.csv`.
- **Đã kiểm trên admin3t:**
  - Ba LMDB 1.000 / 500 / 500 khớp với ba CSV, cả nhãn lẫn thứ tự.
  - Ba phần không trùng ảnh nào với nhau.
  - Gộp lại đúng bằng 2.000 mẫu `test_vn` gốc.
- **Nhãn dài:** số nhãn dùng được (≤ 25 ký tự) là 788/1.000 ở train và 394/500 ở val. Trong test có 107/500 nhãn dài hơn 25 ký tự.
- **Máy kia tự kiểm** để chắc rằng B và C dùng cùng một bộ test:
  ```bash
  md5sum data/lmdb/test/test_vn/data.mdb   # phải là 62ceddc65ca164603eba5e85e1c9ecdd (500 mẫu 1b)
  md5sum data/lmdb/test/test_us/data.mdb   # phải là fdcaa72a00a34e229672b2234ed2a5f9
  ```

## 4. Đã chạy gì trên admin3t

- **Chạy thử 4 batch:**
  - Nạp đủ 175/175 tensor từ `parseq_ft`.
  - Khoảng 5,6 giây/bước train và 2,2 giây/batch val; RAM đỉnh 4,6 GB.
  - Chấm thử 32 mẫu chạy được và tự nhận lớp PARSeq.
- **Lần chạy 13:44 bị dừng tay** ở epoch 6/30 vì chưa có lệnh chạy, và **đã xoá**. Không dùng bất kỳ số liệu nào của lần đó.
- **Lệnh hẹn giờ** nằm ở `data/logs/hen_gio_nhanh_c.sh`; log ở `data/logs/finetune_vn_c.log`:
  ```bash
  PYTHON=<repo>/.venv/bin/python bash scripts/12_finetune_vn.sh --data-root <repo>/data \
    --lmdb-vn <repo>/data/1b/lmdb_vn --eval-data-root <repo>/data/1b
  ```

## 5. Kết quả sẽ về dạng nào

Kết quả nằm trên admin3t ở `data/runs/parseq_ft_vn_c/<giờ>/`:
- `eval_best_test_us.csv`, `eval_best_test_vn.csv`, kèm `*.summary.json`: kết quả chính của C.
- `eval_last_test_us.csv`, `eval_last_test_vn.csv`: để đối chiếu cùng tiêu chí với A/B, vì hai nhánh này chấm `last.ckpt`.
- `pick_ckpt.json`, `config/`, `hparams.yaml`, `events.*`, `DONE`.

Gói gọn để mang sang máy kia (vài MB, không kèm checkpoint):
```bash
RUN=$(ls -dt data/runs/parseq_ft_vn_c/*/ | head -1)
tar -czf nhanh_c_ketqua.tgz --exclude='checkpoints' "$RUN" data/logs/finetune_vn_c.log data/lmdb_ft_vn/layout_ft.json
```

## 6. Việc của máy kia

1. `git fetch origin` để có `20-finetune-vn`. Chỉ cần đọc tài liệu và gộp code khi gộp nhánh; **không chạy lại C**.
2. Chạy hai lệnh `md5sum` ở mục 3 để chắc rằng test của B trùng test của C.
3. Hoàn tất E1/B rồi chấm trên **cùng** `test_us` 2.847 + `test_vn` 500.
4. Khi có gói kết quả C:
   - Chép CSV vào `reports/parseq_ft_vn_c_{us,vn}.csv`.
   - Điền bảng "supervised in-domain VN" (A/B/C) ở mục 1.4.
   - Sửa dòng C của bảng "Thiết kế nên chạy": hiện bảng còn ghi "Chưa có nhánh/code triển khai", đổi thành nhánh `20-finetune-vn` và `scripts/12_finetune_vn.sh`.
5. **Tuỳ chọn, nên làm:** chấm `parseq_ft` gốc (chưa fine-tune) trên đúng 500 mẫu test để có mốc zero-shot. Lệnh dưới đây giả định `data/lmdb/test/test_vn` của máy kia là bản 500:
   ```bash
   python3 -m trademark_ocr.evaluate \
     --ckpt data/runs/parseq_ft/2026-11-05_20-59-08/checkpoints/last.ckpt \
     --subset test_vn --out reports/parseq_ft_vn500.csv --data-root data \
     --device cpu --batch-size 16 --num-workers 0
   ```

**Không làm:**
- Chia lại VN.
- Ghi đè `test_vn`.
- So số liệu test 500 với bảng zero-shot 2.000.
- Dò lr/epoch bằng cách nhìn test.
- Push các nhánh `backup-*`.

## 7. Điều cần ghi rõ trong báo cáo

| Mục | Nội dung |
|---|---|
| Kiến trúc khác | C là PARSeq pretrained, còn A/B là CRNN từ đầu. Chênh lệch C–B gồm cả kiến trúc lẫn pretrained, không chỉ do cách dùng dữ liệu VN. Muốn tách riêng ảnh hưởng thì chạy `--model crnn` |
| Ngân sách | Ở C mỗi mẫu VN được thấy 30 lần; ở B là 100 lần (US + VN × 2, 50 epoch) |
| lr | 1,4e-4 là giả định chưa dò; lr thực sau khi nhân batch/256 là 3,5e-5 |
| Test nhỏ | Khoảng tin cậy 95% với 500 mẫu rộng khoảng ±4,4 điểm %; chênh lệch nhỏ hơn mức này thì chưa kết luận được |
| Nhãn | Nhãn VN lấy từ `rs-MK`, chưa duyệt tay. Khoảng 21% nhãn dài hơn 25 ký tự; báo coverage cạnh accuracy |

## 8. Bước tiếp theo

| Việc | Người phụ trách | Thời hạn |
|---|---|---|
| Kiểm C chạy xong (`DONE`, dòng `=== nhánh C kết thúc rc=0` trong log) và gói kết quả | Người dùng (hoặc nhờ Claude trên admin3t) | Sau 19:00 ngày 03/12 |
| Kiểm md5 bộ test, hoàn tất và chấm E1/B | AI/người trên máy kia | 04/12 |
| Điền bảng A/B/C và sửa dòng C ở mục 1.4 | AI/người trên máy kia | 04/12, sau khi có đủ CSV |
| Người dùng rà kết quả và nội dung AI viết trước khi nộp | Người dùng | Trước khi nộp báo cáo |
