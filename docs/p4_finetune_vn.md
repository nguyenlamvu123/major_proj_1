# Nhánh C: fine-tune 2 giai đoạn 51.230 US → 1.000 VN

- **Mục đích:** chạy nhánh C trong bảng "Thiết kế nên chạy (3 nhánh, cùng ngân sách)" (báo cáo mục 1.4), để trả lời câu hỏi: thích nghi 2 giai đoạn có tốt hơn trộn dữ liệu (nhánh B) không.
- **Người đọc:** người chạy thí nghiệm trên máy đang train E1/B.
- **Phạm vi:** chỉ giai đoạn 2. Giai đoạn 1 dùng lại E1, không train lại.

## Ba nhánh

| Nhánh | Train | Validation | Test | Lệnh |
|---|---|---|---|---|
| A / E1 | CRNN từ đầu, 50 epoch, 51.230 US | 2.846 US | 2.847 US + 500 VN | `scripts/10_train_scratch_50ep.sh` |
| B / E2 | CRNN từ đầu, 50 epoch, US + 1.000 VN × 2 | US + 500 VN | 2.847 US + 500 VN | `scripts/11_train_crnn_mix.sh` |
| **C** | **E1 → fine-tune 100 epoch trên 1.000 VN** | **chỉ 500 VN** | 2.847 US + 500 VN | `scripts/12_finetune_crnn_vn.sh` |

- **Cùng kiến trúc:** cả ba đều là CRNN, nên chênh lệch đến từ cách dùng dữ liệu VN chứ không từ kiến trúc.
- **Cùng ngân sách:**
  - B train 50 epoch trên US + VN × 2, nên mỗi mẫu VN được thấy 100 lần và mỗi mẫu US 50 lần.
  - C dùng lại 50 epoch US của E1, rồi train 100 epoch trên VN.
  - Tổng số mẫu đã train của hai nhánh bằng nhau.
- **Test VN** là 500 mẫu holdout của thiết kế 1b. Báo kết quả trong bảng "supervised in-domain VN" riêng, không so với bảng zero-shot 2.000.

## Điều kiện trước khi chạy

1. **E1 đã xong:** `<ROOT>/runs/crnn/<giờ>/DONE` có rồi. Script tự lấy run mới nhất do script 10 tạo (run có `status.log`). Nếu run đó chưa có `DONE` thì script dừng, không lùi về run cũ hơn.
2. **Dữ liệu 1b đã dựng:**
   - `data/lmdb_vn/train/vn` (1.000 VN) và `data/lmdb_vn/val/vn` (500 VN).
   - `data/lmdb/test/test_us` và `data/lmdb/test/test_vn` (500 mẫu holdout).

## Lệnh

Dùng cùng `ROOT` như lúc chạy E1, để script thấy được run E1. Đường dẫn dưới đây là ví dụ của máy chạy E1/B.

```bash
ROOT=/media/zaibachkhoa/AC84-F995/trademark_scratch   # nơi có runs/crnn/<E1>
REPO_DATA=<repo>/data                                 # có lmdb_vn/ và lmdb/test/

# 1. Soát trước: in E1, đường dẫn, epoch; không chép dữ liệu, không train, không chiếm CPU
bash scripts/12_finetune_crnn_vn.sh --data-root "$ROOT" \
  --lmdb-vn "$REPO_DATA/lmdb_vn" --eval-data-root "$REPO_DATA" --dry-run

# 2. Chạy thật, chạy nền, vẫn sống sau khi đóng terminal
setsid nohup bash scripts/12_finetune_crnn_vn.sh --data-root "$ROOT" \
  --lmdb-vn "$REPO_DATA/lmdb_vn" --eval-data-root "$REPO_DATA" \
  >> "$ROOT/logs/finetune_vn_c.log" 2>&1 < /dev/null &
```

**Script làm theo thứ tự:**
1. Kiểm E1 và dữ liệu.
2. Chép `train/vn` và `val/vn` sang `<ROOT>/lmdb_ft_vn`. Script chép chứ không symlink, vì ổ ngoài vfat không tạo được symlink, và `lmdb_vn/val` còn chứa val US của nhánh B.
3. Train `tm_crnn_ft_vn`, với `init_from` là `last.ckpt` của E1.
4. Ghi `DONE`.
5. Chọn checkpoint.
6. Chấm.

**Các tuỳ chọn:**

| Tuỳ chọn | Mặc định | Ý nghĩa |
|---|---|---|
| `--init <file.ckpt \| run dir>` | run E1 mới nhất | Chỉ định giai đoạn 1 bằng tay; run dir thì phải có `DONE` |
| `--epochs` | 100 | Số epoch fine-tune |
| `--lr` | 1,0e-4 (config) | Learning rate |
| `--batch-size` | 64 | |
| `--num-workers` | 2 | |
| `--ft-root` | `<ROOT>/lmdb_ft_vn` | Nơi chép dữ liệu nhánh C |
| `--no-eval` | | Train và chọn checkpoint, không chấm |

**Thời gian (ước tính, chưa đo):**
- Khoảng 780/1.000 nhãn dài ≤ 25 ký tự; con số thật ghi trong `lmdb_ft_vn/layout_ft.json`.
- Với batch 64, mỗi epoch khoảng 13 bước, 100 epoch khoảng 1.300 bước.
- Tính theo tốc độ đo của E1 (khoảng 2 giây/bước), train mất khoảng 45 phút, cộng 100 lần val 500 ảnh. Tổng cộng khoảng 1–1,5 giờ CPU.
- Chạy song song với E1/B trên cùng máy sẽ chậm hơn.

## Chọn checkpoint và kết quả

- **Chính sách chọn checkpoint** (`python3 -m trademark_ocr.finetune_vn pick-ckpt <run>`):
  - Lấy `val_accuracy` cao nhất trên **val 500 VN**.
  - Hoà thì lấy `val_NED` cao hơn; vẫn hoà thì lấy epoch sớm hơn.
  - Lựa chọn và lý do ghi ở `<run>/pick_ckpt.json`.
- **Kết quả nằm ở `<ROOT>/runs/crnn_ft_vn/<giờ>/`:**
  - `eval_best_test_us.csv`, `eval_best_test_vn.csv`: kết quả chính của nhánh C.
  - `eval_last_test_us.csv`, `eval_last_test_vn.csv`: để so cùng tiêu chí với B và E1, hai nhánh này chấm `last.ckpt`.
- **Đưa vào báo cáo:** chép CSV vào `reports/` theo quy ước tên `<model>_us.csv` / `<model>_vn.csv`, rồi dùng công cụ phân tích lỗi đã có.

```bash
RUN=$(ls -dt "$ROOT/runs/crnn_ft_vn"/*/ | head -1)
cp "$RUN/eval_best_test_us.csv" reports/crnn_ft_vn_us.csv
cp "$RUN/eval_best_test_vn.csv" reports/crnn_ft_vn_vn.csv
python3 -m trademark_ocr.error_analysis --reports reports/ --out-dir reports/figures \
    --models crnn_ft_vn --no-plot
```

**Bảng cần điền** (test VN = 500 mẫu holdout 1b):

| Nhánh | US cấp nhãn | US cấp ký tự | VN cấp nhãn | VN cấp ký tự | Checkpoint |
|---|---|---|---|---|---|
| A / E1 | ⟨⟩ | ⟨⟩ | ⟨⟩ | ⟨⟩ | last |
| B / E2 | ⟨⟩ | ⟨⟩ | ⟨⟩ | ⟨⟩ | last |
| C | ⟨⟩ | ⟨⟩ | ⟨⟩ | ⟨⟩ | best theo val VN (và last để đối chiếu) |

## Giả định và rủi ro

| Mục | Nội dung | Cách kiểm |
|---|---|---|
| `lr` 1,0e-4 | Bằng 1/5 lr của `tm_crnn`, là **giả định chưa dò** | Nếu val VN không tăng sau vài epoch đầu, thử `--lr 2e-4`; mỗi lần thử ghi lại |
| Khớp quá | 1.000 mẫu × 100 epoch | Chọn checkpoint theo val VN; so best với last |
| SWA | `parseq/train.py` bật SWA từ 75% số epoch, tức epoch 75–100 | `last.ckpt` có thể khác checkpoint top-k; báo cả hai |
| Nhãn dài | Khoảng 22% nhãn VN dài hơn 25 ký tự: parseq bỏ khi train, và ở test thì model không đọc đúng được | Xem `layout_ft.json`; báo coverage cạnh accuracy |
| Test nhỏ | 500 mẫu cho khoảng tin cậy 95% khoảng ±4,4 điểm % | Chênh B/C dưới mức này thì chưa kết luận được |
| Nhãn chưa duyệt | Nhãn VN lấy từ `rs-MK`, chưa duyệt tay | Ghi rõ trong báo cáo |
| Test dùng lại | Chỉ chấm test 500 một lần cho mỗi cấu hình | Dò `lr`/epoch thì nhìn val VN, không nhìn test |

## Bước tiếp theo

| Việc | Người làm | Khi nào |
|---|---|---|
| `--dry-run` trên máy chạy E1/B | Người chạy thí nghiệm | Ngay khi pull nhánh |
| Chạy nhánh C | Người chạy thí nghiệm | Sau khi E1 có `DONE` |
| Điền bảng A/B/C vào báo cáo mục 1.4 | Người viết báo cáo | Sau khi có CSV của cả ba nhánh |
