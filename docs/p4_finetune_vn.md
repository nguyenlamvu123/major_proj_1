# Nhánh C: fine-tune 2 giai đoạn 51.230 US → 1.000 VN

- **Mục đích:** tài liệu này hướng dẫn chạy nhánh C trong bảng "Thiết kế nên chạy (3 nhánh, cùng ngân sách)" ở mục 1.4 của báo cáo. Nhánh C trả lời câu hỏi: thích nghi 2 giai đoạn trên PARSeq có pretrained đạt mức nào trên VN in-domain, so với trộn dữ liệu (nhánh B).
- **Người đọc:** người chạy thí nghiệm.
- **Phạm vi:** tài liệu chỉ nói về giai đoạn 2. Giai đoạn 1 dùng lại `parseq_ft`, cũng là dòng PARSeq-FT của báo cáo; không train lại.

## Ba nhánh

| Nhánh | Train | Validation | Test | Lệnh |
|---|---|---|---|---|
| A / E1 | CRNN từ đầu, 50 epoch, 51.230 US | 2.846 US | 2.847 US + 500 VN | `scripts/10_train_scratch_50ep.sh` |
| B / E2 | CRNN từ đầu, 50 epoch, US + 1.000 VN × 2 | US + 500 VN | 2.847 US + 500 VN | `scripts/11_train_crnn_mix.sh` |
| **C** | **`parseq_ft` → fine-tune 30 epoch trên 1.000 VN** | **chỉ 500 VN** | 2.847 US + 500 VN | `scripts/12_finetune_vn.sh` |

- **C dùng PARSeq có pretrained.** Người dùng chốt điều này ngày 03/12/2026. Hệ quả là kiến trúc của C khác A/B (đều là CRNN từ đầu):
  - Chênh lệch giữa C và B gồm cả kiến trúc lẫn pretrained, không chỉ do cách dùng dữ liệu VN.
  - Muốn tách riêng ảnh hưởng của cách dùng dữ liệu thì chạy thêm `--model crnn` (xem mục *Biến thể CRNN*).
- **Ngân sách không bằng B:**
  - C train 30 epoch trên VN, tức mỗi mẫu VN được thấy 30 lần. Ở B, mỗi mẫu VN được thấy 100 lần.
  - Giai đoạn 1 là 7 epoch của `parseq_ft` trên US, từ pretrained của `baudm/parseq`.
  - Khi viết báo cáo, nêu rõ hai điểm này.
- **Test VN** là 500 mẫu holdout của thiết kế 1b. Kết quả báo trong bảng "supervised in-domain VN" riêng, không so với bảng zero-shot 2.000 mẫu.

## Điều kiện trước khi chạy

1. **Giai đoạn 1 đã xong:**
   - `<ROOT>/runs/parseq_ft/<giờ>/DONE` đã có.
   - Script tự lấy run mới nhất có tên dạng ngày giờ, nên bỏ qua `multirun/`.
   - Nếu run mới nhất chưa có `DONE`, script dừng chứ không lùi về run cũ hơn.
2. **Dữ liệu 1b đã dựng** (cùng bộ chia với B, seed 1111):
   - `lmdb_vn/train/vn`: 1.000 VN.
   - `lmdb_vn/val/vn`: 500 VN.
   - `lmdb/test/test_us`: 2.847 mẫu.
   - `lmdb/test/test_vn`: 500 mẫu holdout. Không dùng bản 2.000 mẫu.
3. **Môi trường có torch, pytorch-lightning, hydra, timm.** Ví dụ `.venv` dựng bằng `scripts/09_full_pipeline_cpu.sh --only setup`.

## Lệnh

```bash
ROOT=<repo>/data            # có runs/parseq_ft/<giờ>/DONE; run nhánh C ghi vào runs/parseq_ft_vn_c/
D1B=<thư mục dữ liệu 1b>    # có lmdb_vn/{train,val}/vn và lmdb/test/{test_us,test_vn}
export PYTHON=<repo>/.venv/bin/python

# 1. Soát trước: in giai đoạn 1, đường dẫn và số epoch; không chép dữ liệu, không train
bash scripts/12_finetune_vn.sh --data-root "$ROOT" \
  --lmdb-vn "$D1B/lmdb_vn" --eval-data-root "$D1B" --dry-run

# 2. Chạy thật ở chế độ nền; vẫn chạy tiếp sau khi đóng terminal
mkdir -p "$ROOT/logs"
setsid nohup bash scripts/12_finetune_vn.sh --data-root "$ROOT" \
  --lmdb-vn "$D1B/lmdb_vn" --eval-data-root "$D1B" \
  >> "$ROOT/logs/finetune_vn_c.log" 2>&1 < /dev/null &
```

**Script làm theo thứ tự:**
1. Kiểm giai đoạn 1 và dữ liệu.
2. Chép `train/vn` và `val/vn` sang `<ROOT>/lmdb_ft_vn`.
   - Chép chứ không tạo symlink, vì ổ ngoài vfat không tạo được symlink.
   - Không đọc thẳng `lmdb_vn`, vì `lmdb_vn/val` còn chứa val US của nhánh B.
3. Train `tm_parseq_ft_vn`:
   - `init_from` là `last.ckpt` của `parseq_ft`.
   - `data.root_dir` là `lmdb_ft_vn`, nên val chỉ có VN.
4. Ghi `DONE`.
5. Chọn checkpoint.
6. Chấm.

**Các tuỳ chọn:**

| Tuỳ chọn | Mặc định | Ý nghĩa |
|---|---|---|
| `--model parseq\|crnn` | `parseq` | Kiến trúc; quyết định giai đoạn 1, config và thư mục run |
| `--init <file.ckpt \| run dir>` | run giai đoạn 1 mới nhất | Chỉ định giai đoạn 1 bằng tay. Nếu là run dir thì run đó phải có `DONE` |
| `--epochs` | 30 (parseq) / 100 (crnn) | Số epoch fine-tune |
| `--lr` | 1,4e-4 (parseq) / 1,0e-4 (crnn), theo config | Learning rate. PARSeq nhân thêm batch/256, nên lr thực của PARSeq là 3,5e-5 |
| `--batch-size` | 64 | Thiếu RAM thì hạ xuống 32 và ghi lại |
| `--num-workers` | 2 | |
| `--ft-root` | `<ROOT>/lmdb_ft_vn` | Nơi chép dữ liệu nhánh C |
| `--no-eval` | | Train và chọn checkpoint, không chấm |

**Thời gian (ước tính, chưa đo trên máy chạy):**
- Mẫu dùng được, tức nhãn dài ≤ 25 ký tự: 788/1.000 ở train và 394/500 ở val (đã đếm trên dữ liệu 1b). Sau khi chạy, xem số thật trong `lmdb_ft_vn/layout_ft.json`.
- Batch 64 cho mỗi epoch khoảng 13 bước train và 7 batch val.
- Tốc độ lấy từ lần train `parseq_ft` trên CPU044: 4,43 giây/bước train và 1,87 giây/batch val.
  - Mỗi epoch khoảng 1,2 phút; 30 epoch khoảng 35–40 phút.
  - Chấm 4 lượt (best/last × US/VN) thêm khoảng 10 phút.
- Máy khác hoặc chạy song song với job khác thì chậm hơn.

## Chọn checkpoint và kết quả

- **Chính sách chọn checkpoint** (`python3 -m trademark_ocr.finetune_vn pick-ckpt <run>`):
  - Lấy `val_accuracy` cao nhất trên **val 500 VN**.
  - Nếu hoà, lấy `val_NED` cao hơn; vẫn hoà thì lấy epoch sớm hơn.
  - Lựa chọn và lý do ghi ở `<run>/pick_ckpt.json`.
- **Kết quả nằm ở `<ROOT>/runs/parseq_ft_vn_c/<giờ>/`:**
  - `eval_best_test_us.csv`, `eval_best_test_vn.csv`: kết quả chính của nhánh C.
  - `eval_last_test_us.csv`, `eval_last_test_vn.csv`: để đối chiếu với B và E1, vì hai nhánh này chấm `last.ckpt`.
- **Đưa vào báo cáo:** chép CSV vào `reports/` theo quy ước tên `<model>_us.csv` / `<model>_vn.csv`, rồi chạy công cụ phân tích lỗi đã có.

```bash
RUN=$(ls -dt "$ROOT/runs/parseq_ft_vn_c"/*/ | head -1)
cp "$RUN/eval_best_test_us.csv" reports/parseq_ft_vn_c_us.csv
cp "$RUN/eval_best_test_vn.csv" reports/parseq_ft_vn_c_vn.csv
python3 -m trademark_ocr.error_analysis --reports reports/ --out-dir reports/figures \
    --models parseq_ft_vn_c --no-plot
```

**Bảng cần điền** (test VN = 500 mẫu holdout 1b):

| Nhánh | Kiến trúc | US cấp nhãn | US cấp ký tự | VN cấp nhãn | VN cấp ký tự | Checkpoint |
|---|---|---|---|---|---|---|
| A / E1 | CRNN từ đầu | ⟨⟩ | ⟨⟩ | ⟨⟩ | ⟨⟩ | last |
| B / E2 | CRNN từ đầu | ⟨⟩ | ⟨⟩ | ⟨⟩ | ⟨⟩ | last |
| C | PARSeq pretrained | ⟨⟩ | ⟨⟩ | ⟨⟩ | ⟨⟩ | best theo val VN (và last để đối chiếu) |

## Biến thể CRNN (`--model crnn`)

- **Giai đoạn 1:** E1, tức CRNN từ đầu 50 epoch. Script chỉ nhận run do script 10 tạo (có `status.log`), và run đó phải có `DONE`.
- **Giai đoạn 2:** config `tm_crnn_ft_vn`, mặc định 100 epoch để mỗi mẫu VN được thấy 100 lần như ở B. Run ghi vào `<ROOT>/runs/crnn_ft_vn/`.
- **Khi nào dùng:** khi cần so B và C cùng kiến trúc và cùng ngân sách.
- **Lệnh:** giống mục Lệnh, thêm `--model crnn`. `--data-root` phải là nơi có `runs/crnn/<E1>`.

## Giả định và rủi ro

| Mục | Nội dung | Cách kiểm |
|---|---|---|
| Kiến trúc khác B | C (PARSeq pretrained) so với B (CRNN từ đầu) lẫn ảnh hưởng của kiến trúc | Viết rõ trong báo cáo; nếu cần tách thì chạy thêm `--model crnn` |
| `lr` 1,4e-4 | Bằng 1/5 lr của `parseq_ft`; là **giả định chưa dò** | Nếu val VN không tăng sau vài epoch đầu, thử lr khác; ghi lại mọi lần thử |
| Khớp quá | 788 mẫu × 30 epoch | Chọn checkpoint theo val VN; so best với last |
| SWA | `parseq/train.py` bật SWA từ 75% số epoch, tức khoảng epoch 22–30 | `last.ckpt` có thể khác checkpoint top-k; báo cả hai |
| RAM | PARSeq batch 64 trên CPU tốn RAM hơn CRNN nhiều | Thiếu RAM thì dùng `--batch-size 32` và ghi lại |
| Nhãn dài | Khoảng 21% nhãn VN dài hơn 25 ký tự: parseq bỏ khi train, còn ở test thì model không đọc đúng được | Xem `layout_ft.json`; báo coverage cạnh accuracy |
| Test nhỏ | Khoảng tin cậy 95% với 500 mẫu rộng khoảng ±4,4 điểm % | Chênh B/C dưới mức này thì chưa kết luận được |
| Nhãn chưa duyệt | Nhãn VN lấy từ `rs-MK`, chưa duyệt tay | Ghi rõ trong báo cáo |
| Test dùng lại | Mỗi cấu hình chỉ chấm test 500 một lần | Dò lr/epoch thì nhìn val VN, không nhìn test |

## Bước tiếp theo

| Việc | Người làm | Khi nào |
|---|---|---|
| Chạy `--dry-run` rồi chạy thật nhánh C | Người chạy thí nghiệm | Ngay khi có dữ liệu 1b và môi trường |
| Điền bảng A/B/C vào báo cáo mục 1.4 | Người viết báo cáo | Sau khi có CSV của cả ba nhánh |
