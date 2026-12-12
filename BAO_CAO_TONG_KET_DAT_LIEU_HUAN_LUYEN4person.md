# Báo cáo tổng kết: dữ liệu & huấn luyện (bản đọc nhanh)

> Bản rút gọn để người đọc nắm kết quả. Bản đầy đủ (log, chi tiết từng epoch, lệnh tái lập): `BAO_CAO_TONG_KET_DAT_LIEU_HUAN_LUYEN.md`. Cập nhật: 04/12/2026.

## 1. Dữ liệu dùng để train/đánh giá

- Nguồn: crop logo chữ từ USPTO (Text Trademark v2). Sau lọc nhãn rỗng và ảnh hỏng còn **56.923** mẫu.
- Chia theo `serial_number` (không rò rỉ cùng mã sang tập khác): **train 51.230 / val 2.846 / test_us 2.847**.
- Bộ test VN riêng (`test_vn`, lấy từ dữ liệu Việt Nam/đa ngữ): gốc 2.000 mẫu. Từ 02/12/2026 tách theo thiết kế 1b thành **1.000 train / 500 val / 500 test** (seed 1111); bản 2.000 lưu backup (`test_vn_full2000_backup`).
- Nhãn là `word_mark` gốc (NFC), chưa chuẩn hoá hoa/thường hay bỏ dấu. Tập VN có nhãn nhiễu (cả cụm thay vì chỉ wordmark) nên số VN nên đọc là cận dưới; cần duyệt tay.

| Bộ | Cỡ | Vai trò |
|---|---:|---|
| `train` | 51.230 | Train (chung cho các cấu hình gốc) |
| `val` | 2.846 | Chọn checkpoint (trong lúc train) |
| `test_us` | 2.847 | Đánh giá cuối, cùng miền US |
| `test_vn` (gốc) | 2.000 | Đánh giá miền VN (chưa duyệt tay) |
| `test_vn` (1b, in-domain) | 500 | Test VN cho thí nghiệm có học VN (A/B/C) |

**Ghi chú về file CSV/ảnh trên máy (bổ sung 09/12/2026):** `clean.csv` (56.923 dòng) là bảng metadata US sạch sau khi lọc; từ đó chia ra `split_train/val/test_us.csv`. `clean.csv` là tổng của 3 tập US (51.230 + 2.846 + 2.847). Bộ dữ liệu đưa vào train thực tế là **LMDB train 51.230 mẫu** (tương ứng `split_train.csv`), không phải cả `clean.csv`. Ảnh raw đầy đủ không còn trên máy này; máy chỉ còn ~5.000 ảnh raw thử nghiệm ở ổ ngoài và các LMDB (đã chứa ảnh + nhãn). Vì `clean.csv` nặng nên repo chỉ để file đánh dấu `data/processed/clean.csv.empt` (không commit dữ liệu thật). Thư mục `data/processed.bak/` (nếu có) chỉ chứa 3 file tách VN 1b (`split_vn_train/val/test_1b.csv`), khác với bộ `processed/` đầy đủ.

**Muốn chạy lại 2 notebook sau khi clone/checkout:** chỉ cần tải `clean.csv` thật vào `data/processed/clean.csv` là chạy được `01_eda_us.ipynb` (Fig 1–3,5; Fig 4 cần LMDB thì mới vẽ, thiếu LMDB sẽ tự bỏ qua). `02_error_analysis.ipynb` đã có sẵn bộ CSV báo cáo tại `reports/error_analysis/` (4 model cũ + E1 + E2) nên chạy được luôn; lưu ý `crnn_mix_e2_vn.csv` là VN 500 in-domain (1b), không cùng giao thức với VN 2.000 zero-shot.

## 2. Các mô hình đã chạy

Huấn luyện qua `third_party/parseq/train.py` (Hydra), cùng charset 217 ký tự. 4 model gốc train trên 51.230 mẫu US; các nhánh E1/E2/C phục vụ so sánh baseline và hiệu quả học VN.

### 2.1. Bảng tổng hợp (test cuối)

| Model | Train | Val tốt nhất (checkpoint chấm) | Test US exact | Test VN (exact / bỏ hoa-thường) | Ghi chú |
|---|---|---:|---:|---:|---|
| `parseq_ft` | 7 epoch, CPU | 89,49% (chấm epoch 6, 89,46%) | **88,7%** | 27,6% / 41,1% (n=2.000, zero-shot) | Pretrained → fine-tune US |
| `trba_ft` | 20 epoch, GPU T4 | 86,72% (chấm epoch 20, 86,47%) | 84,2% | 23,9% / 36,1% | Fine-tune US |
| `crnn_ft` | 20 epoch, CPU | 76,35% (epoch 20) | 74,9% | 19,4% / 28,6% | Fine-tune US |
| `crnn` E1 (from-scratch) | 50 epoch, CPU | 82,33% (SWA epoch 50; đỉnh trước SWA 82,26%) | 80,96% | 20,0% / 29,25% (n=2.000, zero-shot) | Baseline từ đầu |
| `crnn_mix` E2 (1b, US+VN) | 30 epoch, CPU | 74,14% (SWA epoch 30) | 74,53% | 17,8% / 25,0% (n=500, in-domain 1b) | Val trộn 2.846 US + 500 VN |
| `parseq_ft_vn` C (2 giai đoạn) | 30 epoch, fine-tune trên 1.000 VN | 37,56% (epoch 9, val chỉ VN) | 84,44% (best) / 82,44% (last) | 26,4% / 39,2% (best, n=500 in-domain) | Val VN 394 mẫu dùng được |

*Số đo:* exact = đúng toàn bộ chuỗi (strict, phân biệt hoa/thường). Test US 2.847 mẫu. Test VN 2.000 là zero-shot chưa duyệt tay; test VN 500 (1b) là in-domain.

### 2.2. So sánh A/B/C trên cùng test VN 500 mẫu (thiết kế 1b)

| Nhánh | Train VN | Test US exact / char | Test VN 500 exact / char | Ghi chú |
|---|---|---:|---:|---|
| A / E1 (CRNN từ đầu, US-only) | 0 | 80,96% / 89,16% | 19,40% / 24,27% | Zero-shot trên cùng 500 mẫu 1b |
| B / E2 (CRNN mix US+VN) | 1.000 VN | 74,53% / 85,64% | 17,80% / 18,37% | In-domain; cùng kiến trúc với A |
| Mốc `parseq_ft` gốc (chưa thấy VN) | 0 | 88,69% / 94,18% | 26,60% / 34,85% | Chấm trực tiếp 04/12/2026 |
| **C best** (epoch 9) | 1.000 VN | 84,44% / 93,27% | 26,40% / 34,83% | Val chỉ VN |
| C last (epoch 29) | 1.000 VN | 82,44% / 93,03% | 27,20% / 35,64% | |

**Đọc số (dữ kiện):**
- C (best) so với mốc `parseq_ft` gốc trên cùng 500 VN: exact gần như không đổi (26,40% vs 26,60%), char gần như ngang (34,83% vs 34,85%), US giảm 4,25 điểm.
- B (E2) so với A (E1) trên cùng 500 VN: exact giảm 1,60 điểm; US giảm 6,43 điểm.
- C dùng val chỉ VN (394 mẫu dùng được) và chọn checkpoint theo `val_accuracy`; `val_loss` giảm nhưng `val_accuracy` gần phẳng — cần đọc thận trọng.

**Nhận định:** với thiết lập hiện tại, chưa thấy bằng chứng cho thấy fine-tune trên 1.000 mẫu VN cải thiện exact-match trên tập VN 500 mẫu; đồng thời có dấu hiệu giảm độ chính xác trên US. Chưa kết luận nguyên nhân đơn lẻ (có thể do quy mô VN, nhãn nhiễu, cách chọn checkpoint/siêu tham số).

## 3. Vì sao val_loss thường thấp hơn loss train?

- `loss train` đo trên ảnh đã augment và ở chế độ train (BatchNorm/dropout khác eval); `val_loss` đo trên ảnh gốc ở chế độ eval. Hai số không so trực tiếp được.
- Kiểm tra thực nghiệm (04/12/2026, `train_sample` 2.846 mẫu, seed 1111, chấm không augment): cả 6 checkpoint đều cho `train_sample >= val` (chênh +0,18 đến +12,40 điểm). Ví dụ E1: val 82,33% nhưng train-sample 90,06%. Điều này phù hợp với giải thích “đo khác điều kiện”, không cho thấy val dễ hơn train.
- Cách đọc đúng: xem **xu hướng** loss/accuracy và so **val vs test cùng miền**. Val và test US chênh chỉ ~1–2 điểm → val đại diện ổn cho miền US.

## 4. Đường cong E1/E2/C (bổ sung)

Hình lưu tại `reports/figures/e1_e2_c/` (sinh từ TensorBoard, không ghi đè hình cũ).

- **E1 (CRNN from-scratch, 50 epoch):** val tăng nhanh rồi gần bão hoà sau ~epoch 32; đỉnh trước SWA 82,26%, sau SWA 82,33%. Run có resume sau mất điện (4 file tfevents, có vùng bước lặp lại quanh epoch 43–49). Chưa thấy dấu hiệu overfit rõ.
- **E2 (CRNN mix US+VN, 30 epoch):** val trộn (chủ yếu US) đạt 74,14% sau SWA; thấp hơn E1 trên cùng kiểu val. Chưa đủ căn cứ kết luận nguyên nhân đơn lẻ.
- **C (PARSeq fine-tune VN, 30 epoch):** val chỉ VN 394 mẫu; accuracy gần phẳng 36,04%→37,56%→36,55% dù val_loss giảm 4,52→3,19. Cần đọc thận trọng (loss và exact-match khác nhau; val nhỏ).

## 5. Việc còn mở

- Quyết định có dò `lr`/epoch cho C và có chạy lại E2 50 epoch (cùng ngân sách E1) hay không; nếu dò thì chỉ nhìn val VN, không nhìn test.
- Duyệt tay nhãn VN (góp ý #4) và hỏi lại góp ý #7.
- Bổ sung `charset_test.txt`/quy tắc chuẩn hoá cho dấu tiếng Việt (ý 1b.3) nếu tiếp tục nhánh VN.
- Chạy baseline từ đầu (SVTR/CRNN) thêm bằng chứng cho “train từ đầu vs fine-tune” (đã có E1; chưa có SVTR from-scratch).

## 6. Tài liệu tham chiếu

- Bản đầy đủ: `BAO_CAO_TONG_KET_DAT_LIEU_HUAN_LUYEN.md`
- Handoff: `docs/hand_off_bao_cao_2026-12-04.md`, `docs/hand_off_nhanh_c_2026-12-03.md`
- Thiết kế/acceptance: `DESIGN.md`, `ACCEPTANCE.md`, `REVIEW.md`
- Số liệu/kết quả: `reports/parseq_ft_us.summary.json`, `reports/parseq_ft_vn500.summary.json`, `reports/nhanh_c/parseq_ft_vn_c/*`, `reports/figures/e1_e2_c/`, `reports/train_sample/`
- Lệnh chạy: `scripts/05_train.sh`, `scripts/06_eval.sh`, `scripts/07_report.sh`, `scripts/10_train_scratch_50ep.sh`
## 4. Kết quả hướng 3/4/5 (bổ sung)

### Hướng 4 — Bổ sung ~5k logo US mới (USPTO) rồi fine-tune

- Nhánh: `exp/huong4-logo-us-5k` (config `configs/hydra/tm_parseq_ft_logo5k.yaml`).
- Dữ liệu bổ sung: crawl USPTO 2024-01-01..2026-12-10, `--drawing-codes 3,5 --limit 5000 --shuffle --seed 1111`; tải 3290 ảnh về `data/raw/images_us_logo5k/`; lọc trùng serial/nhãn với US hiện có còn 2.751 mẫu mới.
- LMDB: `data/lmdb_logo5k` (train merged: 51.230 US cũ + 2.751 logo mới = 53.981; val copy từ US val hiện có).
- Base checkpoint: `data/runs/parseq_ft/2026-11-05_20-59-08/checkpoints/last.ckpt` (parseq_ft gốc). Kế hoạch 15 epoch / timeout 10h CPU, chọn theo val US.
- **Trạng thái thực tế:** lần chạy đầu OOM ngay sau epoch 0. Lần chạy lại (12/12/2026, config hiện tại) train được đến epoch 4 (best val_accuracy 90.27%, step 4220) rồi bị dừng do worker bị kill (`Terminated`) trước khi hết 15 epoch; có checkpoint epoch 1/3/4 + last (`data/runs/parseq_ft_logo5k/2026-12-12_11-19-21/`). Kết quả dưới đây là **kết quả tạm** từ run chưa hoàn chỉnh (4/15 epoch).

| checkpoint | test | n | CER | WER | seq_acc | seq_acc_nocase | 1-NED |
|---|---|---:|---:|---:|---:|---:|---:|
| best (`epoch=4-step=4220-val_accuracy=90.2670-val_NED=96.7013.ckpt`) | test_us | 2847 | 5.06% | 10.12% | 89.88% | 89.88% | 96.20% |
| last (`last.ckpt`) | test_us | 2847 | 5.06% | 10.12% | 89.88% | 89.88% | 96.20% |

> So với mốc parseq_ft gốc trên test_us (88.69% acc, 96.43% 1-NED), checkpoint tạm epoch 4 đạt 89.88% / 96.20% 1-NED (+1.19đ acc). Đây mới là kết quả tạm của run chưa đủ 15 epoch; cần chạy nốt/ chạy lại ổn định để chốt.
