# Báo cáo tổng kết: dữ liệu & huấn luyện (bản đọc nhanh)

> Bản rút gọn để người đọc nắm kết quả. Bản đầy đủ (log, chi tiết từng epoch, lệnh tái lập): `BAO_CAO_TONG_KET_DAT_LIEU_HUAN_LUYEN.md`. Cập nhật: 04/12/2026; bổ sung C2 11/12/2026; H3/H4/H5 14/12/2026; chú thích epoch, sửa mô tả làm sạch dữ liệu, ghi chú chạy lại notebook 16/12/2026; K/T1/T2 23/12/2026; kết quả W1, trạng thái W2 và kiến trúc chi tiết (mục 2.4) 25/12/2026.

## 1. Dữ liệu dùng để train/đánh giá

- Nguồn: crop logo chữ từ USPTO (Text Trademark v2). Từ 60.000 dòng metadata, bước làm sạch giữ **56.923** mẫu (loại 3.064 nhãn trùng và 13 mẫu thiếu ảnh; bản đầy đủ, mục 1.0).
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

**Muốn chạy lại 2 notebook sau khi clone/checkout:** chỉ cần tải `clean.csv` thật vào `data/processed/clean.csv` là chạy được `01_eda_us.ipynb` (Fig 1–3,5; Fig 4 cần LMDB thì mới vẽ, thiếu LMDB sẽ tự bỏ qua). `02_error_analysis.ipynb` đã có sẵn bộ CSV báo cáo tại `reports/error_analysis/` (4 model cũ + E1 + E2) nên chạy được luôn; lưu ý `crnn_mix_e2_vn.csv` là VN 500 in-domain (1b), không cùng giao thức với VN 2.000 zero-shot. Hai notebook đã chạy lại từ đầu đến cuối ngày 15/12/2026. Notebook 02 chỉ in và vẽ mẫu lỗi của tập US; với VN chỉ in số đếm, vì nhãn VN có thể chứa họ tên, số điện thoại.

## 2. Các mô hình đã chạy

Huấn luyện qua `third_party/parseq/train.py` (Hydra), cùng charset 217 ký tự. 4 model gốc train trên 51.230 mẫu US; các nhánh E1/E2/C phục vụ so sánh baseline và hiệu quả học VN.

### 2.1. Bảng tổng hợp (test cuối)

| Model | Train | Val tốt nhất (checkpoint chấm) | Test US exact | Test VN: bỏ hoa/thường (strict) | Ghi chú |
|---|---|---:|---:|---:|---|
| `parseq_ft` | 7 epoch, CPU | 89,49% (chấm epoch 6, 89,46%) | **88,7%** | **41,05%** (27,60%) (n=2.000, zero-shot) | Pretrained → fine-tune US |
| `trba_ft` | 20 epoch, GPU T4 | 86,72% (chấm epoch 20, 86,47%) | 84,2% | 36,05% (23,85%) | Fine-tune US |
| `crnn_ft` | 20 epoch, CPU | 76,35% (epoch 20) | 74,9% | 28,55% (19,40%) | Fine-tune US |
| `crnn` E1 (from-scratch) | 50 epoch, CPU | 82,33% (SWA epoch 50; đỉnh trước SWA 82,26%) | 80,96% | 29,25% (20,00%) (n=2.000, zero-shot) | Baseline từ đầu |
| `crnn_mix` E2 (1b, US+VN) | 30 epoch, CPU | 74,14% (SWA epoch 30) | 74,53% | 25,00% (17,80%) (n=500, in-domain 1b) | Val trộn 2.846 US + 500 VN |
| `parseq_ft_vn` C (2 giai đoạn) | 30 epoch, fine-tune trên 1.000 VN | 37,56% (epoch 9, val chỉ VN) | 84,44% (best) / 82,44% (last) | 39,20% (26,40%) (best, n=500 in-domain) | Val VN 394 mẫu dùng được |
| C2a (như C, nhãn VN viết HOA) | 30 epoch | 52,54% (epoch 9, val VN viết HOA) | 88,72% | 40,60% (26,80%) (n=500 in-domain) | Bỏ mâu thuẫn hoa/thường với nhãn USPTO |
| C2b (C2a + 788 mẫu US) | 60 epoch | 53,05% (epoch 8, val VN viết HOA) | 88,90% | 41,40% (27,60%) (best, n=500 in-domain) | Trộn US để giữ US |
| H3 (như C2a, batch 16) | 30 epoch | 52,28% (epoch 28, val VN viết HOA) | 88,65% | 40,40% (26,60%) (n=500 in-domain) | Đổi batch không đổi kết quả |
| H4 (thêm 2.751 logo US) | 15 epoch, có resume | 90,65% (epoch 12) | **90,17%** | chưa chấm | Tăng US rõ, nhất là nhóm logo |
| H5 (thêm 1.864 mẫu IP Vietnam) | 30 epoch | 62,23% (epoch 11, val H5 233 mẫu) | 88,76% | chưa chấm (test riêng H5: 56,22%, n=233) | Chưa có mốc trên test riêng |
| K (`captcha_ctc`, mô hình nhỏ kiểu Keras) | 20 epoch, CPU, train từ đầu | 77,13% (epoch 19) | 76,12% | 18,55% (12,90%) (n=2.000, zero-shot) | Baseline từ đầu thứ hai; kém trên VN |
| T2 (`parseq_ft` + 20.000 ảnh chữ Việt tổng hợp) | 2 epoch, CPU | 89,04% (epoch 1) | 88,76% | 41,35% (27,85%) (n=2.000) | Không giúp VN |
| **W1** (`parseq_ft` + 60.000 ảnh WIPO thật + 20.000 US) | 3 epoch, CPU, 6 giờ 57 phút | 85,49% (epoch 2, val gộp US + VN) | **89,08%** | **47,05%** (31,75%) (n=2.000); VN 500: **47,80%** (32,20%) | Tăng VN rõ; dữ liệu train cùng nguồn WIPO với test VN |
| W2 (`parseq_ft` + cả kho WIPO, 586.284 ảnh) | 2 epoch, đang chạy | — | — | — | Dự kiến xong sáng 26/12/2026 |

*Số đo:* thước đo chính từ 11/12/2026 là accuracy exact **bỏ hoa/thường** (đúng toàn bộ chuỗi sau khi đưa về chữ HOA; dấu vẫn phải đúng), vì nhãn USPTO luôn viết HOA kể cả khi ảnh có chữ thường (bản đầy đủ, mục 2.4 "Chọn thước đo chính"). Số strict trong ngoặc. Trên US hai mức trùng nhau. Test US 2.847 mẫu. Test VN 2.000 là zero-shot chưa duyệt tay; test VN 500 (1b) là in-domain.

*Epoch:* epoch của 4 model gốc, E1 và E2 đếm từ 1, như bảng "Tổng hợp các model đã train" ở mục 2.5 bản đầy đủ. Epoch của C, C2 và H3–H5 (ở bảng này và các mục dưới) ghi theo tên file checkpoint, đếm từ 0. Ví dụ "C last, epoch 23" là epoch thứ 24 trong 30.

### 2.2. So sánh A/B/C trên cùng test VN 500 mẫu (thiết kế 1b)

| Nhánh | Train VN | Test US exact / char | Test VN 500: bỏ hoa/thường (strict) / char | Ghi chú |
|---|---|---:|---:|---|
| A / E1 (CRNN từ đầu, US-only) | 0 | 80,96% / 89,16% | 28,60% (19,40%) / 24,27% | Zero-shot trên cùng 500 mẫu 1b |
| B / E2 (CRNN mix US+VN) | 1.000 VN | 74,53% / 85,64% | 25,00% (17,80%) / 18,37% | In-domain; cùng kiến trúc với A |
| Mốc `parseq_ft` gốc (chưa thấy VN) | 0 | 88,69% / 94,18% | 40,80% (26,60%) / 34,85% | Chấm trực tiếp 04/12/2026 |
| **C best** (epoch 9) | 1.000 VN | 84,44% / 93,27% | 39,20% (26,40%) / 34,83% | Val chỉ VN |
| C last (epoch 23) | 1.000 VN | 82,44% / 93,03% | 39,00% (27,20%) / 35,64% | `last.ckpt` = lần cuối val lọt top-3, không phải epoch cuối |
| C2a (epoch 9) | 1.000 VN, nhãn viết HOA | 88,72% / 94,08% | 40,60% (26,80%) / 35,39% | `last.ckpt` trùng best |
| **C2b best** (epoch 8) | 1.000 VN viết HOA + 788 US | **88,90%** / 93,98% | **41,40%** (27,60%) / 35,22% | 60 epoch |
| C2b last (epoch 12) | như trên | 88,90% / 94,06% | 41,20% (27,00%) / 35,70% | |
| H3 (epoch 28) | 1.000 VN viết HOA, batch 16 | 88,65% / 94,08% | 40,40% (26,60%) / 35,52% | `last.ckpt` trùng best |
| **W1** (epoch 2) | 60.000 ảnh WIPO (không trùng serial với VN 2.000) + 20.000 US | **89,08%** / 94,43% | **47,80%** (32,20%) / — | Lấy 500 mẫu theo serial từ lượt chấm VN 2.000 |

**Đọc số (dữ kiện):**
- C (best) so với mốc `parseq_ft` gốc trên cùng 500 VN: bỏ hoa/thường giảm nhẹ 40,80% → 39,20% (−1,60 điểm, trong biên CI 95% khoảng ±4,3 điểm; strict 26,60% → 26,40%), char gần như ngang (34,83% vs 34,85%), US giảm 4,25 điểm.
- B (E2) so với A (E1) trên cùng 500 VN: bỏ hoa/thường giảm 3,60 điểm (28,60% → 25,00%; strict −1,60 điểm); US giảm 6,43 điểm. E2 chỉ train 30 epoch so với 50 của E1.
- C dùng val chỉ VN (394 mẫu dùng được) và chọn checkpoint theo `val_accuracy`; `val_loss` giảm nhưng `val_accuracy` gần phẳng — cần đọc thận trọng.
- C2 (11/12/2026) chỉ khác C ở chỗ nhãn VN viết HOA (giữ dấu). US giữ nguyên: so với mốc, C2a đúng thêm 21, sai thêm 20; C2b đúng thêm 19, sai thêm 13. VN ngang mốc: C2b best đúng thêm 7, sai thêm 4 (p ≈ 0,55). Val C2b đứng ở 51–53% suốt 60 epoch; nhãn có dấu vẫn đúng 0/67 mẫu.
- H3 (12/12/2026) là C2a với batch 16: VN 40,40%, so với C2a đúng thêm 2, sai thêm 3; US 88,65%. Batch không phải yếu tố quyết định.
- **W1 (25/12/2026)** train tiếp `parseq_ft` trên 60.000 ảnh WIPO thật, trong đó 40.000 nhãn có dấu.
  - So với mốc `parseq_ft` trên cùng 500 VN: đúng thêm 39, sai thêm 4 (p = 3,1e-08). So với C2b best: đúng thêm 37, sai thêm 5 (p = 4,4e-07).
  - Nhãn có dấu đúng 17/67 mẫu (strict); trước W1, mọi cấu hình đều đúng 0/67. US không giảm.

**Nhận định:**
- Với thiết lập của C, C2 và H3, chưa thấy bằng chứng cho thấy fine-tune trên 1.000 mẫu VN cải thiện accuracy trên tập VN 500 mẫu, ở cả hai mức bỏ hoa/thường và strict. Đồng thời có dấu hiệu giảm độ chính xác trên US.
- Chưa kết luận được nguyên nhân đơn lẻ; có thể do quy mô VN, nhãn nhiễu, hoặc cách chọn checkpoint và siêu tham số.
- Riêng mức tụt US: C2 cho thấy nó nhiều khả năng do mâu thuẫn quy ước hoa/thường giữa nhãn VN và nhãn USPTO.
- Còn VN không tăng dù thêm bước (60 epoch) và trộn US. Điểm nghẽn là nhãn có dấu và nhãn dài hơn 25 ký tự; hai nhóm này cộng lại chiếm 34,8% test và chưa mẫu nào đúng.
- **W1 cho thấy khi có đủ dữ liệu cùng nguồn (gấp 60 lần) thì VN tăng rõ.** Caveat: dữ liệu train W1 lấy cùng nguồn WIPO với bộ test VN. Đã loại trùng serial, trùng nhãn và ảnh gần trùng (mục 6).

### 2.3. Bổ sung phân tích (hand-off 2026-12-10, số đã kiểm lại)

**VN 2.000 mẫu (zero-shot) chia theo nhóm đọc được:**

| Nhóm | Số mẫu | `parseq_ft` đúng | E1 đúng | Ghi chú |
|---|---:|---:|---:|---|
| Dài >25 ký tự | 425 (21,2%) | 0 | 0 | Ngoài giới hạn decode |
| Ngoài charset (≤25) | 19 (0,9%) | 0 | 0 | Ngoài charset 217 |
| Có chữ thường, không dấu | 415 (20,8%) | 0 (nocase 64,6%) | 0 (nocase 44,6%) | Lỗi quy ước hoa/thường |
| Có dấu | 267 (13,4%) | 1 (bỏ dấu+hoa/thường 36,3%) | 1 (12,4%) | Gần như chưa học dấu |
| Toàn HOA, không dấu | 874 (43,7%) | 551 (63,0%) | 399 (45,7%) | Nhóm đọc được |

**US theo `drawing_kind` (n=2.847):** `standard_character` 98,3% (`parseq_ft`) nhưng `design_with_words` 40,9%, `stylized_words` 67,9% → domain shift VN một phần là logo/chữ cách điệu.

**C/B trên VN 500 (1b):** C best nocase 39,20% (mốc 40,80%), C last 39,00%; B/E2 25,00%. C không vượt mốc; dấu hiệu duy nhất là số pred có dấu tăng (3→18/22) nhưng nhóm có dấu vẫn yếu.

### 2.4. Kiến trúc: bảng ký tự, các lớp, lớp đầu ra (kiểm 22/12/2026, bổ sung 25/12/2026)

Trả lời ý "nghiên cứu về vocab, xem output layer (số chiều…)" ở buổi checkpoint 2. Chi tiết ở bản đầy đủ, cuối mục 2.1. Số lấy từ mã nguồn và checkpoint thật, không train, không chấm.

- **Bảng ký tự 217 ký tự (NFC):** 10 chữ số + 52 chữ Latin + 134 chữ Việt ngoài Latin + 21 dấu câu/ký hiệu/khoảng trắng. 134 = (7 chữ riêng ă â đ ê ô ơ ư + 12 nguyên âm × 5 thanh) × 2 hoa/thường. Ở NFC mỗi tổ hợp "nguyên âm + thanh" (ví dụ "ế") là **một lớp đầu ra riêng**; thanh không phải token riêng.
- **Lớp đầu ra:** CTC (CRNN, SVTR-CTC, K) có 218 lớp = 217 + `blank`; PARSeq dự đoán 218 lớp = 217 + `EOS`; TRBA có 220 logit (thêm BOS/PAD, không bao giờ là đích).

| Model | Đầu vào → đặc trưng | Đầu ra (bước × lớp) | Tham số | Phụ thuộc bảng ký tự |
|---|---|---|---:|---:|
| CRNN | 32×128 → 7 conv VGG → 512×1×33 → 2 BiLSTM 256 | 33 × 218 | 8.424.026 | 1,33% |
| SVTR-CTC | 32×128 → 2 conv + 4 khối trộn cục bộ và attention → 192×4×32 → 32 cột | 32 × 218 | 2.379.194 | 1,77% |
| TRBA | 32×128 → TPS → ResNet → 2 BiLSTM → decoder attention 26 bước | 26 × 220 | 49.883.236 | 0,23% |
| PARSeq | 32×128 → ViT 128 token × 384, 12 lớp → 1 lớp decoder, 26 vị trí truy vấn | tối đa 26 × 218 | 23.927.258 | 0,70% |
| K | 50×200 xám → 2 conv → Dense 64 → 2 BiLSTM | 50 × 218 | 459.674 | — |

- **Transfer learning:** fine-tune chỉ khởi tạo lại phần phụ thuộc bảng ký tự (lớp ra, và embedding với PARSeq/TRBA), tức 0,23–1,77% tham số; phần còn lại giữ trọng số pretrained.
- **Lớp ra chưa được học khi zero-shot:** train US chỉ dùng 77/217 lớp; 115/134 lớp chữ Việt chưa từng xuất hiện. Trên VN 2.000, 204 nhãn chứa chữ chưa học và cả 5 model zero-shot đều đúng 0,0% ở nhóm này (trần zero-shot 67,6%).
- **Kiến trúc không chặn việc học chữ mới:** W1 (ảnh WIPO thật, đủ 67 chữ) phát 60/65 loại chữ Việt có trong VN 2.000, trúng 50 loại; nhóm 204 nhãn lên 29,9%. T2 (tổng hợp, 2 epoch, lr thấp) thì chưa học được. Nút thắt là dữ liệu và lượt train, không phải số chiều lớp ra.
- **Giới hạn 25 ký tự gắn vào kiến trúc:** PARSeq có 26 vị trí truy vấn, TRBA giải mã 26 bước, CTC chỉ 32–33 cột. Nâng giới hạn (W3, đề xuất) phải đổi số vị trí truy vấn hoặc kích thước ảnh, kèm dữ liệu nhãn dài.

## 3. Vì sao val_loss thường thấp hơn loss train?

- `loss train` đo trên ảnh đã augment và ở chế độ train (BatchNorm/dropout khác eval); `val_loss` đo trên ảnh gốc ở chế độ eval. Hai số không so trực tiếp được.
- Kiểm tra thực nghiệm (04/12/2026, `train_sample` 2.846 mẫu, seed 1111, chấm không augment): cả 6 checkpoint đều cho `train_sample >= val` (chênh +0,18 đến +12,40 điểm). Ví dụ E1: val 82,33% nhưng train-sample 90,06%. Điều này phù hợp với giải thích “đo khác điều kiện”, không cho thấy val dễ hơn train.
- Cách đọc đúng: xem **xu hướng** loss/accuracy và so **val vs test cùng miền**. Val và test US chênh chỉ ~1–2 điểm → val đại diện ổn cho miền US.

## 4. Đường cong E1/E2/C/C2 (bổ sung)

Hình lưu tại `reports/figures/e1_e2_c/` và `reports/figures/c2/` (sinh từ TensorBoard, không ghi đè hình cũ). Đồ thị đếm epoch từ 1.

- **E1 (CRNN from-scratch, 50 epoch):** val tăng nhanh rồi gần bão hoà sau ~epoch 32; đỉnh trước SWA 82,26%, sau SWA 82,33%. Run có resume sau mất điện (4 file tfevents, có vùng bước lặp lại quanh epoch 43–49). Chưa thấy dấu hiệu overfit rõ.
- **E2 (CRNN mix US+VN, 30 epoch):** val trộn (chủ yếu US) đạt 74,14% sau SWA; thấp hơn E1 trên cùng kiểu val. Chưa đủ căn cứ kết luận nguyên nhân đơn lẻ.
- **C (PARSeq fine-tune VN, 30 epoch):** val chỉ VN 394 mẫu; accuracy gần phẳng 36,04%→37,56%→36,55% dù val_loss giảm 4,52→3,19. Cần đọc thận trọng (loss và exact-match khác nhau; val nhỏ).
- **C2a / C2b (PARSeq, nhãn VN viết HOA, 30 / 60 epoch):** val VN phẳng 51–53% ngay từ epoch đầu. C2b có val_loss thấp nhất ở epoch 9 trên đồ thị rồi tăng 6% tới epoch 60 trong khi loss train vẫn giảm, nên thêm epoch không giúp.
- Tiêu đề ảnh E2 ghi "chưa xong hoặc đang train" là sai nhãn do run thiếu file đánh dấu `DONE`; log có đủ 30 epoch.
- **K / T2 / W1 (bổ sung 25/12/2026, `reports/figures/k_t2_w1/`):**
  - K: val bằng 0% ở 4 epoch đầu, vì model chỉ phát ký tự trống. Sau đó val tăng vọt lên 66,51% ở epoch 7 rồi lên dần 77,13%; val_loss vẫn giảm tới cuối.
  - T2: chỉ có 2 điểm val (88,86% → 89,04%).
  - W1: val gộp US + VN đạt 84,60% → 85,49%, val_loss đi ngang, loss train còn giảm.

## 5. Kết quả H3/H4/H5 (12/12/2026; kiểm lại 14/12/2026)

Tên H3/H4/H5 theo tên nhánh `exp/huong*`, không trùng số hướng trong `docs/hand_off_phan_tich_vn_2026-12-10.md`. Chi tiết ở bản đầy đủ, mục 2.7. Epoch ghi theo tên file checkpoint, đếm từ 0.

- **H3 (C2a với batch 16):** VN 500 đạt 40,40% (26,60%), US 88,65%. So từng mẫu với mốc trên VN: đúng thêm 5, sai thêm 7 (p ≈ 0,77). Val VN chỉ chênh 5 mẫu trên 394 suốt 30 epoch.
- **H4 (thêm 2.751 logo US mới, 15 epoch, có resume):** US 90,17% (best) / 90,24% (last), so với mốc 88,69%: đúng thêm 61, sai thêm 19 (p < 0,001). Phần tăng nằm chủ yếu ở nhóm logo `design_with_words` (40,9% → 46,7%; đúng thêm 36, sai thêm 12) và chữ đánh máy (98,3% → 99,1%). **Chưa chấm VN**, nên chưa biết thêm logo có giúp VN không.
- **H5 (thêm 1.864 mẫu IP Vietnam, 30 epoch):** test riêng 233 mẫu đạt 56,22%; US 88,76%. **Chưa kết luận được:**
  - chưa chấm mốc `parseq_ft` trên cùng 233 mẫu;
  - test đã lọc bỏ nhãn dài hơn 25 ký tự và ký tự lạ, nên không so được với 40% của VN 500;
  - val đạt 61,37% ngay sau epoch đầu và chỉ tăng 2 mẫu sau 30 epoch.
- **Đồ thị:** `reports/figures/huong345/` (từng run và so sánh val loss). Tiêu đề ảnh ghi "chưa xong hoặc đang train" là sai nhãn do run thiếu file đánh dấu `DONE`; log có đủ số epoch. H4 có val_loss thấp nhất ở epoch đầu rồi tăng 7% trong khi loss train giảm, nhưng val_accuracy vẫn tăng chậm đến gần cuối và test US tăng rõ.

## 6. Kết quả K / T1 / T2 / W1 / W2 (22–26/12/2026)

- Các thí nghiệm này train và chấm trên máy craw (CPU); chi tiết ở bản đầy đủ, mục 2.8.
- Thước đo chính là nocase. VN 500 tách từ lượt chấm VN 2.000 theo `serial_number`. McNemar dùng binomial exact hai phía.

**Bảng gộp:**

| Mô hình | Test US | VN 2.000 nocase (strict) | VN 500 nocase (strict) | 204 nhãn có chữ chưa có trong train US | Chữ Việt phát / trúng trên VN 2.000 |
|---|---:|---:|---:|---:|---:|
| `parseq_ft` (mốc) | 88,69% | 41,05% (27,60%) | 40,80% (26,60%) | 0% | 11 / 2 |
| K | 76,12% | 18,55% (12,90%) | 18,00% (12,80%) | 0% | 0 / 0 |
| T2 | 88,76% | 41,35% (27,85%) | 40,80% (27,20%) | 0% | 88 / 9 |
| **W1** | **89,08%** | **47,05% (31,75%)** | **47,80% (32,20%)** | **29,90%** | 1.857 / 508 |

Cột cuối đếm ký tự, không đếm loại chữ. Nhãn VN 2.000 có tổng 2.998 chữ Việt.

**K: mô hình nhỏ kiểu ví dụ Keras `captcha_ocr`, viết lại bằng PyTorch, train từ đầu chỉ trên US.**
- 0,46 triệu tham số; 20 epoch trên CPU trong 3 giờ 6 phút.
  - Gặp OOM 2 lần, nên từ epoch 5 train trên `lmdb_cap2048`.
  - Val US tốt nhất 77,13% ở epoch 19, cũng là checkpoint cuối.
- **So với `crnn_ft`:** K hơn trên US (p = 0,042) nhưng kém xa trên VN (p = 5,5e-39).
  - Trong 1.352 mẫu VN đọc được (bỏ 444 mẫu ngoài phạm vi và 204 mẫu có chữ chưa có trong train US), K chỉ đúng 27,4%.
- **Nhận định:**
  - Mức sụt từ US sang VN của K lớn nhất trong các model CTC. K sai cả những mẫu đọc được, không chỉ mẫu có chữ Việt chưa thấy.
  - Đổi kiến trúc không thay được dữ liệu có dấu.

**T1: thu ảnh test US về khung 200×200, JPEG q75, như thumbnail WIPO.**
- 2.839/2.847 ảnh bị thu nhỏ; cỡ trung vị từ 600×250 xuống 200×83 px.
- `parseq_ft` 88,69% → 88,76% (p = 0,754); `crnn_ft` 74,89% → 75,34% (p = 0,066).
- **Nhận định:** cỡ ảnh và kiểu nén của thumbnail không phải nguyên nhân VN thấp, vì mọi model đều đưa ảnh về 32×128.

**T2: train tiếp `parseq_ft` 2 epoch trên US và 20.000 ảnh chữ Việt tổng hợp.**
- Best trùng checkpoint cuối (epoch 1, val 89,04%).
- lr đỉnh thật chỉ 3,5e-5, vì strhub nhân lr với `batch/256`. Loss train vẫn đang giảm khi dừng.
- US và VN đều ngang mốc (p = 0,87 và 0,54). Held-out tổng hợp chỉ tăng từ 0,40% lên 0,70%.
- Trên 267 nhãn có dấu: nocase tăng từ 0,75% lên 2,62%, nhưng chấm bỏ dấu giảm từ 36,33% xuống 29,21% (p = 0,0034).
- **Nhận định:** model bắt đầu phát dấu nhưng phần lớn sai dấu, và chưa học được lớp chữ có dấu mới.

**W1: train tiếp `parseq_ft` 3 epoch trên 60.000 ảnh WIPO thật và 20.000 ảnh US (24–25/12/2026, 6 giờ 57 phút).**
- **Dữ liệu:**
  - 40.000 nhãn có chữ Việt và 20.000 nhãn không dấu, viết HOA. Đủ 67 chữ Việt; mỗi chữ có từ 46 đến 8.288 lượt.
  - Đã loại khỏi dữ liệu train: 1.556 bản ghi trùng serial với VN 2.000, 5.824 bản ghi trùng nhãn, và 3 ảnh gần trùng. Kiểm lại ngày 25/12: không serial nào trùng.
- lr đỉnh thật 1,75e-4, gấp 5 lần T2. Best là epoch 2, trùng checkpoint cuối.
- **So với `parseq_ft`:**
  - VN 2.000: đúng thêm 156 mẫu, sai thêm 36 (p = 5,3e-19).
  - VN 500: đúng thêm 39, sai thêm 4 (p = 3,1e-08).
  - US: 88,69% → 89,08% (p = 0,29), không bị quên.
- **Các nhóm nhãn VN:**
  - 204 nhãn có chữ chưa có trong train US: 0% → 29,9%.
  - 1.352 nhãn còn lại: 60,72% → 65,01%.
  - 267 nhãn có dấu trong phạm vi: 0,75% → 30,71%.
- Held-out tổng hợp đạt 11,8%, dù W1 không train trên ảnh tổng hợp.
- **Nhận định:**
  - Đây là cấu hình đầu tiên làm VN tăng có ý nghĩa thống kê. Model học được các lớp chữ có dấu mới, và còn thích nghi được với kiểu ảnh VN.
  - So với T2, W1 đổi cùng lúc dữ liệu, lr, số epoch và tỉ lệ dữ liệu mới, nên chưa biết yếu tố nào quyết định.
  - Trần còn lại là giới hạn 25 ký tự: 425 nhãn (21,3%) dài hơn mức này.
- **Caveat:**
  - VN 2.000 không còn là zero-shot với W1, vì dữ liệu train lấy cùng nguồn WIPO. Chưa đo được việc train có nhãn của cùng chủ đơn hoặc cùng series với mẫu test hay không.
  - Cả 500 mẫu val VN nằm trong VN 2.000, nhưng không thuộc VN 500. Trên 1.500 mẫu còn lại, nocase vẫn tăng từ 41,33% lên 48,33%.

**W2: như W1 nhưng lấy cả kho WIPO (586.284 ảnh) cùng 51.230 ảnh US, 2 epoch.**
- Nhánh `35-w2-wipo-full`.
- Train từ 00:47 ngày 25/12/2026. Lần val đầu, sau 1/4 epoch, đạt 84,85%; W1 đạt 84,60% sau epoch đầu, trên cùng tập val.
- Dự kiến xong sáng 26/12/2026. Kết quả sẽ bổ sung sau.

## 7. Việc còn mở

- **W2:** chấm khi train xong (dự kiến 26/12/2026), rồi bổ sung vào mục 6 và vào bản đầy đủ, mục 2.8.
- **Đề xuất, chưa có lệnh chạy:**
  - W3: nâng giới hạn 25 ký tự, vì đây là trần lớn nhất còn lại, 425/2.000 nhãn VN.
  - Tách yếu tố của W1, ví dụ chạy lại T2 với lr như W1.
- **Chấm bổ sung H3–H5** theo `docs/hand_off_cham_bo_sung_2026-12-14.md`: ngày 25/12/2026 chưa có kết quả trên remote. Chưa có nhánh `25-cham-bo-sung`, cũng chưa có thư mục `reports/cham_bo_sung/`.
- Quyết định có dò `lr` và có chạy lại E2 50 epoch (cùng ngân sách E1) hay không; nếu dò thì chỉ nhìn val VN, không nhìn test. Tăng epoch đã thử ở C2b, đổi batch đã thử ở H3; VN đều không tăng.
- Duyệt tay nhãn VN (góp ý #4) và hỏi lại góp ý #7.
- Bổ sung `charset_test.txt`/quy tắc chuẩn hoá cho dấu tiếng Việt (ý 1b.3) nếu tiếp tục nhánh VN.
- Baseline train từ đầu: đã có E1 (`crnn`, 50 epoch), `svtrctc` (10 epoch) và K (`captcha_ctc`, 20 epoch). Chưa có cặp cùng số epoch giữa bản train từ đầu và bản fine-tune.

## 8. Tài liệu tham chiếu

- Bản đầy đủ: `BAO_CAO_TONG_KET_DAT_LIEU_HUAN_LUYEN.md`
- Handoff: `docs/hand_off_bao_cao_2026-12-04.md`, `docs/hand_off_nhanh_c_2026-12-03.md`, `docs/hand_off_phan_tich_vn_2026-12-10.md`, `docs/hand_off_cham_bo_sung_2026-12-14.md`
- Thiết kế/acceptance: `DESIGN.md`, `ACCEPTANCE.md`, `REVIEW.md`
- Số liệu/kết quả: `reports/parseq_ft_us.summary.json`, `reports/parseq_ft_vn500.summary.json`, `reports/nhanh_c/parseq_ft_vn_c/*`, `reports/figures/e1_e2_c/`, `reports/figures/c2/`, `reports/figures/huong345/`, `reports/huong3/`, `reports/huong4/`, `reports/huong5/`, `reports/train_sample/`, `reports/k/`, `reports/t2/`, `reports/w1/`, `reports/figures/k_t2_w1/`
- Lệnh chạy: `scripts/05_train.sh`, `scripts/06_eval.sh`, `scripts/07_report.sh`, `scripts/10_train_scratch_50ep.sh`
