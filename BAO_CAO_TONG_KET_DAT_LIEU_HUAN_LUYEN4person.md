# Báo cáo tổng kết: dữ liệu & huấn luyện (bản đọc nhanh)

> Bản rút gọn để người đọc nắm kết quả. Bản đầy đủ (log, chi tiết từng epoch, lệnh tái lập): `BAO_CAO_TONG_KET_DAT_LIEU_HUAN_LUYEN.md`. Cập nhật: 04/12/2026; bổ sung C2 11/12/2026.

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

*Số đo:* thước đo chính từ 11/12/2026 là accuracy exact **bỏ hoa/thường** (đúng toàn bộ chuỗi sau khi đưa về chữ HOA; dấu vẫn phải đúng), vì nhãn USPTO luôn viết HOA kể cả khi ảnh có chữ thường (bản đầy đủ, mục 2.4 "Chọn thước đo chính"). Số strict trong ngoặc. Trên US hai mức trùng nhau. Test US 2.847 mẫu. Test VN 2.000 là zero-shot chưa duyệt tay; test VN 500 (1b) là in-domain.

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

**Đọc số (dữ kiện):**
- C (best) so với mốc `parseq_ft` gốc trên cùng 500 VN: bỏ hoa/thường giảm nhẹ 40,80% → 39,20% (−1,60 điểm, trong biên CI 95% khoảng ±4,3 điểm; strict 26,60% → 26,40%), char gần như ngang (34,83% vs 34,85%), US giảm 4,25 điểm.
- B (E2) so với A (E1) trên cùng 500 VN: bỏ hoa/thường giảm 3,60 điểm (28,60% → 25,00%; strict −1,60 điểm); US giảm 6,43 điểm. E2 chỉ train 30 epoch so với 50 của E1.
- C dùng val chỉ VN (394 mẫu dùng được) và chọn checkpoint theo `val_accuracy`; `val_loss` giảm nhưng `val_accuracy` gần phẳng — cần đọc thận trọng.
- C2 (11/12/2026) chỉ khác C ở chỗ nhãn VN viết HOA (giữ dấu). US giữ nguyên: so với mốc, C2a đúng thêm 21, sai thêm 20; C2b đúng thêm 19, sai thêm 13. VN ngang mốc: C2b best đúng thêm 7, sai thêm 4 (p ≈ 0,55). Val C2b đứng ở 51–53% suốt 60 epoch; nhãn có dấu vẫn đúng 0/67 mẫu.

**Nhận định:** với thiết lập hiện tại, chưa thấy bằng chứng cho thấy fine-tune trên 1.000 mẫu VN cải thiện accuracy trên tập VN 500 mẫu (ở cả hai mức bỏ hoa/thường và strict); đồng thời có dấu hiệu giảm độ chính xác trên US. Chưa kết luận nguyên nhân đơn lẻ (có thể do quy mô VN, nhãn nhiễu, cách chọn checkpoint/siêu tham số). Riêng mức tụt US: C2 cho thấy nó nhiều khả năng do mâu thuẫn quy ước hoa/thường giữa nhãn VN và nhãn USPTO. Còn VN không tăng dù thêm bước (60 epoch) và trộn US; điểm nghẽn là nhãn có dấu và nhãn dài hơn 25 ký tự (cộng lại 34,8% test, chưa mẫu nào đúng).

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

## 3. Vì sao val_loss thường thấp hơn loss train?

- `loss train` đo trên ảnh đã augment và ở chế độ train (BatchNorm/dropout khác eval); `val_loss` đo trên ảnh gốc ở chế độ eval. Hai số không so trực tiếp được.
- Kiểm tra thực nghiệm (04/12/2026, `train_sample` 2.846 mẫu, seed 1111, chấm không augment): cả 6 checkpoint đều cho `train_sample >= val` (chênh +0,18 đến +12,40 điểm). Ví dụ E1: val 82,33% nhưng train-sample 90,06%. Điều này phù hợp với giải thích “đo khác điều kiện”, không cho thấy val dễ hơn train.
- Cách đọc đúng: xem **xu hướng** loss/accuracy và so **val vs test cùng miền**. Val và test US chênh chỉ ~1–2 điểm → val đại diện ổn cho miền US.

## 4. Đường cong E1/E2/C (bổ sung)

Hình lưu tại `reports/figures/e1_e2_c/` (sinh từ TensorBoard, không ghi đè hình cũ).

- **E1 (CRNN from-scratch, 50 epoch):** val tăng nhanh rồi gần bão hoà sau ~epoch 32; đỉnh trước SWA 82,26%, sau SWA 82,33%. Run có resume sau mất điện (4 file tfevents, có vùng bước lặp lại quanh epoch 43–49). Chưa thấy dấu hiệu overfit rõ.
- **E2 (CRNN mix US+VN, 30 epoch):** val trộn (chủ yếu US) đạt 74,14% sau SWA; thấp hơn E1 trên cùng kiểu val. Chưa đủ căn cứ kết luận nguyên nhân đơn lẻ.
- **C (PARSeq fine-tune VN, 30 epoch):** val chỉ VN 394 mẫu; accuracy gần phẳng 36,04%→37,56%→36,55% dù val_loss giảm 4,52→3,19. Cần đọc thận trọng (loss và exact-match khác nhau; val nhỏ).

## 4. Kết quả hướng 3/4/5 (12/12/2026, bổ sung)

- **H3 (VN-only, HOA giữ dấu, batch 16, 30ep, base parseq_ft gốc)** — nhánh `exp/huong3-vn-upper`: train xong (best val 52.28% ep28). Eval best/last: US 88,65% (nocase 88,65%, n=2847); VN1b_upper 40,40% (nocase 40,40%, n=500, in-scope 51,93%). So cùng protocol VN500 nocase: mốc 40,80%, C2b best 41,40%, H3 40,40% → chưa vượt mốc/C2b.
- **H4 (thêm 5k logo US mới USPTO, 2024-01-01..2026-12-10, codes 3/5, seed 1111)** — nhánh `exp/huong4-logo-us-5k`: meta 5000 dòng, tải 3290 ảnh; lọc trùng còn 2.751 mẫu mới, merge LMDB train 53.981 (51.230+2.751), val copy US. Train đủ 15 epoch (resume từ `last.ckpt` qua timeout; flag `--resume` đã thêm vào `scripts/05_train.sh`); best val 90.65% ep12. Eval cuối test_us (n=2847): best 90.17% / last 90.24% acc-nocase, 1-NED 96.38/96.43%, CER 4.86/4.82% — cao hơn mốc parseq_ft gốc (88.69% / 96.43%).
- **H5 (IP Vietnam crawl, lọc tự động, HOA giữ dấu, 30ep)** — nhánh `exp/huong5-vn-ip-1k`: crawl 3000, lọc còn 2330 (charset+len<=25), split 8/1/1 = 1864/233/233 (`lmdb_vn_ip5`). Train xong 30ep (best val 62.23% ep11). Eval best/last: test_us 88.76-88.80% acc/nocase (n=2847); test_vn_ip5 56.22% acc/nocase, 1-NED 82.45-82.59% (n=233). Test là split IP Vietnam (233 mẫu) — **không so trực tiếp với VN500 1b/zero-shot 2000**; US gần giữ mốc.

- **Đồ thị val loss H3/H4/H5:** `reports/figures/huong345/val_loss_so_sanh.png` (số liệu: `val_loss_so_sanh.json`). H4 val_loss đáy epoch 1 rồi tăng 7% tới epoch 15 trong khi train loss giảm, dù val_accuracy tốt nhất epoch 13 — có dấu hiệu overfit theo val_loss, cần đọc cùng accuracy.

## 5. Việc còn mở

- Quyết định có dò `lr` cho C và có chạy lại E2 50 epoch (cùng ngân sách E1) hay không; nếu dò thì chỉ nhìn val VN, không nhìn test. Tăng epoch đã thử ở C2b (60 epoch), VN không tăng.
- Duyệt tay nhãn VN (góp ý #4) và hỏi lại góp ý #7.
- Bổ sung `charset_test.txt`/quy tắc chuẩn hoá cho dấu tiếng Việt (ý 1b.3) nếu tiếp tục nhánh VN.
- Chạy baseline từ đầu (SVTR/CRNN) thêm bằng chứng cho “train từ đầu vs fine-tune” (đã có E1; chưa có SVTR from-scratch).

## 6. Tài liệu tham chiếu

- Bản đầy đủ: `BAO_CAO_TONG_KET_DAT_LIEU_HUAN_LUYEN.md`
- Handoff: `docs/hand_off_bao_cao_2026-12-04.md`, `docs/hand_off_nhanh_c_2026-12-03.md`
- Thiết kế/acceptance: `DESIGN.md`, `ACCEPTANCE.md`, `REVIEW.md`
- Số liệu/kết quả: `reports/parseq_ft_us.summary.json`, `reports/parseq_ft_vn500.summary.json`, `reports/nhanh_c/parseq_ft_vn_c/*`, `reports/figures/e1_e2_c/`, `reports/train_sample/`
- Lệnh chạy: `scripts/05_train.sh`, `scripts/06_eval.sh`, `scripts/07_report.sh`, `scripts/10_train_scratch_50ep.sh`
