# Bàn giao: vì sao test VN dưới 30% và hướng cải thiện (10/12/2026)

- **Mục đích:** ghi lại phân tích vì sao accuracy trên test VN thấp (cao nhất 27,6%), và các hướng cải thiện đã đề xuất, để AI khác đọc rồi làm tiếp mà không phải phân tích lại từ đầu.
- **Người đọc:** AI bên kia, hoặc bất kỳ AI/người nào làm tiếp báo cáo và thí nghiệm VN.
- **Phạm vi:** chỉ phân tích trên các CSV chấm sẵn và quan sát ảnh. **Chưa sửa báo cáo, chưa sửa code, chưa chạy train/eval.** Các đề xuất ở mục 3 chỉ được chạy khi người dùng ra lệnh rõ ràng.
- **Mốc code:** nhánh `17-bao-cao-gop-y` @ `cfa0e12`.
- **Nguồn số liệu:**
  - `reports/error_analysis/*.csv`: chấm VN 2.000 zero-shot, US 2.847, và E2 trên VN 500.
  - `reports/parseq_ft_vn500.csv`: mốc `parseq_ft` gốc trên 500 mẫu test VN 1b. File này bị `.gitignore` bỏ qua, chỉ có trên máy admin3t.
  - `reports/nhanh_c/parseq_ft_vn_c/2026-12-03_17-56-38/`: CSV chấm, config, log TensorBoard của C.
  - `data/processed/split_train.csv`: cột `drawing_kind` của tập train.
  - LMDB: `data/lmdb/test/test_vn` (2.000 mẫu), `data/lmdb/test/test_us`, `data/lmdb_ft_vn/{train,val}/vn`.

Quy ước: **dữ kiện** là số đếm trực tiếp từ file; **nhận định** là suy luận, chưa có thí nghiệm kiểm chứng.

> **Cập nhật 11/12/2026 (nhánh `21-thuoc-do-nocase`):**
> - Người dùng chốt **accuracy exact bỏ hoa/thường làm thước đo chính**; strict là số phụ. Báo cáo đầy đủ, bản đọc nhanh và bộ câu hỏi bảo vệ (thêm câu 29) đã đổi theo.
> - `error_analysis` có thêm bảng Accuracy, accuracy theo loại nhãn và theo `drawing_kind`; nhóm "chỉ sai dấu" đổi tên thành "sai dấu (có thể kèm hoa/thường)". `reports/figures/err_summary.md` đã chạy lại trên `reports/error_analysis/`.
> - Đã xong hướng 1 ở mục 3 và cả 4 việc ở mục 4. Bảng accuracy US theo `drawing_kind` thực ra đã có từ trước trong báo cáo (Bảng 3, mục 2.4); lần này chỉ thêm dòng E1/E2, sửa ô `svtrctc` logo 3,4% → 3,3% và thêm nhận xét.
> - Số mới trên 500 mẫu test VN 1b (bỏ hoa/thường): E1 28,60%, E2 25,00%, mốc `parseq_ft` 40,80%, C best 39,20%, C last 39,00%. Khối `E1E2-RESULTS` trong báo cáo đã sửa tay; nếu có script sinh lại khối này thì phải đổi cột VN sang bỏ hoa/thường.

> **Cập nhật 11/12/2026, chiều (hướng 2 đã chạy; nhánh `23-bao-cao-c2`):**
> - C2a (nhãn VN viết HOA, 30 epoch) và C2b (viết HOA + 788 mẫu US, 60 epoch) đã chạy xong. Chi tiết ở báo cáo đầy đủ, mục 1.4, phần "Thí nghiệm C2".
> - Bỏ hoa/thường (strict) trên 500 mẫu test VN: C2a 40,60% (26,80%), C2b best 41,40% (27,60%), mốc `parseq_ft` 40,80% (26,60%). US: C2a 88,72%, C2b 88,90%, mốc 88,69%, C best 84,44%.
> - Nhận định: viết HOA nhãn VN làm hết hiện tượng quên US, nhưng VN chỉ ngang mốc. Thêm bước không giúp: val đứng ở 51–53% suốt 60 epoch, nhãn có dấu vẫn đúng 0/67. Hướng 2 coi như hết dư địa; muốn tăng phải làm hướng 3 hoặc 4.
> - `last.ckpt` không phải epoch cuối: "C last" thực ra là epoch 23, không phải 29 (đã sửa ở bảng 1.6 và trong báo cáo). Trọng số trung bình SWA của PARSeq không được ghi ra file nên chưa từng được chấm.

> **Cập nhật 14/12/2026 (nhánh `24-sap-xep-bao-cao`):**
> - Ba nhánh `exp/huong3-vn-upper`, `exp/huong4-logo-us-5k`, `exp/huong5-vn-ip-1k` (chạy trên máy khác) đặt tên H3/H4/H5. Số này **không** trùng số hướng ở mục 3 tài liệu này: H3 là biến thể của hướng 2 (C2a với batch 16), H4 là hướng 3 (thêm logo), H5 là hướng 4a (thêm dữ liệu VN thật).
> - Kết quả ở báo cáo đầy đủ, mục 2.7. H3 ngang C2a (VN 500: 40,40%). H4 tăng US rõ (90,17%, p < 0,001; nhóm logo 40,9% → 46,7%) nhưng chưa chấm VN. H5 đạt 56,22% trên test riêng 233 mẫu nhưng chưa có mốc.
> - Các lượt chấm còn thiếu ghi ở `docs/hand_off_cham_bo_sung_2026-12-14.md`.

## 1. Dữ kiện

### 1.1. Chia 2.000 mẫu VN theo khả năng đọc đúng (`parseq_ft`, accuracy 27,60%)

| Nhóm nhãn | Số mẫu | Số đúng | Vì sao |
|---|---|---|---|
| Dài hơn 25 ký tự | 425 (21,2%) | 0 | Model chỉ sinh tối đa 25 ký tự |
| Có ký tự ngoài bảng 217 ký tự | 19 (0,9%) | 0 | Không có ký tự đó trong đầu ra |
| Trong phạm vi, có chữ thường, không dấu | 415 (20,8%) | 0 | Model không bao giờ sinh chữ thường |
| Trong phạm vi, có dấu | 267 (13,4%) | 1 | Gần như chưa học dấu |
| **Trong phạm vi, toàn chữ HOA, không dấu** | **874 (43,7%)** | **551 (63,0%)** | Nhóm duy nhất model đọc được |

- "Trong phạm vi" là cột `in_scope = 1`: nhãn ≤ 25 ký tự và mọi ký tự thuộc charset (1.556 mẫu).
- Có 551 trên 552 mẫu đúng nằm ở nhóm cuối. Vì vậy 27,6% ≈ 43,7% × 63,0%: dù đọc ảnh hoàn hảo, `parseq_ft` cũng không vượt khoảng 43,7%.
- E1 (CRNN từ đầu, accuracy 20,00%) có cùng hình dạng: 399 trên 400 mẫu đúng nằm ở nhóm cuối, đúng 45,7% trong nhóm.
- Nếu bỏ qua hoa/thường:
  - nhóm có chữ thường đúng 64,6% (`parseq_ft`) và 44,6% (E1), ngang nhóm chữ HOA;
  - nhóm có dấu, xét bỏ cả dấu lẫn hoa/thường, chỉ đúng 36,3% (`parseq_ft`) và 12,4% (E1).

### 1.2. Model không bao giờ sinh chữ thường, vì nhãn USPTO luôn viết HOA

- **Không model nào sinh ra chữ thường:**
  - 0 trên 2.000 dự đoán VN của `parseq_ft` và E1;
  - 0 trên 500 dự đoán test VN của C (best và last) và của B/E2.
- **Ảnh VN có nhãn chữ thường** (`hinh_phan_tich_vn/vn_co_chu_thuong.png`, 16 mẫu ngẫu nhiên): cả 16 ảnh đều có chữ thường thật trên ảnh. Nhãn VN giữ nguyên hoa/thường như trên ảnh.
- **Ảnh US chữ đánh máy** (`hinh_phan_tich_vn/us_chu_danh_may.png`, 16 mẫu ngẫu nhiên): 7 trên 16 ảnh có chữ thường, nhưng nhãn USPTO vẫn viết HOA, và model được tính là đúng. Ảnh logo US (`hinh_phan_tich_vn/us_logo.png`) cũng có nhiều chữ thường.
- **Kết luận dữ kiện:** model đã được dạy nhìn thấy chữ thường thì viết ra chữ HOA. Lỗi hoa/thường trên VN là do US và VN ghi nhãn theo hai cách khác nhau.
- Charset của model vẫn có chữ thường (`charset_train` của C có `a–z` và chữ thường có dấu), nên đây không phải lỗi charset.

> **Đính chính.** Một câu trả lời ngày 09/12 nói lỗi chữ thường "là lỗi thật của model, không phải do cách ghi nhãn", và đề xuất sửa câu "quy ước ghi nhãn" ở mục 2.4 của báo cáo. Câu đó sai: nguyên nhân chính là quy ước ghi nhãn của USPTO. **Giữ nguyên câu ở mục 2.4, không làm theo đề xuất cũ.**

### 1.3. US chỉ dễ vì phần lớn là chữ đánh máy

Accuracy trên test US, chia theo loại hình mà USPTO ghi kèm (cột `drawing_kind`):

| Loại hình | Số mẫu test US | `parseq_ft` | `trba_ft` | E1 |
|---|---|---|---|---|
| Chữ đánh máy (`standard_character`) | 2.288 (80,4%) | 98,3% | 96,4% | 95,1% |
| Chữ cách điệu (`stylized_words`) | 112 | 67,9% | 58,0% | 35,7% |
| Chữ kèm hình, tức logo (`design_with_words`) | 418 | 40,9% | 23,7% | 14,4% |
| Đánh máy kiểu cũ (`typeset_old`) | 29 | 96,6% | 96,6% | 96,6% |

- **Thành phần tập train** (51.230 mẫu):
  - chữ đánh máy 40.693 (79,4%);
  - logo 7.347 (14,3%);
  - chữ cách điệu 2.496 (4,9%);
  - đánh máy kiểu cũ 694 (1,4%).
- **VN không có cột `drawing_kind`.** Quan sát ảnh cho thấy phần lớn ảnh VN là logo.
- **So sánh:** nhóm VN model đọc được (874 mẫu) đúng 63,0%, cao hơn logo US (40,9%).

### 1.4. Nhãn dài

- **Số nhãn VN (2.000 mẫu) theo ngưỡng độ dài:**
  - dài hơn 25 ký tự: 425 nhãn, trong đó 285 nhãn có dấu;
  - dài hơn 32 ký tự: 294;
  - dài hơn 40 ký tự: 199;
  - dài hơn 50 ký tự: 129.
- **Phân bố độ dài:**
  - VN: trung vị 10 ký tự, phân vị 90% là 40 ký tự, dài nhất 342.
  - Test US: trung vị 9, phân vị 90% là 19, không có nhãn nào dài hơn 25.

### 1.5. 16 mẫu sai ngẫu nhiên trong nhóm "chữ HOA, không dấu" (chỉ để minh hoạ)

Ảnh ở `hinh_phan_tich_vn/vn_chu_hoa_bi_sai.png`. Tự phân loại bằng mắt:

- **7 mẫu nhãn mơ hồ:** nhãn chép thêm chữ cái trong logo hoặc monogram, theo thứ tự không suy ra được từ ảnh. Model thường đọc đủ chữ nhưng sai thứ tự hoặc thiếu chữ cái nằm trong hình.
- **3 mẫu sai rất ít:** lệch 1 ký tự, một khoảng trắng hoặc dấu "+".
- **2 mẫu** sai ở dòng tagline chữ nhỏ dưới logo.
- **1 mẫu** ảnh quá nhỏ.
- **3 mẫu** chữ cách điệu, đọc sai thật.

### 1.6. B và C trên 500 mẫu test VN 1b

| Model | Accuracy | Nhóm HOA không dấu (218 mẫu) | Nhóm có chữ thường, bỏ hoa/thường (104 mẫu) | Nhóm có dấu, bỏ dấu và hoa/thường (67 mẫu) | Số dự đoán có dấu |
|---|---|---|---|---|---|
| `parseq_ft` gốc | 26,60% | 61,0% (133) | 68,3% | 34,3% | 3 |
| C best (epoch 9) | 26,40% | 60,6% (132) | 61,5% | 31,3% | 18 |
| C last (epoch 23) | 27,20% | 62,4% (136) | 56,7% | 29,9% | 22 |
| C2a (epoch 9, nhãn VN viết HOA) | 26,80% | 61,5% (134) | 66,3% | 26,9% | 10 |
| C2b best (epoch 8, viết HOA + 788 US) | 27,60% | 63,3% (138) | 66,3% | 26,9% | 8 |
| C2b last (epoch 12) | 27,00% | 61,9% (135) | 68,3% | 29,9% | 14 |
| B / E2 (CRNN trộn) | 17,80% | 40,8% (89) | 34,6% | 6,0% | 0 |

- **C chỉ có 390 bước cập nhật:** 788 mẫu dùng được / batch 64, khoảng 13 bước mỗi epoch × 30 epoch. Checkpoint best nằm ở bước 130.
  - `val_accuracy`: 36,04% sau epoch đầu → 37,56% ở epoch 9 → 36,55% ở epoch cuối, gần như đứng yên.
  - Loss train: 4,95 → 2,39, vẫn cao.
  - `val_loss`: 4,52 → 3,19.
  - lr 1,4e-4, `warmup_pct` 0,075 (lịch OneCycle của parseq).
- **Dữ liệu fine-tune VN** (`data/lmdb_ft_vn`):
  - train 1.000 nhãn: 386 có chữ thường, 281 có dấu, 212 dài hơn 25 ký tự;
  - val 500 nhãn: 193 có chữ thường, 139 có dấu, 106 dài hơn 25 ký tự.
- **B/E2:** VN chiếm khoảng 3% dữ liệu train (788 × 2 trên khoảng 52.800 mẫu).
- **Ở nhóm chữ thường, C giảm so với mốc:** 68,3% → 61,5% / 56,7%. Nhưng nhóm chỉ có 104 mẫu, nên biên tin cậy rộng (khoảng ±9 điểm). Chưa giải thích được.

## 2. Nhận định (chưa kiểm chứng bằng thí nghiệm)

1. **VN thấp vì hai yếu tố nhân với nhau.**
   - Hơn một nửa số nhãn nằm ngoài những gì model có thể sinh ra: quá dài, có chữ thường, có dấu.
   - Phần còn lại là logo, loại ảnh model đọc kém ở cả hai miền.
2. **Cái gọi là "khác miền US→VN" chủ yếu là khác biệt giữa chữ đánh máy và logo.** Con số 88,7% trên US bị nhóm chữ đánh máy (98,3%) kéo lên.
3. **Lỗi hoa/thường là mâu thuẫn giữa hai quy ước nhãn, không phải do thiếu dữ liệu chữ thường.** Khi trộn (B) hoặc fine-tune (C), dữ liệu VN dạy model viết chữ thường, ngược với những gì US đã dạy. Với lượng dữ liệu VN quá nhỏ, cách viết HOA từ US thắng.
4. **Chữ có dấu không chỉ sai phần dấu mà làm model đọc sai cả chữ gốc** (36,3% so với 63–65%).
5. **C chưa học được gì đáng kể** vì quá ít bước cập nhật. Dấu hiệu duy nhất là số dự đoán có dấu tăng từ 3 lên 18–22.

## 3. Hướng đề xuất, theo thứ tự ưu tiên

| # | Hướng | Cần train? | Lợi ích | Đánh đổi / rủi ro |
|---|---|---|---|---|
| 1 | **Đổi thước đo chính sang không phân biệt hoa/thường.** Giữ số phân biệt hoa/thường làm số phụ. Thêm bảng US theo `drawing_kind` vào báo cáo | Không | VN 2.000: 27,6% → 41,05% (số đã có ở Bảng 1b). Phần lớn công trình nhận dạng chữ, kể cả bài báo PARSeq, báo kết quả chính trên 36 ký tự không phân biệt hoa/thường | Đây là đổi thước đo, model không tốt lên; phải nói rõ. Hội đồng có thể cho là đổi luật để số đẹp: cách đỡ là ảnh US có chữ thường mà nhãn viết HOA (mục 1.2) |
| 2 | **Chạy lại C với nhãn VN viết HOA (giữ dấu) và nhiều bước hơn:** ~~batch nhỏ hơn (ví dụ 16, khoảng 50 bước mỗi epoch)~~ tăng epoch, giữ batch 64 (sửa 11/12/2026, xem ghi chú dưới bảng), trộn lại một phần US để không quên US | Có, ngắn | Bỏ được mâu thuẫn quy ước nhãn; model chỉ phải học thêm dấu. Trần khoảng +4,8 điểm trên VN 2.000 (95 mẫu nhóm sai dấu), thực tế thấp hơn | Cần sửa code (kèm test). Biên tin cậy trên 500 mẫu test là ±3,9 điểm, nên khó chứng minh được cải thiện nhỏ |
| 3 | **Thêm dữ liệu logo:** dùng lại pipeline USPTO (`scripts/01_get_meta.sh`, `02_get_images.sh`) lấy thêm các tuần công bố khác, chỉ giữ `design_with_words` và `stylized_words`; hoặc lặp lại nhiều lần nhóm logo có sẵn trong train | Có, dài | Nhắm đúng điểm yếu chung (logo US 40,9%, VN 63,0%); nhãn cùng quy ước HOA | Phải train lại PARSeq-FT: lần trước mất 7,3 giờ CPU cho 7 epoch trên 51.230 mẫu. Mức tăng chưa ước lượng được. Nhãn logo cũng mơ hồ hơn |
| 4 | **Thêm dữ liệu tiếng Việt có dấu:** (a) crawl thêm VN thật (nhánh `19-train-vn` có code crawl riêng); hoặc (b) sinh ảnh chữ tiếng Việt tự động bằng font có dấu | Có, dài | (a) đúng miền, lấy lại được bộ test 2.000 sạch; (b) nhanh, nhiều, nhãn sạch | (a) crawl lâu, nhãn chưa duyệt; (b) ảnh khác xa logo thật |
| 5 | **Duyệt tay 500 nhãn test VN** (`src/trademark_ocr/vn_review.py`), báo `label_noise_rate` | Không | Cần để mọi cải thiện đo được là đáng tin; 7 trên 16 mẫu sai đã xem là nhãn mơ hồ | Tốn công người |
| — | **Không ưu tiên: nâng giới hạn 25 ký tự** | Có | Nâng lên 32 chỉ gỡ được 131 mẫu, phần lớn dài và có dấu | PARSeq phải đổi số vị trí đầu ra; ảnh 32×128 nén chuỗi dài |

**Sửa hướng 2 (11/12/2026):**
- Không giảm batch để có thêm bước. parseq nhân `model.lr` với `batch/256` (`strhub/models/base.py`), nên batch 16 làm lr giảm 4 lần và tổng mức học gần như không đổi.
- Lr giai đoạn SWA (`train.py`) lại không nhân theo batch, nên ở batch 16 lr cuối quá trình train cao gần gấp 3 đỉnh lr.
- Code hướng 2 đã viết trên nhánh `22-c-nhan-hoa` (tách từ `20-finetune-vn`): `scripts/12_finetune_vn.sh --upper-labels --us-mix N`. Đề xuất hai lượt C2a/C2b ở `docs/p4_finetune_vn.md`, mục C2. Đã chạy ngày 11/12/2026; kết quả ở khối cập nhật đầu tài liệu.

**Khuyến nghị:**
- Nếu sát ngày bảo vệ: làm hướng 1 và 5, cộng bảng `drawing_kind`. Không cần train.
- Nếu còn từ 1–2 tuần trở lên: làm thêm hướng 2, rồi hướng 3.
- Hướng 4 ghi vào báo cáo như hướng phát triển.
- Ngày bảo vệ chưa được xác nhận.

## 4. Việc đang chờ trên báo cáo (chưa làm, cần người dùng đồng ý)

1. **Lỗi số ở mục 2.5**, bảng "Tổng hợp các model đã train", dòng `parseq_ft_vn_c`: C last bỏ hoa/thường ghi **39,60%**, nhưng `eval_last_test_vn.summary.json` cho **39,00%**.
2. **Câu không có căn cứ ở mục 2.5**, phần "Đường cong E1/E2/C": câu nói C có điểm "sau SWA" từ khoảng epoch 22 (hình thoi trên ảnh). Nhưng `reports/figures/e1_e2_c/train_curves.json` không có điểm SWA nào cho C. Theo code `train_curves`, điểm SWA chỉ vẽ cho model có BatchNorm, mà PARSeq không có BatchNorm.
3. **Có thể thêm vào mục 2.4:** bảng chia nhóm ở mục 1.1 và bảng `drawing_kind` ở mục 1.3 của tài liệu này.
4. **Sửa code `error_analysis`:** công cụ in tên nhóm là "chỉ sai dấu", nhưng nhóm này có thể gồm cả mẫu sai hoa/thường. Việc này cần test và nhánh riêng.

## 5. Lưu ý bắt buộc

- **Chỉ chạy train/eval khi người dùng ra lệnh rõ ràng.** Trả lời câu hỏi hay chốt tham số không phải là lệnh chạy.
- **Mọi số liệu VN đều chịu rủi ro nhãn nhiễu:** nhãn VN chưa duyệt tay.
- **Biên tin cậy 95%:** khoảng ±3,9 điểm với 500 mẫu VN, khoảng ±1,3 điểm với 2.847 mẫu US.
- **Dữ liệu cá nhân:** một số nhãn VN chứa họ tên cá nhân kèm số điện thoại (dữ liệu đăng ký công khai nhưng vẫn là dữ liệu cá nhân). Không trích nguyên văn nhãn VN vào báo cáo, tài liệu hay câu trả lời. Các CSV trong `reports/error_analysis/` đã nằm trên git, cần cân nhắc trước khi công khai repo.
- Các đoạn phân tích ở đây do AI làm; người dùng cần rà lại trước khi đưa vào báo cáo.

## 6. Cách tái lập

Chạy từ thư mục repo bằng `.venv/bin/python`.

**Lưu ý pandas:** `DataFrame` có sẵn phương thức `.gt`, nên phải viết `d['gt']`, không viết `d.gt`.

**Chia nhóm theo loại nhãn** (mục 1.1, 1.2, 1.6). Truyền một hay nhiều CSV chấm:

```python
import pandas as pd, sys
for path in sys.argv[1:]:
    d = pd.read_csv(path, keep_default_na=False, dtype={'gt': str, 'pred': str})
    G, P = d['gt'], d['pred']
    low = G.map(lambda s: s != s.upper())          # nhãn có chữ thường
    dia = d['gt_has_diacritics'] == 1
    ins = d['in_scope'] == 1
    easy = ins & ~low & ~dia                        # nhóm model hiện tại có thể đọc đúng
    print(path, 'acc', d['correct'].mean())
    print(' easy', int(easy.sum()), 'acc', d.loc[easy, 'correct'].mean(),
          'đúng ngoài easy', int(d.loc[~easy, 'correct'].sum()))
    cs = ins & low & ~dia
    print(' có chữ thường', int(cs.sum()), 'nocase', d.loc[cs, 'correct_nocase'].mean())
    ds = ins & dia
    print(' có dấu', int(ds.sum()), 'base', d.loc[ds, 'correct_base'].mean())
    print(' pred có chữ thường', int(P.map(lambda s: s != s.upper()).sum()),
          '| pred có dấu', int(P.map(lambda s: any(ord(c) > 127 and c.isalpha() for c in s)).sum()))
```

**US theo `drawing_kind`** (mục 1.3):

```python
import pandas as pd
d = pd.read_csv('reports/error_analysis/parseq_ft_us.csv', keep_default_na=False, dtype={'gt': str})
print(d.groupby('drawing_kind')['correct'].agg(['size', 'mean']))
print(pd.read_csv('data/processed/split_train.csv', dtype=str)['drawing_kind'].value_counts())
```

**Ảnh ghép.**
- Đọc khoá `image-{idx:09d}` trong LMDB, với `idx` lấy từ cột `idx` của CSV.
- Lấy mẫu bằng `DataFrame.sample(n=16, random_state=...)`:
  - ảnh VN dùng seed 1111, đọc `data/lmdb/test/test_vn` (2.000 mẫu);
  - ảnh US dùng seed 7, đọc `data/lmdb/test/test_us`.
- Nhóm VN có chữ thường lọc theo `in_scope=1`, có chữ thường, không dấu.
- Nhóm VN chữ HOA bị sai lọc thêm `correct=0`.
- Mỗi ảnh thu về 300×120 rồi ghép lưới 4×4.

**Bước cập nhật của C** (mục 1.6): đọc log TensorBoard bằng `tensorboard.backend.event_processing.event_accumulator.EventAccumulator`, các tag `loss`, `val_accuracy`, `val_loss`. File `pick_ckpt.json` ghi checkpoint best ở `epoch=9-step=130`.
