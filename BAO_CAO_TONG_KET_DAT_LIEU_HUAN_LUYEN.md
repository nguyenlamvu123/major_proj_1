# Tổng kết: Dữ liệu train/test và quá trình huấn luyện

*Tài liệu tổng hợp cho nhánh `16-fix-review`, lập ngày **15/11/2026** từ dữ liệu thực tế trong `data/` và kết quả đánh giá trong `reports/`; bổ sung nhiều đợt: C2, H3/H4/H5 ngày 14/12/2026; K/T1/T2 ngày 23/12/2026; gần nhất **25/12/2026** (kết quả W1, trạng thái W2, mục 2.8; kiến trúc chi tiết: bảng ký tự, các lớp, đầu ra, cuối mục 2.1).*

> **Thước đo chính (từ 11/12/2026): accuracy exact bỏ hoa/thường** (mức `nocase`: đưa cả dự đoán lẫn nhãn về chữ HOA rồi so khớp nguyên chuỗi; dấu vẫn phải đúng).
> - Lý do: nhãn USPTO luôn viết HOA kể cả khi ảnh có chữ thường, nên model train trên US không thể học hoa/thường. Chi tiết ở mục 2.4, "Chọn thước đo chính".
> - Số strict (phân biệt hoa/thường) vẫn ghi kèm làm số phụ, thường trong ngoặc. Trên test US hai mức trùng nhau; chỉ VN khác.
> - Char-accuracy (1 − CER) vẫn tính phân biệt hoa/thường.
> - Đổi thước đo không làm model tốt lên: `parseq_ft` trên VN 2.000 mẫu từ 27,60% (strict) thành 41,05% chỉ do cách chấm.

## 1. Nguồn dữ liệu (train / test)

### 1.0 Tổng quan: bộ dữ liệu thật dùng để train và chấm

Mọi số liệu train/test ở mục 2 đều dùng bộ dữ liệu dưới đây. Mục 1.1–1.2 mô tả nguồn, cách thu thập và bản thử nghiệm nhỏ (5.000 ảnh US, 50 ảnh VN) dùng để kiểm chứng pipeline trước khi chạy bản đầy đủ.

| Tập | Nguồn — nơi nhãn hiệu được bảo hộ | Số mẫu | Ngày công bố | Dùng để |
|---|---|---|---|---|
| Train | USPTO — nhãn hiệu đăng ký tại **Hoa Kỳ** | 51.230 | 20/10/2026 – 03/11/2026 (3 số Official Gazette) | huấn luyện |
| Val | như trên | 2.846 | như trên | chọn checkpoint, vẽ đường cong |
| Test US | như trên | 2.847 | như trên | chấm một lần |
| Test VN | Cục SHTT Việt Nam (WIPO Publish) — nhãn hiệu nộp đơn/đăng ký tại **Việt Nam** | 2.000 | — | chấm một lần, **không** đưa vào train |

- **Ba tập US** cộng lại là 56.923 mẫu:
  - Lấy từ 60.000 dòng metadata của 3 số Official Gazette.
  - Làm sạch giữ lại 56.923 dòng (94,87%), loại 3.064 nhãn trùng và 13 mẫu thiếu ảnh (`processed/clean_report.json`).
  - Chia 90/5/5 theo nhóm nhãn, seed 1111. Không có nhãn hay số đơn nào trùng giữa các tập (`processed/split_report.json`).
- **"Thị trường đăng ký"** là nơi nhãn hiệu được bảo hộ (Hoa Kỳ hoặc Việt Nam), không phải quốc tịch chủ sở hữu. Nhãn hiệu trong USPTO có thể thuộc doanh nghiệp nước ngoài, và ngược lại.

**Cách viết nhãn.** Sinh bằng `python -m trademark_ocr.label_stats` → `reports/label_stats.md`. Khi chỉ có LMDB đầy đủ (không có CSV split), dùng `--from-lmdb --lmdb-root data/lmdb` (đọc thẳng `label-*`/`meta-*`, không có cột ngày công bố). Bảng dưới đã đối chiếu lại trực tiếp từ **LMDB đầy đủ** (51.230 / 2.846 / 2.847 / 2.000 mẫu) ngày 02/12/2026.

| Tập | Không có chữ thường | Có chữ thường | Có dấu | Chỉ ký tự ASCII |
|---|---|---|---|---|
| Train US | 51.227 (99,99%) | 3 (0,01%) | 252 (0,49%) | 50.916 (99,39%) |
| Val | 2.845 (99,96%) | 1 (0,04%) | 12 (0,42%) | 2.830 (99,44%) |
| Test US | 2.847 (100%) | 0 | 10 (0,35%) | 2.833 (99,51%) |
| Test VN | 1.228 (61,40%) | 772 (38,60%) | 558 (27,90%) | 1.438 (71,90%) |

**Nhận xét:**

1. **Nhãn train không mang thông tin hoa/thường và gần như không có dấu.**
   - 99,99% nhãn train viết HOA, nhưng không phải vì ảnh toàn chữ HOA: USPTO ghi nhãn chữ HOA kể cả khi ảnh có chữ thường. Trong 16 ảnh chữ đánh máy của test US chọn ngẫu nhiên, 7 ảnh có chữ thường (`docs/hinh_phan_tich_vn/us_chu_danh_may.png`). Model vì vậy học cách viết HOA cho mọi chữ, và không bao giờ sinh chữ thường (0 trên 2.000 dự đoán VN của `parseq_ft` và E1). Đây là lý do đồ án lấy accuracy bỏ hoa/thường làm thước đo chính.
   - Nhãn có dấu chỉ chiếm 0,49%, phần lớn là dấu Latin như É, nên chữ có dấu tiếng Việt gần như chưa được học.
   - Theo bảng accuracy theo loại nhãn ở mục 2.4 (Bảng 5), với `parseq_ft` trên VN 2.000 mẫu: 444 nhãn quá dài hoặc có ký tự ngoài bảng không thể đọc đúng; 267 nhãn có dấu gần như không đọc được (0,7%); hai nhóm không dấu còn lại (1.289 mẫu) đọc đúng 63–65%. Đây là các nguyên nhân chính của mức sụt US→VN, không phải overfit.
2. **Ngôn ngữ nhãn chưa đo được trực tiếp.** Dữ liệu không có cột ngôn ngữ, nên dấu là chỉ báo tự động duy nhất:
   - 27,9% nhãn VN có ít nhất một ký tự có dấu, nhưng con số này đếm cả dấu dùng chung với tiếng nước khác (É, Á, Ê, Â…). Phần **chắc chắn là tiếng Việt là 24,55% (491/2.000 nhãn)**: nhãn chứa ký tự chỉ tiếng Việt mới có (ă, đ, ơ, ư, ĩ, ũ hoặc nguyên âm mang dấu thanh như ạ, ả, ế). 67 nhãn có dấu còn lại chỉ dùng dấu chung nên chưa chắc (đếm trên cột `gt` của `reports/parseq_ft_vn.csv`, 04/12/2026).
   - 72,1% còn lại lẫn tên riêng, tiếng Anh, viết tắt và tiếng Việt viết không dấu, chưa tách được.
   - Muốn có tỉ lệ ngôn ngữ thật thì phải gán nhãn tay một mẫu (khoảng 200 nhãn), làm cùng đợt duyệt tay nhãn VN.
3. **Dữ liệu train chỉ trải trong 2 tuần công bố** (3 số Gazette). Kiểu chữ và loại nhãn hiệu có thể kém đa dạng hơn so với lấy rải nhiều năm.

### 1.1 Tập huấn luyện & đánh giá - Hoa Kỳ (USPTO)

#### Nguồn dữ liệu và link tải

Dữ liệu **không có sẵn một gói tải cố định** mà được thu thập trực tiếp từ **USPTO EOG/TMOG REST API** (công khai, không cần API key) rồi tái lập bằng pipeline các nhánh `02`, `03`, `04`, `05`.

> **Phạm vi mục 1.1:** số liệu **5.000 ảnh** dưới đây là **bản thử nghiệm cục bộ** từ 5.000 dòng metadata đầu (một issue), dùng để kiểm chứng pipeline. **Bản huấn luyện đầy đủ** là các LMDB ở mục 1.3 (train **51.230** mẫu); ảnh của bản đầy đủ đã **nhúng trong `data.mdb`**, không nằm trong `raw/images_us/`.

**Nguồn USPTO:** đây là một luồng thu thập dữ liệu (data pipeline) chuẩn để xây dựng cơ sở dữ liệu nhãn hiệu từ Cơ quan Sáng chế và Nhãn hiệu Hoa Kỳ

**Lý do chọn nguồn:**
(1) công khai, **không cần API key**;
(2) API trả đúng trường cần và phân trang nhẹ hơn nhiều so với tải XML gazette 80–105 MB/issue;
(3) có sẵn **nhãn chữ + mã loại hình** để lọc nhãn hiệu có chữ;
(4) metadata và ảnh khớp nhau qua serial/ngày công bố nên tái lập được. Các nguồn thay thế (`bulkdata.uspto.gov`, `trademarks.reedtech.com`) đã ngừng hoạt động; `api.uspto.gov` yêu cầu API key.

| Thành phần                                                                                                                  | Link / lệnh tải                                                                        |
|-----------------------------------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------|
| Mã nguồn + script tái lập dữ liệu                                                                                           | `https://github.com/nguyenlamvu123/major_proj_1.git` (nhánh `16-fix-review`)           |
| PUBLICATIONS_ENDPOINT của API metadata, src/trademark_ocr/fetch_meta.py gửi GET requests để lấy danh sách issue gazette     | `https://tm-eog-service.uspto.gov/eog-rest-service/api/external/search/publications`   |
| SEARCH_ENDPOINT của API metadata, src/trademark_ocr/fetch_meta.py gửi POST requests để tải bản ghi nhãn hiệu của từng issue | `https://tm-eog-service.uspto.gov/eog-rest-service/api/external/search/all`            |
| Ảnh USPTO, src/trademark_ocr/fetch_images.py gửi GET requests tới CDN | https://cdn.uspto.gov/img/{serial_number}/{publicationDate}/{size} trong đó serial_number, publication_date lấy từ metadata (us_marks.csv)           |
| Notebook tải & chuẩn bị dữ liệu (Colab, CPU)                                                                                | `docs/colab/01_download_data.ipynb`                                                    |
| Metadata USPTO (text, 18 cột)                                                                                               | `python -m trademark_ocr.fetch_meta --limit 6000` → `$DATA_ROOT/raw/meta/us_marks.csv` |
| Ảnh nhãn hiệu USPTO (CDN)                                                                                                   | `python -m trademark_ocr.fetch_images` → `$DATA_ROOT/raw/images_us/`                   |

> Trên máy hiện tại, dữ liệu nằm trong `data/` của repo (tức `DATA_ROOT="$PWD/data"`); `/media/zaibachkhoa/AC84-F995/trademark_data` là nơi lưu bản thử nghiệm 5.000 ảnh ban đầu. Trên Colab, dữ liệu US được tải vào ổ máy ảo `/content/trademark_data` rồi sao lưu `raw/meta/`, `raw/images_us.tar`, `processed/`, `lmdb/` lên `MyDrive/trademark_data/`.

#### Mô tả dữ liệu

- **Bài toán**: nhận dạng **một dòng chữ** trên toàn bộ ảnh nhãn hiệu (chưa có bước phát hiện vùng chữ): đầu vào là ảnh nhãn hiệu, đầu ra là chuỗi `word_mark`.
- Đây là bài toán **phân loại ở cấp ký tự/token** (sequence labeling / structured prediction), không phải hồi quy.
- Số lớp là cấp ký tự, không phải mỗi nhãn hiệu một lớp. Bảng nhãn có **217 ký tự** (`configs/hydra/charset/charset_vi.yaml`: chữ hoa/thường, chữ có dấu, số, dấu câu, khoảng trắng); số đầu ra phụ thuộc tokenizer:
  - Số đầu ra theo từng mô hình:
    - **CTC** (CRNN, SVTR-CTC): **218** = 217 ký tự + `blank`.
    - **PARSeq**: **218** = 217 ký tự + `EOS` (head bỏ `BOS`/`PAD`).
    - **TRBA**: **220** logits = 217 ký tự + `EOS` + `BOS` + `PAD`; chỉ dự đoán ký tự + `EOS` (`PAD` bị ignore, `BOS` chỉ làm input).
- **Metadata**: `raw/meta/us_marks.csv` — **6000 dòng**, 18 cột (chủ yếu `serial_number`, `word_mark`, `mark_drawing_cd`, `drawing_kind`, `publication_date`, `owner`, `us_class`, `image_url`…). Thống kê: `raw/meta/us_marks.csv.stats.json`.
- **Ảnh**: `raw/images_us/{serial_number}.png` — **5000 ảnh rời (bản thử nghiệm)** tải từ CDN USPTO (trung bình ~33 KB/ảnh); **1000 dòng metadata còn lại** có `image_status=pending` do lần chạy `fetch_images` chỉ xử lý 5000 dòng đầu, không phải ảnh lỗi. Sổ đăng ký ảnh: `raw/images_us/index.csv` (5000 dòng `ok`, kích thước, sha1…).
- **Nhãn chữ**: Unicode **NFC**, giữ nguyên hoa/thường và dấu, độ dài 2–25 ký tự (mean ≈ 10.65), bảng ký tự 217 ký tự (`configs/hydra/charset/charset_vi.yaml`).
- **Phân bố theo loại nhãn hiệu** (trong 4840 mẫu sạch): `standard_character` 3341, `design_with_words` 853, `stylized_words` 410, `typeset_old` 236.
- **Lưu ý**: nhãn USPTO hầu như viết HOA; ảnh nhãn hiệu thường là ảnh nguyên (logo/nhiều dòng), không phải ảnh dòng chữ đã cắt.

#### Các thao tác làm sạch dữ liệu (nhánh `04`)

Đầu vào là 5000 dòng metadata đầu tiên (tham số `limit=5000`) + ảnh tương ứng trong `index.csv`. Thứ tự lọc cố định:

1. **Chuẩn hoá nhãn**: NFC → gộp khoảng trắng liên tiếp → `strip`.
2. **`no_text`**: nhãn rỗng sau chuẩn hoá.
3. **`too_short`**: nhãn < 2 ký tự.
4. **`too_long`**: nhãn > 25 ký tự (vượt `max_label_length` của mô hình).
5. **`unsupported_char`**: chứa ký tự ngoài bảng ký tự 217 ký tự.
6. **`missing_image`**: không có ảnh `status=ok` trong `index.csv`.
7. **`bad_image`**: file ảnh hỏng/không mở được (kiểm bằng PIL `probe_image`).
8. **`duplicate_label`**: trùng chuỗi nhãn (giữ 1 mẫu; có thể tắt bằng `--no-dedupe`).

Kết quả: **giữ 4840/5000** (`keep_ratio = 0.968`), chỉ rớt **160 `duplicate_label`** (các lý do text đã được lọc từ nhánh `02`). Báo cáo đầy đủ: `processed/clean_report.json`.

> Ở bước thu thập metadata (6000 dòng), nhánh `02` đã loại: `too_long` 517, `design_without_word` 305, `too_short` 72, `unsupported_char` 29. Nhánh `04` chỉ xử lý 5000 dòng đầu nên 1000 dòng metadata còn lại **chưa** được đưa vào tập sạch hiện tại.

#### Chia tập train/val/test (nhánh `05`)

- **Cách chia**: gom các dòng theo **nhóm nhãn** (`word_mark`) rồi trộn **nhóm** bằng seed cố định `1111` → tránh cùng một nhãn xuất hiện ở cả train và test (label leakage).
- **Tỉ lệ**: **90% train / 5% val / 5% test US**. Sau khi nhánh `04` dedupe, mỗi nhãn chỉ còn 1 dòng nên số nhóm = số dòng.
- **Kết quả**: train **4356**, val **242**, test US **242**. Kiểm tra chồng lấn: **0** nhãn và **0** serial giữa mọi cặp tập.
- **Tính tất định**: cùng seed `1111` cho cùng kết quả; báo cáo: `processed/split_report.json`.

| Thành phần | Vị trí (dưới `DATA_ROOT`) | Số lượng / ghi chú |
|---|---|---|
| Metadata thô | `raw/meta/us_marks.csv` + `.stats.json` | 6000 dòng, 18 cột |
| Ảnh gốc | `raw/images_us/` + `index.csv` | 5000 ảnh PNG từ CDN USPTO (1000 metadata còn `pending`) |
| Dữ liệu đã làm sạch | `processed/clean.csv` + `clean_report.json` | **4840** mẫu (giữ 96.8%) |
| Chia tập | `processed/split_train.csv` (4356), `split_val.csv` (242), `split_test_us.csv` (242) | 90/5/5 theo nhóm nhãn, seed 1111, overlap = 0 |
| EDA | `processed/eda_figures/` (`fig_*.png`) | Nhánh 06 |

#### Ghi chú về file CSV trung gian (`data/processed/`) (bổ sung 09/12/2026)

Phần này làm rõ các file CSV trung gian vì có lúc trên máy chỉ còn một phần dữ liệu (LMDB/CSV), còn ảnh raw đầy đủ không còn trên đĩa.

**Hai vị trí từng xuất hiện trên máy:**

| Vị trí | Nội dung | Ghi chú |
|---|---|---|
| `data/processed/` (bản khôi phục từ Google Drive, phục vụ `notebooks/01_eda_us.ipynb`) | `clean.csv` (56.923 dòng), `split_train.csv` (51.230), `split_val.csv` (2.846), `split_test_us.csv` (2.847), `split_test_vn.csv` (2.000), `clean_report.json`, `split_report.json`, `test_vn.txt`, `eda_figures/` | Đầu ra pipeline US đầy đủ; `clean.csv` có schema `serial_number,image_path,word_mark,n_chars,drawing_kind,mark_drawing_cd,publication_date`. |
| `data/processed.bak/` (thư mục đổi tên cục bộ) | `split_vn_train_1b.csv` (1.000), `split_vn_val_1b.csv` (500), `split_vn_test_1b.csv` (500), `eda_figures/` | **Khác nội dung**: chỉ là 3 split VN của thiết kế 1b (schema `word_mark,drawing_kind`), không thay thế `processed/` ở trên. |

**`clean.csv` sinh từ đâu và quan hệ với LMDB:**

- `clean.csv` được sinh bởi `python -m trademark_ocr.clean` (`src/trademark_ocr/clean.py`) từ `raw/meta/us_marks.csv` + `raw/images_us/index.csv` + ảnh raw; sau đó `python -m trademark_ocr.split` (`src/trademark_ocr/split.py`) chia thành `split_train/val/test_us.csv` (seed 1111, 90/5/5).
- `clean_report.json`: đầu vào 60.000, giữ 56.923 (`keep_ratio=0,948717`), loại `duplicate_label=3.064`, `missing_image=13` (có `require_image/check_image=True` khi sinh).
- `clean.csv` là **superset metadata US sạch** (56.923 = 51.230 + 2.846 + 2.847). **LMDB train** (`data/lmdb/train/trademark`, `num-samples=51.230`) chỉ tương ứng `split_train.csv`; val/test_us có LMDB riêng. Vì vậy muốn biết mẫu nào nằm trong LMDB train thì dùng `split_train.csv`, không phải toàn bộ `clean.csv`.

**Về ảnh raw trên máy:**

- Trên máy hiện chỉ còn bộ ảnh raw thử nghiệm ~5.000 ảnh tại `/media/zaibachkhoa/AC84-F995/trademark_data/raw/images_us/` (5.002 file, index 5.000 dòng) — không phải bộ raw đầy đủ dùng lúc sinh `clean.csv`.
- `clean.csv` 56.923 dòng được sinh ở một lần chạy bản đầy đủ (nơi có đủ raw metadata+ảnh). Bộ đầy đủ hiện được dùng lại qua LMDB (`data/lmdb/train|val|test_us`, tổng 56.923 mẫu) — LMDB đã chứa bytes ảnh + nhãn.
- `notebooks/01_eda_us.ipynb` (Fig 4) đã được chỉnh để đọc kích thước ảnh từ LMDB thay cho raw; nếu muốn đọc raw thì dùng symlink `data/raw/images_us` tới thư mục AC84 ở trên.

**Placeholder Git / tái chạy notebook:** `clean.csv` thật nặng (~4,5 MB) và nằm trong `data/` (bị `.gitignore`), nên không commit file dữ liệu; repo chỉ có placeholder `data/processed/clean.csv.empt` (cần `git add -f`) để đánh dấu file được giải thích trong báo cáo.
- `notebooks/01_eda_us.ipynb`: cần `data/processed/clean.csv` thật để chạy Fig 1–3,5; Fig 4 đọc kích thước ảnh từ LMDB (`data/lmdb/train|val|test_us`) và sẽ tự bỏ qua nếu chưa có LMDB.
- `notebooks/02_error_analysis.ipynb`: mặc định đọc bộ CSV đã commit tại `reports/error_analysis/` (12 file: 4 model cũ + `crnn_e1` + `crnn_mix_e2`, US/VN) nên clone + checkout là chạy được. Lưu ý: `crnn_mix_e2_vn.csv` là **VN 500 in-domain (1b)**, khác giao thức VN 2.000 zero-shot của các dòng khác (không gộp kết luận ngang hàng).
- Các CSV eval gốc ở `reports/archive/2026-11-15_23-20-58/*.csv` và `reports/svtrctc_us.csv` (local/nặng) được đánh dấu bằng `*.csv.empt` khi chưa có file thật.

### 1.2 Tập đánh giá mới - Việt Nam (IP Vietnam / WIPO Publish)

Thu thập bằng scraper **WIPO Publish** (nhánh 11), đã được cải thiện ở nhánh `16-fix-review` (§16.5: crawl qua trang trống, dedupe, lọc `registered-only`, công cụ duyệt tay).

**Nguồn WIPO Publish:** cổng tra cứu nhãn hiệu công khai của **IP Vietnam** (Cục Sở hữu trí tuệ) chạy trên nền **WIPO Publish** (`https://wipopublish.ipvietnam.gov.vn/wopublish-search`). Mỗi bản ghi cung cấp nhãn chữ `rs-MK`, số đơn, ngày nộp/công bố, số đăng ký, chủ đơn, nhóm Nice, trạng thái và **ảnh thumbnail** của nhãn.

**Lý do chọn nguồn:**
(1) là nguồn **công khai, chính thống** cho nhãn hiệu Việt Nam;
(2) có **cả nhãn chữ và ảnh** nên dùng trực tiếp làm tập test domain shift US→VN;
(3) nhãn tiếng Việt **có dấu, phân biệt hoa/thường**, khác phân bố USPTO (hầu như viết HOA, ít dấu) → kiểm tra khả năng tổng quát của mô hình;
(4) không cần API key/đăng ký, dù phải crawl Wicket/AJAX và chấp nhận TLS tự ký.

| Thành phần | Link / lệnh tải |
|---|---|
| Mã nguồn + script tái lập dữ liệu VN | `https://github.com/nguyenlamvu123/major_proj_1.git` (nhánh `16-fix-review`), `src/trademark_ocr/fetch_vn.py` |
| Notebook tải & chuẩn bị dữ liệu (Colab, CPU) | `docs/colab/01_download_data.ipynb` — mục **VN — crawl, duyệt tay, LMDB** |
| Metadata + ảnh VN | `python -m trademark_ocr.fetch_vn --limit 50` → `$DATA_ROOT/raw/vn_marks.csv`, `raw/vn_report.json`, `raw/images_vn/<id>.jpg` (đã fix mismatch `reg_no`/`registration_no`) |
| Split test VN | cùng lệnh trên ghi `processed/split_test_vn.csv` (**50 dòng**, mục tiêu ~1–2k) + `processed/test_vn.txt`; đóng gói LMDB: `python -m trademark_ocr.build_lmdb --subset test_vn` |
| Duyệt tay nhãn VN | `python -m trademark_ocr.vn_review make --n 50` → `processed/review_vn.csv`, `review_vn.html`; sửa xong chạy `python -m trademark_ocr.vn_review apply` → `split_test_vn_verified.csv`, `review_vn_report.json` |
| Endpoint khởi tạo phiên (GET) | `GET https://wipopublish.ipvietnam.gov.vn/wopublish-search/public/trademarks?query=*:*` → lấy form id, URL behavior `searchSubmitLink`, `Wicket.Ajax.baseUrl` (TLS tự ký → `verify=False`) |
| Endpoint tìm kiếm (POST AJAX) | `POST <searchSubmitLink behavior URL>`; headers `Wicket-Ajax: true`, `Wicket-Ajax-BaseURL`, `X-Requested-With: XMLHttpRequest`; body `<fid>_hf_0=&intelligentSearchInput=&searchSubmitLink=Tra+cuu` → panel **50 hàng/trang** |
| Phân trang (GET AJAX) | `GET <navigator-next URL>` với cùng header AJAX → tải trang kế tiếp |
| Ảnh thumbnail (GET) | `GET https://wipopublish.ipvietnam.gov.vn/wopublish-search/service/trademarks/application/{id}/thumbnail?noLogo=true&disclaimer=Combined` → JPEG |

> **Nhãn VN chưa duyệt tay:** nhãn chữ `rs-MK` là nhãn đã đăng ký, chưa được đối chiếu tay với chữ hiển thị trên ảnh. **Mọi số liệu VN đều chịu rủi ro nhãn nhiễu**, gồm bảng zero-shot 2.000 mẫu ở mục 2.4 lẫn bảng A/B/C theo thiết kế 1b ở mục 1.4. Tỉ lệ nhãn nhiễu (`label_noise_rate`) chưa được đo.

**Dữ liệu WIPO cào toàn kho (bổ sung 25/12/2026, dùng để train W1/W2 ở mục 2.8):**
- Lượt cào `dt=2026-12-17/run=220021` gồm 992.820 bản ghi nhãn hiệu của WIPO Publish (IP Vietnam), kèm ảnh thumbnail.
- Đây là dữ liệu train, không phải dữ liệu test. Bộ VN 2.000 lấy từ cùng nguồn, nên khi dựng dữ liệu train đã loại các mẫu trùng với VN 2.000 theo ba cách:
  - trùng serial;
  - trùng nhãn, so theo khoá NFC, bỏ khoảng trắng, viết HOA;
  - ảnh gần trùng, tức tương quan từ 0,95 trở lên.
- Dữ liệu cào có tên chủ đơn, trong đó có cá nhân. Vì vậy dữ liệu không đưa vào repo và không chia sẻ ra ngoài. Báo cáo chỉ ghi số đếm.

### 1.3 Định dạng LMDB dùng để huấn luyện/đánh giá

Toàn bộ dữ liệu đưa về định dạng **LMDB** theo layout của parseq (nhánh 05). Đã sửa bug quan trọng ở nhánh `16-fix-review` (16.1): quản lý transaction thủ công, commit đúng batch cuối + ghi `num-samples` (trước đây bị lỗi khi >=1000 mẫu).

LMDB = *Lightning Memory-Mapped Database* — cơ sở dữ liệu key-value nhúng, lưu trong 2 file `data.mdb` + `lock.mdb`, truy cập qua memory-mapping nên đọc nhanh và nhiều worker có thể đọc đồng thời.

Bản LMDB dùng để huấn luyện/đánh giá trên Colab, kèm vai trò từng tập:

| Tập | Đường dẫn LMDB | `num-samples` | Tỉ lệ | Vai trò |
|---|---|---|---|---|
| Train | `data/lmdb/train/trademark/` | `51230` | 90% | cập nhật trọng số |
| Val | `data/lmdb/val/` | `2846` | 5% | validation mỗi epoch, chọn checkpoint top-k |
| Test US | `data/lmdb/test/test_us/` | `2847` | 5% | chỉ đánh giá, không train |
| Test VN | `data/lmdb/test/test_vn/` | `2000` | — | chỉ đánh giá domain shift |

> **Phân biệt bản dữ liệu:** mục 1.1–1.2 mô tả bản thử nghiệm (5.000 ảnh rời US, 50 mẫu VN); các LMDB trong bảng trên là **bản huấn luyện đầy đủ** trên Colab (56.923 mẫu US + 2.000 mẫu VN), với ảnh **nhúng trực tiếp trong `data.mdb`**.

- **Train/validation chỉ dùng dữ liệu US, VN chỉ dùng để test** — nhưng **không phải toàn bộ US** được dùng cho train + validation: US chia 90/5/5, 5% (`test_us`) giữ riêng để đo trong cùng miền.
- Chia theo **nhóm `word_mark`** với seed `1111`, `overlap = 0`: không nhãn nào xuất hiện ở hai tập.
- `val` không đóng góp gradient, nhưng ảnh hưởng gián tiếp vì dùng để **chọn checkpoint** tốt nhất.
- `test_vn` không tham gia train/validation nên đo đúng **domain shift US→VN**.
- Các model `*_ft` **không train hoàn toàn từ đầu**: fine-tune từ trọng số PARSeq phát hành (đã học trên dữ liệu bên ngoài), rồi học tiếp trên `train` US với charset tiếng Việt. Chỉ `svtrctc` là train from scratch trên US.
- Trên VN, **coverage đạt 77,8%** (nhãn ≤ 25 ký tự và mọi ký tự thuộc charset); các mẫu ngoài phạm vi vẫn nằm trong `n = 2.000` và bị tính là sai, nên accuracy VN còn bị phạt bởi giới hạn của mô hình.
- `scripts/06_eval.sh` chạy cả `--subset test_us` và `--subset test_vn`; bảng kết quả tổng hợp ở `reports/final_summary.md`.

### 1.4 Đề xuất thí nghiệm: trộn dữ liệu VN vào train

> **Trạng thái (02/12/2026).** Mục này giữ nguyên **đề xuất ban đầu**. Ban đầu nhánh `19-train-vn` có biến thể không rò rỉ (crawl pool VN riêng, giữ `test_vn` 2.000). Tuy nhiên người chạy đã **chốt thiết kế 1b**: tách `test_vn` 2.000 thành **1000 train / 500 val VN / 500 test VN** (seed 1111, stratified), không crawl. Dữ liệu 1b đã được chuẩn bị (`data/lmdb_vn/train/vn`, `val/vn`, `train/mix`, `data/lmdb/test/test_vn` = 500; backup gốc `test_vn_full2000_backup`, split CSV `processed/split_vn_*_1b.csv`). Kết quả E2 theo 1b phải báo riêng (in-domain 500 mẫu), không so trực tiếp với Bảng 1b zero-shot 2.000.

**Bản chất (đề xuất ban đầu):** lấy 1.000 mẫu `test_vn` gộp vào tập train (51.230 mẫu US), chỉ đánh giá trên 1.000 mẫu VN còn lại. Cách này chuyển bài toán từ **zero-shot domain shift US→VN** sang **supervised in-domain VN**, nên kết quả mới **không so trực tiếp** với bảng US→VN hiện tại (mục 2.4–2.5) mà phải báo thành một bảng riêng.

**Vì sao hiệu quả:** 2.000 nhãn VN có **558 nhãn có dấu** (27,9%), **1.231 nhãn có khoảng trắng**, **1.228 nhãn viết hoa toàn bộ** — những tín hiệu gần như không có trong 51.230 mẫu US (USPTO hầu như viết HOA, ít dấu). 1.000 mẫu VN dạy trực tiếp chữ có dấu, hoa/thường và độ dài, nên accuracy VN in-domain được kỳ vọng tăng mạnh so với mức zero-shot của `parseq_ft` (41,05% bỏ hoa/thường; 27,60% strict).

Để kiểm chứng định lượng thay vì chỉ suy luận từ phân bố, nên có một notebook EDA + phân tích lỗi so sánh US↔VN (độ dài, dấu, hoa/thường, độ phủ charset, ảnh) và tách lỗi theo nhóm. **Đây là loại notebook đáng làm nhất trong đồ án, vì nó biến câu “vì sao hiệu quả” từ suy luận từ phân bố thành bằng chứng định lượng + cơ chế lỗi.**

**Rủi ro và ràng buộc:**

- **Tỉ lệ rất nhỏ:** 1.000/51.230 ≈ 1,95%. Nếu vẫn giữ `max_label_length = 25` thì chỉ khoảng **778 mẫu** dùng được (425/2.000 nhãn dài hơn 25 ký tự; coverage 77,8%), tức ~1,5% tập train → tín hiệu VN dễ bị “chìm”. Nên **oversample VN 3–5 lần** hoặc **fine-tune 2 giai đoạn** (US → VN) thay vì trộn thuần.
- **Nhãn VN chưa duyệt tay:** `rs-MK` là nhãn chữ đã đăng ký, không chắc trùng chữ hiển thị trên ảnh. 1.000 nhãn nhiễu đưa vào train có thể làm model học sai; nên duyệt bằng `vn_review.py` và báo `label_noise_rate`.
- **Rò rỉ gần:** 2.000 nhãn hiện **unique cả khi bỏ dấu và bỏ hoa/thường** (kiểm tra trên CSV eval), nên chia 1.000/1.000 không rò rỉ nhãn. Vẫn nên chia theo nhóm `applicant` + tiền tố nhãn để tránh biến thể cùng thương hiệu.
- **Chọn checkpoint:** `val` US không đại diện cho VN, nên checkpoint tốt nhất cho US chưa chắc tốt cho VN. Nên tách một phần VN làm validation (ví dụ 1.000 train / 500 val VN / 500 test) hoặc dùng 2-fold chéo.
- **Test bị dùng lại:** 1.000 mẫu test chỉ nên chấm một lần cho mỗi cấu hình; tune nhiều lần trên cùng bộ là tự làm nhiễu kết quả.
- **Quên miền US:** fine-tune chỉ trên VN dễ làm tụt US; phải báo cả `test_us` lẫn `test_vn`.

**Thiết kế nên chạy (3 nhánh, cùng ngân sách):**

| Nhánh đề xuất | Git / trạng thái | Train | Validation | Test | Trả lời câu hỏi | Cấu hình / lệnh chạy |
|---|---|---|---|---|---|---|
| A (hiện tại) | Kết quả baseline đã có trên nhánh báo cáo (không phải nhánh thí nghiệm mới) | 51.230 US | 2.846 US | 2.847 US + 2.000 VN | zero-shot domain shift | `crnn_ft/trba_ft/parseq_ft/svtrctc` với `configs/hydra/tm_*_ft.yaml` (hoặc `tm_svtrctc.yaml`), train bằng `scripts/05_train.sh`/`09_full_pipeline_cpu.sh`, chấm bằng `scripts/06_eval.sh`. Baseline from-scratch E1 nằm ở nhánh `18-baseline-scratch`: `bash scripts/10_train_scratch_50ep.sh --data-root ... --lmdb ... --epochs 50 --batch-size 64 --num-workers 2`. |
| B (trộn VN) | Đề xuất gốc trong bảng này. Nhánh `19-train-vn` có code cho biến thể pool VN crawl riêng (giữ test 2.000), nhưng **lượt chạy thực tế E2 dùng thiết kế 1b**, xong ngày 03/12/2026 (run `2026-12-03_12-00-03`); kết quả ở bảng supervised in-domain VN bên dưới. | 51.230 US + 1.000 VN (1b, VN×2) | 2.846 US + 500 VN (val 1b) | 2.847 US + 500 VN (test 1b) | trộn có cải thiện VN không, US có tụt không | Biến thể 19-train-vn/E2: dựng `lmdb_vn` theo `docs/p3_train_vn.md`, rồi `bash scripts/11_train_crnn_mix.sh --data-root data --epochs 50 --batch-size 64 --num-workers 2` (CRNN mix, `tm_crnn` + `data.root_dir=lmdb_vn data.train_dir=mix`). Hoặc PARSeq mix: `configs/hydra/tm_parseq_mix.yaml` (`model=parseq_mix`). Lượt chạy E2 thực tế: **30 epoch**, `lmdb_vn/train/mix` = US + VN×2 dựng từ dữ liệu 1b. |
| C (fine-tune 2 giai đoạn) | Có nhánh/code: `20-finetune-vn` (`scripts/12_finetune_vn.sh`, `docs/p4_finetune_vn.md`). **Đã chạy xong** trên máy admin3t, 17:56–18:43 ngày 03/12/2026 (run `parseq_ft_vn_c/2026-12-03_17-56-38`); kết quả ở bảng supervised in-domain VN bên dưới. | 51.230 US → fine-tune 1.000 VN (1b) | chỉ 500 VN (val 1b) | 2.847 US + 500 VN (test 1b) | adaptation 2 giai đoạn có tốt hơn trộn không | PARSeq có pretrained. Giai đoạn 1 = `parseq_ft` run `2026-11-05_20-59-08` (`last.ckpt`), đúng checkpoint PARSeq-FT của báo cáo. Giai đoạn 2 fine-tune 30 epoch trên 1.000 VN 1b, chọn checkpoint theo val VN; lr 1,4e-4 (giả định chưa dò, PARSeq nhân batch/256). Cùng bộ test 1b với B. |

- Chia 2.000 mẫu VN **stratified** theo có dấu / không dấu, dài ≤25 / >25, viết hoa toàn bộ / hỗn hợp để hai nửa cùng phân bố.
- **Nhánh 19** có sẵn biến thể pool crawl VN riêng (giữ test 2.000 mẫu), nhưng **lượt chạy thực tế của B/E2 dùng thiết kế 1b** (tách `test_vn` 2.000, không crawl), nên B và C chấm trên cùng 500 mẫu test VN. **Nhánh C** có code trên `20-finetune-vn` và đã chạy theo thiết kế 1b (500 test VN in-domain); kết quả ở bảng dưới.
- Cách tiết kiệm dữ liệu nhất là **2-fold chéo** trên 2.000 mẫu VN (train 1.000 → test 1.000, rồi đảo lại), lấy trung bình: vừa dùng hết dữ liệu vừa giữ test sạch.
- **Chính sách độ dài:** hoặc nâng `max_label_length` lên 32 (trần thời gian CTC của đầu vào 32×128 là 32 bước) và áp dụng cùng chính sách cho train lẫn test; hoặc loại nhãn >25 khỏi cả hai và báo coverage — không để test phạt oan những mẫu train không học được.
- Báo **hai bảng riêng**: “zero-shot US→VN” (bảng cũ) và “supervised in-domain VN” (thí nghiệm mới). Với test 1b **500 mẫu**, khoảng tin cậy 95% xấp xỉ **±4,4 điểm %** ở tỷ lệ ~50% (nhỏ hơn ở tỷ lệ rất cao/thấp); chênh A/B/C nhỏ hơn biên này chưa kết luận được.

**Bảng supervised in-domain VN (A/B/C, thiết kế 1b — cùng bộ test 500 VN):**

| Nhánh | Kiến trúc / khởi tạo | Train VN | Val | Test US (2.847): exact / char | Test VN 1b (500): bỏ hoa/thường (strict) / char | Ghi chú |
|---|---|---|---|---|---|---|
| A / E1 | CRNN từ đầu | 0 (US-only) | 2.846 US | 80,96% / 89,16% | 28,60% (19,40%) / 24,27% (zero-shot, cùng 500 mẫu 1b) | Tham khảo zero-shot trên split 1b; **không phải supervised VN**. |
| B / E2 | CRNN từ đầu | 1.000 VN trộn US (VN×2, hiệu dụng 788 sau lọc >25) | 2.846 US + 500 VN | 74,53% / 85,64% | 25,00% (17,80%) / 18,37% | `19-train-vn`, 30 epoch, chọn theo val trộn US+VN (val tốt nhất 74,14% @ epoch 30); run `2026-12-03_12-00-03`, số lấy từ khối “Kết quả thực E1/E2” bên dưới. |
| Mốc của C: `parseq_ft` gốc | PARSeq pretrained, chưa thấy VN (giai đoạn 1) | 0 (US-only) | 2.846 US | 88,69% / 94,18% | 40,80% (26,60%) / 34,85% (zero-shot, cùng 500 mẫu 1b) | US: `reports/parseq_ft_us.summary.json`. VN: chấm trực tiếp trên LMDB test 1b ngày 04/12/2026 (`reports/parseq_ft_vn500.summary.json`); khớp với số lọc từ lượt chấm 2.000 mẫu `reports/parseq_ft_vn.csv` (500/500 mẫu cùng kết quả đúng/sai). |
| **C** (best, epoch 9) | PARSeq pretrained (`baudm/parseq` → `parseq_ft`) | 1.000 VN, fine-tune 2 giai đoạn | chỉ 500 VN | **84,44%** / 93,27% | **39,20%** (26,40%) / 34,83% | **Kết quả chính.** `20-finetune-vn`, giai đoạn 1 = `parseq_ft` `2026-11-05_20-59-08/last.ckpt`; giai đoạn 2 30 epoch; checkpoint chọn theo val VN (37,56% @ epoch 9, `pick_ckpt.json`). |
| C (last, epoch 23) | như trên | như trên | như trên | 82,44% / 93,03% | 39,00% (27,20%) / 35,64% | Đối chiếu: `last.ckpt`, tức lần cuối val còn lọt top-3 (epoch 23 trong 0–29). Không phải epoch cuối, cũng không phải trọng số trung bình SWA. Sửa 11/12/2026: bản trước ghi "epoch 29, sau SWA". |
| C2a (epoch 9) | như C | 1.000 VN, nhãn viết HOA (giữ dấu) | chỉ 500 VN, nhãn viết HOA | 88,72% / 94,08% | 40,60% (26,80%) / 35,39% | 11/12/2026, `--upper-labels`, 30 epoch; run `parseq_ft_vn_c_hoa/2026-12-11_10-27-23`. `last.ckpt` trùng best. Xem "Thí nghiệm C2" bên dưới. |
| **C2b** (best, epoch 8) | như C | như C2a, trộn thêm 788 mẫu US train | như C2a | **88,90%** / 93,98% | **41,40%** (27,60%) / 35,22% | 11/12/2026, `--upper-labels --us-mix 788 --epochs 60`; run `parseq_ft_vn_c_hoa_us788/2026-12-11_11-20-19`. |
| C2b (last, epoch 12) | như trên | như trên | như trên | 88,90% / 94,06% | 41,20% (27,00%) / 35,70% | `last.ckpt` = lần cuối val lọt top-3, không phải epoch 59. |
| H3 (best = last, epoch 28) | như C | như C2a, nhưng batch 16 | như C2a | 88,65% / 94,08% | 40,40% (26,60%) / 35,52% | 12/12/2026, nhánh `exp/huong3-vn-upper`, 30 epoch; run `parseq_ft_vn_upper/2026-12-11_00-05-04`. Chấm trên bản test có nhãn viết HOA; strict và char ở cột này tính lại trên nhãn gốc ngày 14/12/2026. Xem mục 2.7. |

- Test US: exact bỏ hoa/thường trùng strict, vì nhãn USPTO luôn viết HOA. `char` là char-accuracy, vẫn phân biệt hoa/thường.
- Epoch của C, C2 và H3 ghi theo tên file checkpoint, đếm từ 0 (C chạy epoch 0–29, C2b chạy epoch 0–59).
- H4 (thêm logo US) và H5 (thêm dữ liệu IP Vietnam) chưa được chấm trên test VN 500 nên chưa có dòng trong bảng này; kết quả hiện có ở mục 2.7.
- Số bỏ hoa/thường của A/E1 và của mốc C trên 500 mẫu lấy bằng cách lọc lượt chấm 2.000 mẫu theo `serial_number` của test 1b (`reports/error_analysis/crnn_e1_vn.csv`, `reports/parseq_ft_vn500.summary.json`).

**Kết quả nhánh C và so sánh (03–04/12/2026; đổi sang thước đo bỏ hoa/thường 11/12/2026):**

- **C không cải thiện VN so với mốc của chính nó.** Trên cùng 500 mẫu, bỏ hoa/thường: `parseq_ft` gốc 40,80% → C best 39,20% (−1,60 điểm), C last 39,00% (−1,80 điểm).
  - So từng mẫu: C best đúng thêm 7 mẫu nhưng sai thêm 15; C last đúng thêm 10, sai thêm 19. Kiểm định dấu hai phía cho p ≈ 0,13 và 0,14, tức chưa đủ để nói C làm VN tệ đi.
  - Ở mức strict: 26,60% → 26,40% (best, đúng thêm 4, sai thêm 5) / 27,20% (last, đúng thêm 7, sai thêm 4).
  - Mọi mức chênh đều nằm trong biên CI 95% khoảng ±4,3 điểm % (ở mức khoảng 40%, n = 500).
- **C làm tụt US:** 88,69% → 84,44% (best, −4,25 điểm) và 82,44% (last, −6,25 điểm), vượt biên CI 95% khoảng ±1,3 điểm % của 2.847 mẫu, tức có hiện tượng quên miền US.
- **Val VN của C gần như phẳng** (`val_accuracy` của parseq là mức strict): 36,04% sau epoch đầu, cao nhất 37,56% (epoch 9), cuối 36,55%; cả quãng chỉ khoảng 6 mẫu trên 394 mẫu val dùng được. `val_loss` vẫn giảm đều 4,52 → 3,19. *Nhận định chưa kiểm chứng:* `lr` 1,4e-4 (hiệu dụng 3,5e-5 sau khi nhân batch/256) với 390 bước có thể quá nhỏ để đổi được dự đoán exact.
- **B cũng chưa cải thiện VN so với A trên cùng 500 mẫu:** bỏ hoa/thường 28,60% → 25,00% (−3,60 điểm; strict 19,40% → 17,80%). So từng mẫu (bỏ hoa/thường), E2 đúng thêm 9 nhưng sai thêm 27 (kiểm định dấu p ≈ 0,004), tức E2 kém E1 thật trên VN. Nhưng E2 train **30 epoch**, còn E1 **50 epoch**; vì vậy mức tụt US của B (−6,43 điểm) và mức tụt VN có thể do ít epoch hơn, **không quy hết cho việc trộn VN** được.
- **Tổng hợp:** với 1.000 VN (788 mẫu dùng được), cả trộn (B) lẫn fine-tune 2 giai đoạn (C) đều **chưa vượt mốc zero-shot cùng kiến trúc**, và cả hai đều tụt US. Kỳ vọng “accuracy VN in-domain tăng mạnh” ở đầu mục này **chưa được xác nhận** ở quy mô và cấu hình hiện tại. C2 (nhãn VN viết HOA, 11/12/2026) bỏ được mức tụt US nhưng VN cũng chỉ ngang mốc; xem ngay bên dưới.
- **Trần chung của test VN 500 là 77,8%:** 107 nhãn dài hơn 25 ký tự và 22 nhãn có ký tự ngoài charset luôn bị tính sai ở mọi nhánh. Trên 389 mẫu chấm được, bỏ hoa/thường: mốc `parseq_ft` 52,44%, C best 50,39%, C last 50,13% (strict: 34,19% / 33,93% / 34,96%). Bỏ thêm dấu: 58,35% / 56,30% / 56,04%.

**Thí nghiệm C2: nhãn VN viết HOA (11/12/2026):**

- **Mục đích:** kiểm tra nhận định rằng C quên US vì mâu thuẫn quy ước nhãn (nhãn USPTO luôn viết HOA, còn nhãn VN giữ hoa/thường), và xem thêm bước cập nhật có giúp VN không.
- **Cách làm:** code ở nhánh `20-finetune-vn` (`scripts/12_finetune_vn.sh`; mục C2 trong `docs/p4_finetune_vn.md`).
  - Nhãn VN của train và val được viết HOA, giữ dấu: 386/1.000 nhãn train và 193/500 nhãn val bị đổi; sau khi bỏ nhãn dài hơn 25 ký tự còn 788 và 394 mẫu dùng được như C. Test giữ nhãn gốc, chấm như C.
  - Các tham số khác giữ như C: batch 64, lr 1,4e-4, chọn checkpoint theo val VN.
  - C2a: chỉ viết HOA nhãn, 30 epoch (390 bước), 53 phút CPU kể cả chấm test.
  - C2b: viết HOA nhãn, trộn thêm 788 mẫu US train lấy ngẫu nhiên (seed 1111), 60 epoch (1.500 bước), 2 giờ 46 phút CPU kể cả chấm test. Val vẫn chỉ có VN.
- **So từng mẫu** (bỏ hoa/thường, kiểm định dấu hai phía; trên US hai mức trùng nhau):

| So sánh | Test VN 500: đúng thêm / sai thêm | Test US 2.847: đúng thêm / sai thêm |
|---|---|---|
| C2a so với mốc `parseq_ft` | 6 / 7 (p = 1,0) | 21 / 20 (p = 1,0) |
| C2b best so với mốc `parseq_ft` | 7 / 4 (p ≈ 0,55); strict 5 / 0 (p ≈ 0,06) | 19 / 13 (p ≈ 0,38) |
| C2a so với C best | 10 / 3 (p ≈ 0,09) | 136 / 14 (p < 0,001) |
| C2b best so với C best | 15 / 4 (p ≈ 0,02) | 141 / 14 (p < 0,001) |
| C2b best so với C2a | 6 / 2 (p ≈ 0,29) | 11 / 6 (p ≈ 0,33) |

- **Theo nhóm nhãn trên test VN 500** (bỏ hoa/thường; thứ tự mốc / C best / C2a / C2b best):
  - nhãn HOA không dấu (218 mẫu): 61,0% / 60,6% / 61,5% / 63,3%;
  - nhãn có chữ thường (104 mẫu): 68,3% / 61,5% / 66,3% / 66,3%;
  - nhãn có dấu (67 mẫu): 0% ở cả bốn; nếu bỏ cả dấu thì 34,3% / 31,3% / 26,9% / 26,9%.
- **Trên 389 mẫu chấm được:** C2a 52,19%, C2b best 53,21% (strict 34,45% / 35,48%), so với mốc 52,44% (34,19%).
- **Val VN:** C2a 50,8% ở epoch đầu, cao nhất 52,5% (epoch 9), cuối 52,0%. C2b 50,8%, cao nhất 53,0% (epoch 8), rồi đứng ở 51–53% suốt 60 epoch. Val của C2 chấm trên nhãn đã viết HOA nên **không so trực tiếp** với val 37,56% của C.
- **Nhận định** (mỗi cấu hình chạy một lần, chưa lặp seed):
  - C2 chỉ khác C ở cách viết nhãn VN, và C2 giữ được US (88,72–88,90% so với 84,44% của C). Vậy mức tụt US của C nhiều khả năng do mâu thuẫn quy ước nhãn, không phải do fine-tune trên VN nói chung.
  - C2 đưa VN về ngang mốc nhưng không vượt: +0,60 điểm (C2b best) nằm trong biên CI 95% khoảng ±4,3 điểm. So với C best, C2b đúng thêm 15, sai thêm 4 (p ≈ 0,02), nhưng đây là một trong khoảng mười cặp đã so, nên chỉ coi là tín hiệu.
  - Thêm bước (390 → 1.500) và trộn US không làm val tăng. Hai nhóm chưa mẫu nào đúng là nhãn dài hơn 25 ký tự (107 mẫu) và nhãn có dấu (67 mẫu), cộng lại 34,8% test. Muốn tăng tiếp phải giải quyết hai nhóm này (thêm dữ liệu có dấu, chính sách độ dài), không phải thêm epoch.
  - H3 (12/12/2026, mục 2.7) lặp lại C2a với batch 16 thay vì 64: VN 500 đạt 40,40%, so với C2a đúng thêm 2, sai thêm 3; US 88,65%. Đổi batch không làm thay đổi kết quả.

**Ghi chú bắt buộc khi so sánh A/B/C:**

- **Khác kiến trúc/khởi tạo:** C dùng PARSeq pretrained; A/B dùng CRNN từ đầu. Chênh C so với B gồm cả kiến trúc, pretrained, và cách dùng dữ liệu VN — **không tách riêng** được nếu không chạy thêm biến thể cùng kiến trúc.
- **Ngân sách tiếp xúc VN khác nhau:** ở C mỗi mẫu VN được thấy **30 lần** (30 epoch). Ở B/E2 (1b hiện tại) mỗi mẫu VN được thấy **60 lần** (30 epoch × VN×2); thiết kế B gốc 50 epoch × VN×2 sẽ là 100 lần — cần ghi đúng theo run thực tế khi điền.
- **`lr` 1,4e-4 của C là giả định chưa dò** (1/5 lr giai đoạn 1, PARSeq nhân batch/256); chưa có sweep.
- **Nhãn VN chưa duyệt tay: mọi số liệu VN đều chịu rủi ro nhãn nhiễu.** Ở thiết kế 1b, nhãn nhiễu có thể nằm ở cả 1.000 mẫu train, 500 mẫu val (dùng để chọn checkpoint của C) và 500 mẫu test.
- **Khác ngân sách epoch giữa A và B:** E1 50 epoch, E2 30 epoch; so A với B lẫn cả tác động của số epoch.
- **Mốc của C đã chấm trực tiếp (04/12/2026):** `PYTHONPATH=src:third_party/parseq python -m trademark_ocr.evaluate --ckpt data/runs/parseq_ft/2026-11-05_20-59-08/checkpoints/last.ckpt --subset test_vn --data-root <thư mục có lmdb/test/test_vn 500 mẫu> --out reports/parseq_ft_vn500.csv --device cpu --batch-size 16 --num-workers 0` cho acc 26,60% strict (40,80% bỏ hoa/thường), char 34,85%, coverage 77,8%, trùng số lọc từ lượt chấm 2.000 mẫu. Có 24 mẫu khác chuỗi dự đoán giữa hai lượt, nhưng cả 24 đều sai ở cả hai lượt, có độ tin cậy rất thấp (trung bình 0,027), và tổng số lỗi ký tự bằng nhau; nguyên nhân chưa kiểm chứng.
- **Test 500 mẫu:** 95% CI khoảng ±4,0–4,4 điểm % ở các mức 30–50%; không so số test 500 với bảng zero-shot 2.000 mẫu.
- **Không chia lại VN, không ghi đè `test_vn`, không push nhánh `backup-*`.**

> **Điều kiện dữ liệu (cập nhật 1b, 02/12/2026):** bộ VN 2.000 gốc đã có trên máy; sau khi chốt 1b đã được tách thành 1000 train / 500 val VN / 500 test VN. `data/lmdb/test/test_vn` hiện là **500 mẫu** (holdout 1b), bản gốc 2.000 backup tại `data/lmdb/test/test_vn_full2000_backup`. `lmdb_vn/train/vn`, `lmdb_vn/val/vn`, `lmdb_vn/train/mix` (US+VN×2), và `lmdb_vn/val/us` đã dựng xong. US train/val/test vẫn nguyên. Thư mục `data/` bị `.gitignore`.

<!-- E1E2-RESULTS:START -->
#### Kết quả thực E1/E2 (cập nhật tự động từ checkpoint)

| Thí nghiệm | Dữ liệu train | Epoch | val tốt nhất | Test US (2.847): exact / char | Test VN: bỏ hoa/thường (strict) / char | Run |
|---|---|---|---|---|---|---|
| **E1** — CRNN from-scratch | 51.230 US | 50 | **82,33% (epoch 50)** | **80,96%** / 89,16% | **29,25%** (20,00%) / 24,42% (zero-shot, n=2000, coverage 77,80%) | `2026-12-02_01-41-04` |
| **E2** — CRNN mix US+VN (1b) | 51.230 US + 1.000 VN (788 sau lọc >25 ký tự) | 30 | **74,14% (epoch 30)** | **74,53%** / 85,64% | **25,00%** (17,80%) / 18,37% (in-domain, n=500, coverage 77,80%) | `2026-12-03_12-00-03` |

- E1 chấm trên **2.000 mẫu VN gốc** (zero-shot, so được với Bảng 1b). E2 chấm trên **500 mẫu VN in-domain** (holdout của thiết kế 1b), không so trực tiếp với cột zero-shot 2.000.
- `char` = char-accuracy = `max(0, 1 − CER)`, phân biệt hoa/thường. Cột Test VN ghi accuracy exact bỏ hoa/thường (thước đo chính, sửa tay 11/12/2026 từ `accuracy_nocase` của `eval_best_*.summary.json`), strict trong ngoặc; trên US hai mức trùng nhau.
- Nguồn: `eval_best_*.summary.json` trong thư mục run; checkpoint được chọn theo `val_accuracy` cao nhất.
- E2 dùng chung siêu tham số với E1; val của E2 trộn **2.846 US + 500 VN** (VN hiệu dụng 394/500 sau lọc >25 ký tự), nên `val_accuracy` chủ yếu phản ánh tập US; VN in-domain được chấm riêng ở cột Test VN.
- **Xu hướng E1** — đỉnh **82,33%**; 10 lần đo cuối 80,71%–82,33%, trung bình 81,56% → đỉnh rơi vào lần đo cuối — đúng hành vi SWA: PL chuyển trọng số trung bình và chạy thêm epoch cập nhật BatchNorm ở cuối train.
- **E1 — checkpoint được chọn:** `epoch=50` là **model sau SWA**: PL lấy trung bình trọng số các epoch cuối rồi chạy thêm một epoch cập nhật BatchNorm, nên val cuối (82,33%) cao hơn đỉnh trước SWA (82,26% @ epoch 34). Đây đúng là ý nghĩa “val (sau SWA)” đã giải thích ở §2.4.
- **Xu hướng E2** — đỉnh **74,14%**; 10 lần đo cuối 72,81%–74,14%, trung bình 73,48% → đỉnh rơi vào lần đo cuối — đúng hành vi SWA: PL chuyển trọng số trung bình và chạy thêm epoch cập nhật BatchNorm ở cuối train.
- **Cùng 500 mẫu VN in-domain:** E1 zero-shot 28,60% → E2 25,00% (−3,60 điểm, bỏ hoa/thường); strict 19,40% → 17,80% (−1,60 điểm); char 24,27% → 18,37% (−5,90 điểm).
- **Test US:** E1 80,96% → E2 74,53% (-6,43 điểm exact); char 89,16% → 85,64% (-3,52 điểm) — thêm VN đổi chất lượng US thế nào.
<!-- E1E2-RESULTS:END -->

## 2. Quá trình huấn luyện

### 2.1 Mô hình sử dụng

Repo tích hợp với **[baudm/parseq](https://github.com/baudm/parseq)** (clone vào `third_party/parseq`, không fork, không sửa). Trên nhánh `16-fix-review` có **7 cấu hình huấn luyện** trên cùng một LMDB: **4 mô hình train từ đầu** và **3 biến thể fine-tune**.

| # | Cấu hình | Config (trong `configs/hydra/`) | Kiến trúc / loss | Khởi tạo | Ghi chú |
|---|---|---|---|---|---|
| 1 | **CRNN** | `tm_crnn.yaml` | CNN 7 lớp conv kiểu VGG (không residual) + BiLSTM + CTC | Từ đầu | Dùng `strhub.models.crnn` của parseq. Sửa 22/12/2026: bản trước ghi nhầm "ResNet"; ResNet là khung của TRBA |
| 2 | **TRBA** | `tm_trba.yaml` | TPS + ResNet + BiLSTM + Attention | Từ đầu | Dùng `strhub.models.trba` của parseq |
| 3 | **PARSeq** | `tm_parseq.yaml` | Transformer encoder-decoder (Permuted Autoregressive Sequence) | Từ đầu | Dùng `strhub.models.parseq` của parseq |
| 4 | **SVTR-CTC** | `tm_svtrctc.yaml` | SVTR-Lite + CTC; 32 cột thời gian (sửa ở 16.2) | Từ đầu | **Tự viết** trong `src/trademark_ocr/svtr_ctc.py`; không có pretrained trong parseq; checkpoint cũ **không tương thích** |
| 5 | **CRNN-FT** | `tm_crnn_ft.yaml` | CRNN + CTC | Pretrained `crnn` của parseq | Run riêng, `init_from: crnn` |
| 6 | **TRBA-FT** | `tm_trba_ft.yaml` | TRBA | Pretrained `trba` của parseq | Run riêng, `init_from: trba` |
| 7 | **PARSeq-FT** | `tm_parseq_ft.yaml` | PARSeq | Pretrained `parseq` của parseq | Run riêng, `init_from: parseq` |

**Điểm chung:** cả 7 cấu hình dùng chung `data/lmdb/train/trademark`, cùng charset 217 ký tự và cùng đầu ra `word_mark`. Trong đó:  
- **CTC (Connectionist Temporal Classification)** — không phải một mô hình riêng mà là **hàm loss + cách giải mã** cho bài toán chuỗi: căn chuỗi đặc trưng ảnh với chuỗi nhãn mà không cần căn chỉnh từng ký tự, dùng token `blank` rồi gộp các bước lặp khi decode. Trong đồ án, CTC là **nhánh baseline/đối chứng**: **CRNN + CTC** (baseline cổ điển) và **SVTR-CTC** (Transformer + CTC, hiện đại hơn). Đầu ra 218 logits = 217 ký tự + `blank`.
- **TRBA (TPS + ResNet + BiLSTM + Attention)** — mô hình **attention-based** đại diện cho hướng decoder tự hồi quy: TPS hiệu chỉnh biến dạng ảnh, ResNet + BiLSTM trích đặc trưng, decoder attention sinh ký tự lần lượt và dùng `EOS` để dừng. Vai trò: **so sánh trực tiếp với nhánh CTC**, train từ đầu trên cùng charset và cùng tập dữ liệu.
- **PARSeq (Permuted Autoregressive Sequence)** — mô hình **Transformer encoder-decoder** đại diện SOTA trong 4 mô hình, dùng permutation language modeling để học ngữ cảnh hai chiều khi train. Vai trò kép: (1) **ứng viên được kỳ vọng** cho kết quả tốt nhất; (2) kho trọng số pretrained của `baudm/parseq` cung cấp bản tương ứng từng kiến trúc (`crnn`, `trba`, `parseq`) để khởi tạo `crnn_ft` / `trba_ft` / `parseq_ft` — chỉ nạp các tensor cùng tên và cùng kích thước, bỏ phần head phụ thuộc charset (DESIGN 16.6).
- **CRNN** là baseline tối giản (CNN 7 lớp kiểu VGG + BiLSTM + CTC, `third_party/parseq/strhub/models/crnn/model.py`); **SVTR-CTC** là nhánh CTC hiện đại (Vision Transformer) để kiểm chứng CTC vẫn cạnh tranh khi kiến trúc encoder tốt hơn. Cả 4 mô hình dùng **cùng đầu vào ảnh nhãn hiệu, cùng đầu ra chuỗi `word_mark`, cùng charset 217 ký tự**; khác nhau ở kiến trúc, loss và cách giải mã. Các biến thể `*_ft` không phải kiến trúc mới mà là **cùng mô hình, khởi tạo từ pretrained** để so sánh công bằng giữa "train từ đầu" và "fine-tune".  
- **SVTR-CTC** là kiến trúc tự viết thêm trong `src/trademark_ocr/svtr_ctc.py`, chỉ dùng chung framework train/data của parseq.
- Các biến thể `*_ft` **không phải kiến trúc mới** và là **run riêng**, không nối tiếp checkpoint train-from-scratch: nạp pretrained weights tương ứng (`crnn`/`trba`/`parseq` phát hành kèm repo parseq; bộ dữ liệu huấn luyện của các trọng số này chưa đối chiếu với tài liệu gốc nên không nêu tên ở đây), bỏ head phụ thuộc charset rồi fine-tune trên dữ liệu nhãn hiệu.

**Bảng ký tự:** Tiếng Việt Unicode NFC, cấu hình tại `configs/hydra/charset/charset_vi.yaml` (bản text `configs/charset_vi.txt`), sinh bằng `src/trademark_ocr/charset.py`. Đã đảm bảo `charset_test == charset_train` và xử lý đúng 2 bẫy parseq: `normalize_unicode: false`, `remove_whitespace: false`. *(Sửa 25/12/2026: bản trước ghi nhầm đường dẫn `configs/charset/charset_vi.yaml`.)*

#### Kiến trúc chi tiết: bảng ký tự, các lớp, hình dạng đầu ra (kiểm 22/12/2026, bổ sung 25/12/2026)

> Phần này trả lời ý "nghiên cứu về vocab, xem output layer (số chiều…)" ở buổi checkpoint 2.
>
> **Nguồn:** mã `third_party/parseq/strhub/models/{crnn,trba,parseq}/` và `src/trademark_ocr/svtr_ctc.py`. Nạp checkpoint thật của `crnn_ft` (`2026-11-07_20-44-52`), `trba_ft` (`2026-11-05_08-28-47`), `parseq_ft` (`2026-11-05_20-59-08`), `svtrctc` (`2026-11-06_04-21-57`) trên CPU rồi chạy một ảnh giả toàn số 0 để đọc hình dạng đầu ra. Không train, không chấm. Các số đếm trên nhãn chỉ là số đếm, không in nhãn.

**Bảng ký tự (vocab): 217 ký tự, Unicode NFC**

| Nhóm | Số ký tự | Gồm |
|---|---:|---|
| Chữ số | 10 | 0–9 |
| Chữ Latin | 52 | a–z, A–Z (cả f, j, w, z, tuy không thuộc bảng chữ cái tiếng Việt) |
| Chữ Việt ngoài Latin | 134 | 67 thường + 67 hoa. 67 = đ (1) + 6 nguyên âm có dấu phụ, thanh ngang (ă â ê ô ơ ư) + 12 nguyên âm × 5 thanh (sắc, huyền, hỏi, ngã, nặng) = 60 |
| Dấu câu, ký hiệu, khoảng trắng | 21 | khoảng trắng và `. , - ' ’ & / ( ) ! + * @ # % : ; = ? _` |

- **Vì sao 134 chứ không phải 58:** bảng chữ cái tiếng Việt có 29 chữ = 22 chữ Latin (đã nằm trong nhóm 52) + 7 chữ riêng (ă â đ ê ô ơ ư; × 2 hoa/thường = 14). 120 ký tự còn lại là nguyên âm **mang thanh**: 12 nguyên âm (a ă â e ê i o ô ơ u ư y) × 5 thanh × 2. Ở dạng NFC mỗi tổ hợp "nguyên âm + thanh" là một mã Unicode riêng (ví dụ "ế"), nên là **một lớp đầu ra riêng**.
- Thanh **không** phải token riêng: thanh ngang là chữ không dấu, 5 thanh còn lại ghép sẵn vào nguyên âm. Con số 21 là dấu câu và ký hiệu, không phải dấu thanh.
- *Phương án khác, chưa thử:* tách NFD, để dấu thanh và dấu phụ thành token riêng (5 dấu thanh + 3 dấu phụ: trăng, mũ, móc; đ không tách). Bảng còn khoảng 93 ký tự và mỗi dấu thanh được học chung trên mọi nguyên âm. Đánh đổi: nhãn dài thêm (một chữ có dấu thành 2–3 token) nên nhiều nhãn vượt 25 hơn; và train US vẫn gần như không có dấu, nên tự nó không giải quyết được zero-shot.

**Token đặc biệt và số lớp đầu ra:**

| Kiểu | Mô hình | Số token | Token đặc biệt (chỉ số) | Số lớp đầu ra |
|---|---|---:|---|---:|
| CTC | CRNN, SVTR-CTC, K | 218 | `blank` = 0 | 218 |
| Decoder dừng bằng EOS | PARSeq | 220 | `EOS` = 0, `BOS` = 218, `PAD` = 219 | 218 (không dự đoán BOS/PAD) |
| Decoder dừng bằng EOS | TRBA | 220 | như PARSeq | 220 (có logit BOS/PAD nhưng không bao giờ là đích) |

**Các lớp và hình dạng đầu ra.** Đầu vào chung: ảnh RGB resize thẳng về 32×128 (không giữ tỉ lệ, bicubic), chuẩn hoá về [−1, 1]; giới hạn nhãn 25 ký tự.

| | CRNN | SVTR-CTC (tự viết) | TRBA | PARSeq |
|---|---|---|---|---|
| Phần đọc ảnh | 7 conv kiểu VGG, không residual → 512×1×33 | 2 conv stride 2 → 192×8×32; 4 khối trộn cục bộ + attention; giảm chiều cao → 192×4×32 | TPS 20 điểm; ResNet [1,2,5,3] → 512×1×33 | ViT, mảnh 4×8 px → 128 token × 384; 12 lớp, 6 head |
| Phần chuỗi / giải mã | 2 BiLSTM 256 | trung bình theo chiều cao → 32 cột | 2 BiLSTM 256; decoder attention (LSTMCell) 26 bước | 1 lớp decoder, 12 head, 26 vị trí truy vấn |
| Đầu ra (bước × lớp) | 33 × 218 | 32 × 218 | 26 × 220 | tối đa 26 × 218 |
| Giải mã | gộp lặp, bỏ blank | như CRNN | greedy, dừng ở EOS | tự hồi quy greedy + 1 vòng tinh chỉnh |
| Tham số | 8.424.026 | 2.379.194 | 49.883.236 | 23.927.258 |
| Phần lớn tham số ở | CNN 65,9% | các stage 89,0% | ResNet 88,7% | encoder 89,4% |
| Tỉ lệ tham số phụ thuộc bảng ký tự | 1,33% (lớp ra) | 1,77% (lớp ra) | 0,23% (lớp ra + embedding) | 0,70% (lớp ra + embedding) |

- **K** (mô hình captcha Keras, mục 2.8) khác các model trên: ảnh xám 50×200; Conv 32 → MaxPool → Conv 64 → MaxPool → 50 cột × 768 → Dense 64 → BiLSTM 128 → BiLSTM 64 → Dense 218, loss CTC; đầu ra 50 × 218; 459.674 tham số.
- **Fine-tune (transfer learning) chỉ khởi tạo lại phần phụ thuộc bảng ký tự:** `parseq_ft` nạp 172 tensor pretrained, bỏ 3; `crnn_ft` nạp 44, bỏ 2; `trba_ft` nạp 250, bỏ 3 (DESIGN.md 16.6). Phần bị bỏ chỉ chiếm 0,23–1,77% tham số, còn lại giữ nguyên trọng số pretrained. Các lượt fine-tune tiếp từ `parseq_ft` dùng cùng bảng ký tự nên không phải bỏ tensor nào: T2, W1 và W2 đều ghi trong log "nạp 175 tensor, bỏ 0".
- Không mô hình nào dùng beam search, từ điển hay mô hình ngôn ngữ ngoài. E1 cùng kiến trúc CRNN; C, C2a, C2b cùng kiến trúc PARSeq (đã kiểm hparams).

**Lớp ra được học tới đâu** (đếm trên nhãn train và trên đầu ra của model):

- **Train US** (51.230 nhãn, không nhãn nào dài hơn 25) chỉ dùng **77/217 lớp**. Chữ Việt: 19/134 lớp xuất hiện, 274 lượt, trong 252 nhãn; **115 lớp chưa từng xuất hiện**. Chữ thường: 3 lượt, so với 505.142 lượt chữ hoa.
- **Train VN 1b** (1.000 nhãn, giữ 788 nhãn ≤ 25): 81/134 chữ Việt xuất hiện, 318 lượt; 74 lớp chỉ gặp 1–9 lượt, 53 lớp không gặp lần nào.
- **VN 2.000, zero-shot:** 204/1.556 nhãn trong phạm vi chứa ít nhất một chữ chưa từng có trong train US (xét cả hoa lẫn thường). Cả 5 model `parseq_ft`, `trba_ft`, `crnn_ft`, `svtrctc`, `crnn_e1` đúng **0,0%** ở nhóm này. Ở 1.352 nhãn còn lại, accuracy bỏ hoa/thường: `parseq_ft` 60,7%, `trba_ft` 53,3%, E1 43,3%, `crnn_ft` 42,2%, `svtrctc` 24,3%. Trần zero-shot: 1.352/2.000 = **67,6%**, chưa tính lỗi đọc ảnh.
- **VN 500 (test 1b):** 389 nhãn trong phạm vi, 52 nhãn chứa chữ chưa có trong train US. Sau khi thêm train VN 1b chỉ còn 3 nhãn chứa chữ chưa từng gặp, vậy mà C, C2a, C2b vẫn đúng **0,0%** trên 52 nhãn đó. 386 nhãn còn lại: C 50,8%, C2a 52,6%, C2b 53,6%.
- **Số chữ Việt model phát ra** (đếm ký tự, không xét vị trí):

  | Model | Tập | Chữ Việt trong nhãn | Model phát ra | Trúng |
  |---|---|---:|---:|---:|
  | `parseq_ft` | VN 2.000 | 2.998 | 11 | 2 |
  | `trba_ft` | VN 2.000 | 2.998 | 0 | 0 |
  | `crnn_ft` | VN 2.000 | 2.998 | 2 | 0 |
  | `svtrctc` | VN 2.000 | 2.998 | 0 | 0 |
  | E1 `crnn` | VN 2.000 | 2.998 | 10 | 1 |
  | K | VN 2.000 | 2.998 | 0 | 0 |
  | T2 | VN 2.000 | 2.998 | 88 | 9 |
  | **W1** | VN 2.000 | 2.998 | **1.857** | **508** |
  | C | VN 500 | 701 | 19 | 0 |
  | C2a | VN 500 | 701 | 10 | 0 |
  | C2b | VN 500 | 701 | 8 | 0 (1 nếu bỏ hoa/thường) |

**Nhận định:**

- **Đến 22/12/2026:** gần như toàn bộ lớp ra cho chữ có dấu chưa được học, nên mô hình phát chữ gốc không dấu thay thế. Điều này khớp với việc chấm bỏ dấu tăng lên 36,3% (`parseq_ft`, nhóm 267 nhãn có dấu). Thêm vài trăm nhãn thật (C, C2) chưa đủ.
- **Cập nhật 25/12/2026:** T2 (khoảng 700 mẫu tổng hợp mỗi chữ, 2 epoch, lr đỉnh thật 3,5e-5) vẫn chưa học được lớp mới, ngay cả trên ảnh tổng hợp (held-out 0,7%). W1 (ảnh WIPO thật, 46–8.288 lượt mỗi chữ, lr đỉnh thật 1,75e-4, 3 epoch) thì học được: phát 60/65 loại chữ Việt có trong VN 2.000, đọc trúng 50 loại; nhóm 204 nhãn có chữ chưa học đi từ 0% lên 29,9%. Vậy **kích thước và cấu trúc lớp ra không chặn việc học chữ mới; nút thắt là dữ liệu và lượt train.** Giới hạn: W1 đổi cùng lúc bốn yếu tố so với T2 (mục 2.8), nên chưa biết yếu tố nào quyết định.
- **Giới hạn 25 ký tự gắn vào kiến trúc:** PARSeq có 26 vị trí truy vấn học từ pretrained, TRBA giải mã 26 bước, CTC chỉ có 33 hoặc 32 cột; train US không có nhãn nào dài hơn 25. Nâng giới hạn (đề xuất W3) phải kèm dữ liệu nhãn dài, và đổi kích thước ảnh hoặc số vị trí truy vấn.
- **Đầu vào 32×128 là nút thắt với chữ phụ nhỏ**, không phải cỡ thumbnail WIPO: ảnh VN (trung vị 200×142,5 px) thực ra bị thu nhỏ ít hơn ảnh US (trung vị 600×250 px). T1 (mục 2.8) đã xác nhận: thu ảnh US về cỡ WIPO không làm giảm accuracy.

### 2.2 Cách chạy huấn luyện

Huấn luyện chạy trực tiếp `third_party/parseq/train.py` qua Hydra (`--config-dir configs/hydra --config-name ...`).

Cả 7 cấu hình đọc **train LMDB** tại `data/lmdb/train/trademark` (hoặc `$DATA_ROOT/lmdb/train/trademark`); và đánh giá tại `val`/`test_us`/`test_vn`. Mỗi lần chạy chỉ khác `--config-name`.

**Chuẩn bị môi trường:**

```bash
# Bản LMDB tải trong repo: không đặt DATA_ROOT để dùng mặc định data/lmdb
unset DATA_ROOT
# export DATA_ROOT=/đường/dẫn/trademark_data   # chỉ khi dữ liệu nằm ngoài repo
export PYTHONPATH=$PWD/compat:$PWD/src:$PWD/third_party/parseq
```

**Train từ đầu:**

```bash
# CRNN + CTC
python third_party/parseq/train.py --config-dir configs/hydra --config-name tm_crnn

# TRBA
python third_party/parseq/train.py --config-dir configs/hydra --config-name tm_trba

# PARSeq
python third_party/parseq/train.py --config-dir configs/hydra --config-name tm_parseq

# SVTR-CTC
python third_party/parseq/train.py --config-dir configs/hydra --config-name tm_svtrctc
```

**Fine-tune (khởi tạo từ pretrained tương ứng):**

```bash
# PARSeq-FT — init_from: parseq
python third_party/parseq/train.py --config-dir configs/hydra --config-name tm_parseq_ft

# CRNN-FT — init_from: crnn
python third_party/parseq/train.py --config-dir configs/hydra --config-name tm_crnn_ft

# TRBA-FT — init_from: trba
python third_party/parseq/train.py --config-dir configs/hydra --config-name tm_trba_ft
```

**Smoke test trên CPU** (không đủ cho train thật):

```bash
python third_party/parseq/train.py --config-dir configs/hydra --config-name tm_crnn \
  trainer.limit_train_batches=2 trainer.max_epochs=1 trainer.accelerator=cpu
```

Các cờ hay dùng: `--batch-size 64` → `model.batch_size=64`; `--max-epochs 20` → `trainer.max_epochs=20`; `--num-workers 0` → `data.num_workers=0`; `--lr 7e-4` → `model.lr=7e-4`; `--devices 1` → `trainer.devices=1`.

Checkpoint được lưu tại: `$DATA_ROOT/runs/<model>/<YYYY-MM-DD_HH-MM-SS>/checkpoints/last.ckpt` (hoặc `data/runs/...` nếu không đặt `DATA_ROOT`), kèm `config/config.yaml`, `config/hydra.yaml`, `config/overrides.yaml` do Hydra lưu; run parseq cũng vậy (ví dụ `data/runs/parseq_ft/2026-11-05_20-59-08/config/`). `evaluate.py` đọc lớp model từ `config/config.yaml` (`model._target_`); chỉ khi không có file này mới đoán theo tên đường dẫn (`evaluate.resolve_model_class`).

### 2.3 Kết quả huấn luyện hiện tại

Cả 7 cấu hình ở mục 2.1 đọc chung `data/lmdb/train/trademark` (**51.230** mẫu); `val` (2.846) và `test_us` (2.847) chỉ dùng để theo dõi/đánh giá, **không** đưa vào train. `test_vn` gốc 2.000 mẫu (từ 02/12 tách theo thiết kế 1b: 1.000 train / 500 val / 500 test in-domain; bản 2.000 backup tại `test_vn_full2000_backup`). Trạng thái kết quả cập nhật **04/12/2026** (bổ sung E1/E2/C; mốc 4 model cũ giữ nguyên 15/11/2026); lựa chọn baseline cập nhật **02/12/2026**:

| # | Cấu hình | Đã train trên bản đầy đủ | Epoch | val_accuracy tốt nhất | Test US | Test VN: bỏ hoa/thường (strict) | Ghi chú |
|---|---|---|---|---|---|---|---|
| 1 | **CRNN** (chọn baseline) | Có | 50 | 82,33% | 80,96% | 29,25% (20,00%) | From-scratch 50 epoch, 8,4 M tham số (`2026-12-02_01-41-04`); VN zero-shot 2.000 mẫu; chấm bằng checkpoint val tốt nhất (epoch 50) |
| 2 | **TRBA** | Chưa | — | — | — | — | Chỉ có checkpoint cũ 16/10 trên bản 500 mẫu |
| 3 | **PARSeq** | Chưa | — | — | — | — | Chỉ có checkpoint cũ 16/10 trên bản 500 mẫu |
| 4 | **SVTR-CTC** | Có | 10 | 71,82% | 69,4% | 16,40% (11,40%) | Train từ đầu; checkpoint chấm test là model sau SWA (`data/runs/svtrctc/2026-11-06_04-21-57/`) |
| 5 | **CRNN-FT** | Có | 20 | 76,35% | 74,9% | 28,55% (19,40%) | `data/runs/crnn_ft/2026-11-07_20-44-52/`; bản 8 epoch cũ: US 73,0%, VN 27,0% (18,3%) |
| 6 | **TRBA-FT** | Có | 20 | 86,72% | 84,2% | 36,05% (23,85%) | `data/runs/trba_ft/2026-11-05_08-28-47/` |
| 7 | **PARSeq-FT** | Có | 7 | 89,49% | 88,7% | **41,05%** (27,60%) | Tốt nhất hiện tại; `data/runs/parseq_ft/2026-11-05_20-59-08/` |

**Lựa chọn baseline from-scratch (02/12/2026): CRNN (#1) — đã có kết quả 50 epoch.**

- **Vì sao CRNN:** nhẹ nhất trong ba cấu hình from-scratch — **8,4 M tham số**, checkpoint ~**135 MB** — phù hợp máy hiện tại chỉ có CPU (i3-10105, 4 nhân/8 luồng), **7,6 GB RAM** và ổ repo chỉ còn **~3,5 GB**. TRBA (50 M, ~800 MB/checkpoint) cần ~3,2 GB cho top-3 + `last.ckpt`, gần kín dung lượng trống; PARSeq (24 M, ~383 MB/checkpoint) cũng nặng hơn CRNN đáng kể.
- **Vì sao không chọn SVTR-CTC:** đã có kết quả from-scratch 10 epoch (US 69,4%, VN 16,4% bỏ hoa/thường); chạy lại không trả lời thêm câu hỏi nào. CRNN còn tạo cặp so sánh sạch với `crnn_ft` — **cùng kiến trúc, khác điểm khởi tạo** (from-scratch vs fine-tune) — nên tách được lợi ích của pretrained/fine-tune khỏi khác biệt kiến trúc.
- **Đã chạy:** 50 epoch, batch 64, `num_workers=2`, CPU i3-10105; checkpoint ghi ra ổ ngoài `/media/zaibachkhoa/AC84-F995/`, ~28–30 phút/epoch (~24 giờ wall, có resume sau các lần mất điện). Kết quả: `val_accuracy` **82,33%** (checkpoint epoch 50, model sau SWA), US **80,96%** exact / 89,16% char, VN zero-shot 2.000 **29,25%** bỏ hoa/thường (20,00% strict) / 24,42% char.
- **So với `crnn_ft` (cùng kiến trúc, fine-tune 20 epoch):** E1 from-scratch 50 epoch **cao hơn trên US** (80,96% vs 74,9%) và tương đương VN (29,25% vs 28,55% bỏ hoa/thường) — hai run khác cả số epoch (50 so với 20) lẫn điểm khởi tạo, nên **chưa tách được yếu tố nào quyết định**. Điều nói được là ở quy mô này, fine-tune 20 epoch không tự động thắng train từ đầu 50 epoch.
- **Kỳ vọng:** baseline **không vượt** TRBA/PARSeq-FT (84,2% / 88,7% US). Mục tiêu là **minh hoạ/đối chứng**, không phải thay model tốt nhất; kết quả thấp hơn cũng là thông tin hợp lệ nếu báo trung thực.
- **Đồ thị accuracy:** `src/trademark_ocr/train_curves.py` hiện chỉ vẽ `loss`, `val_loss`, `val_accuracy`, `val_NED`, **chưa có train accuracy**. Đồ thị sẽ có **`val_accuracy` theo epoch** và **test US/VN tại cuối run**. Muốn có train accuracy thật cần thêm callback tính accuracy trên một **subset train cố định** mỗi epoch (không chấm toàn bộ 51.230 mẫu vì quá tốn thời gian); phần này bổ sung khi có code.
- **Trạng thái:** đã điền kết quả thực 50 epoch (xem Bảng 4 và khối “Kết quả thực E1/E2” ngay trước mục 2).

**Cách đọc bảng:**
- **Chưa train trên bản đầy đủ** nghĩa là cấu hình đã có sẵn và từng chạy trên bản thử nghiệm 500 mẫu (16/10), nhưng chưa có lần chạy nào trên 51.230 mẫu; các checkpoint 16/10 không còn trong `data/runs/` của repo.
- `val_accuracy` là tỉ lệ đọc đúng **toàn bộ chuỗi** trên tập val 2.846 ảnh, lấy mức cao nhất trong run.
- Cột **Test** là accuracy exact bỏ hoa/thường (thước đo chính) trên bộ test đầy đủ; trên US trùng strict. Cột VN ghi strict trong ngoặc.
- `last.ckpt` là epoch **gần nhất lọt top-3 val**, không nhất thiết là epoch cuối hay epoch tốt nhất; chi tiết ở mục 2.5.
- Cả bốn checkpoint đã chấm test đều nằm trong `data/runs/` của repo. `parseq_ft` và `svtrctc` được ghép ngày 15/11 từ các bản tải trên máy train; `NGUON_FILE.txt` trong mỗi thư mục run ghi rõ file nào lấy từ đâu và file nào còn thiếu.
- Đường cong từng epoch, nhận xét overfit và lịch sử từng phiên train ở **mục 2.5** và [`docs/nhat_ky_chay.md`](docs/nhat_ky_chay.md); bảng test đầy đủ (theo loại nhãn hiệu, độ sụt US→VN) ở **mục 2.4**.

### 2.4 Đánh giá hiện tại

Chạy trực tiếp `python -m trademark_ocr.evaluate` (module `src/trademark_ocr/evaluate.py`) cho từng checkpoint, sau đó tổng hợp bằng `trademark_ocr.eval_domain_shift` và `trademark_ocr.report`. Nhánh `16-fix-review` đã sửa đánh giá để **trung thực hơn** (16.3): chấm **mọi mẫu**, giữ `gt` gốc, thêm `in_scope`/`coverage`, `idx` truy ngược được, và 3 mức đánh giá `strict` / `nocase` / `base` (bỏ dấu).

> **Nguồn số liệu:** cả bốn model được chấm lại trên **cùng một máy** ngày **15/11/2026**: `bash scripts/06_eval.sh` cho `crnn_ft`, `trba_ft`, rồi `bash scripts/06_eval.sh --only parseq_ft,svtrctc` → `reports/*.csv`, `reports/*.summary.json`, `reports/domain_shift.csv`, `reports/final_summary.md`. `parseq_ft` (checkpoint epoch 6) và `svtrctc` (model sau SWA) nay đã có trong `data/runs/`; số của hai model này **trùng khớp** với lần chấm 06/11 trên máy train ([`docs/nhat_ky_chay.md`](docs/nhat_ky_chay.md), lần 2), tức kết quả tái lập được. Bộ test: US 2.847 ảnh, VN 2.000 ảnh.

**Cách đọc mục này — chỉ có 3 nhóm kết quả chính:**

1. **Train–val trên US**: theo dõi hội tụ/overfit và chọn checkpoint; đường cong chi tiết ở **mục 2.5**.
2. **Test trên US**: 2.847 ảnh, đo trong cùng miền — **Bảng 1a** và Bảng 3.
3. **Test trên VN**: 2.000 ảnh, đo chuyển miền US→VN — **Bảng 1b** và Bảng 2.

Các cột `strict`, `bỏ hoa/thường`, `bỏ dấu` **không phải 3 bộ test khác nhau**, mà là 3 mức so khớp trên cùng một bộ test. `1−NED` là **độ giống ký tự** (0–1), không phải accuracy. `coverage` là **tỉ lệ mẫu nằm trong phạm vi mô hình** (nhãn ≤ 25 ký tự và mọi ký tự thuộc charset), không phải điểm của mô hình. **Bảng 1c** vẫn là hai bộ test US/VN, chỉ đổi sang **accuracy theo ký tự**. Bảng 2–3 chỉ là **phân tích bổ sung** (nguồn gốc sụt giảm, theo loại nhãn), không phải kết quả thứ 4/5.

#### Chọn thước đo chính: accuracy bỏ hoa/thường (11/12/2026)

**Dữ kiện:**

1. **Nhãn USPTO luôn viết HOA, kể cả khi ảnh có chữ thường.**
   - Trong 16 ảnh chữ đánh máy của test US chọn ngẫu nhiên, 7 ảnh có chữ thường (`docs/hinh_phan_tich_vn/us_chu_danh_may.png`). Ảnh logo US cũng có nhiều chữ thường (`docs/hinh_phan_tich_vn/us_logo.png`).
   - Model viết ra chữ HOA và được tính là đúng. Tức là trong lúc train, model được dạy: thấy chữ thường trên ảnh thì viết ra chữ HOA.
2. **Không model nào sinh ra chữ thường:** 0 trên 2.000 dự đoán VN của `parseq_ft` và E1; 0 trên 500 dự đoán test VN của C và E2. Charset của model vẫn có chữ thường, nên đây không phải lỗi charset.
3. **Nhãn VN giữ hoa/thường như trên ảnh:** cả 16 ảnh VN có nhãn chữ thường chọn ngẫu nhiên đều có chữ thường thật trên ảnh (`docs/hinh_phan_tich_vn/vn_co_chu_thuong.png`).

**Kết luận:**

- Chấm strict trên VN đo độ lệch giữa hai cách ghi nhãn (US luôn HOA, VN giữ hoa/thường), không đo khả năng đọc ảnh. Vì vậy đồ án lấy **accuracy exact bỏ hoa/thường** làm thước đo chính.
- Chấm không phân biệt hoa/thường cũng là mặc định của parseq: `third_party/parseq/configs/main.yaml` đặt `charset_test` là 36 ký tự chữ thường và số. Mặc định đó còn nới hơn cách chấm của đồ án, vì bỏ luôn dấu, khoảng trắng và ký hiệu.

**Phạm vi của thay đổi:**

- Bỏ hoa/thường **không** bỏ dấu: nhãn có dấu vẫn phải đọc đúng dấu.
- Strict vẫn được báo kèm. Char-accuracy (Bảng 1c) và `val_accuracy` lúc train vẫn phân biệt hoa/thường.
- Đổi thước đo không làm model tốt lên. Số VN tăng (ví dụ `parseq_ft` 27,60% → 41,05%) chỉ do cách chấm.

**Bảng 1a — Test US (2.847 ảnh, cùng miền):**

| Model | Accuracy exact (bỏ hoa/thường; trùng strict) | 1−NED |
|---|---|---|
| **parseq_ft** | **88,69%** | 0,957 |
| **trba_ft** | 84,23% | 0,930 |
| **crnn_ft** | 74,89% | 0,897 |
| **svtrctc** | 69,37% | 0,848 |

**Bảng 1b — Test VN (2.000 ảnh, chuyển miền US→VN):**

| Model | Accuracy exact bỏ hoa/thường (chính) | Accuracy exact strict | 1−NED | coverage |
|---|---|---|---|---|
| **parseq_ft** | **41,05%** | **27,60%** | 0,534 | 77,8% |
| **trba_ft** | 36,05% | 23,85% | 0,485 | 77,8% |
| **crnn_ft** | 28,55% | 19,40% | 0,392 | 77,8% |
| **svtrctc** | 16,40% | 11,40% | 0,275 | 77,8% |
| E1 `crnn` từ đầu | 29,25% | 20,00% | — | 77,8% |

- `coverage 77,8%` = tỉ lệ mẫu VN model **có thể** đọc đúng: 425 nhãn dài quá 25 ký tự, 83 nhãn có ký tự ngoài bảng 217 ký tự. Các mẫu ngoài phạm vi vẫn bị tính là sai.
- Trên US, strict và bỏ hoa/thường trùng nhau (nhãn USPTO luôn viết hoa), nên Bảng 1a chỉ hiện strict và 1−NED.
- Dòng E1 thêm ngày 11/12/2026 từ `reports/error_analysis/crnn_e1_vn.csv` (cột 1−NED chưa tổng hợp).
- Cột 1−NED **có phân biệt hoa/thường**, nên lệch với thước đo chính. Bỏ hoa/thường thì 1−NED của `parseq_ft` là 0,689 thay vì 0,534 (`one_minus_ned_nocase` trong `reports/parseq_ft_vn.summary.json`, file local bị gitignore; kiểm 17/12/2026). Các model khác chưa tính lại.
- Bảng này chỉ gồm model chưa thấy dữ liệu VN (zero-shot). W1 train trên dữ liệu cùng nguồn WIPO nên không xếp vào đây; kết quả của W1 ở mục 2.8.
- Trong phạm vi VN (1.556 mẫu), xét mức bỏ hoa/thường: `parseq_ft` **52,8%**, `trba_ft` **46,3%**, `crnn_ft` **36,7%**, `svtrctc` **21,1%** — cao hơn cột strict vì đã loại nhãn quá dài/ký tự lạ.
- `svtrctc` được chấm trên `last.ckpt` = **model sau SWA** (epoch 10, val 70,52%), không phải `epoch=9` (val 71,82%); đây là checkpoint Lightning đã ghi và đúng với mô tả ở mục 2.5. Nếu chấm `epoch=9`, số US có thể cao hơn khoảng 1 điểm.

#### Accuracy theo ký tự (char-accuracy) — nới lỏng hơn exact match

`Accuracy exact` ở Bảng 1a–1b là **khớp tuyệt đối**: `pred == gt`, sai dù chỉ 1 ký tự vẫn tính là sai. Để đo **đọc đúng bao nhiêu phần trăm ký tự**, dùng thêm:

- `CER = Σ Levenshtein(pred_i, gt_i) / Σ len(gt_i)` — tính trên toàn bộ ký tự của tập test.
- `char_accuracy = max(0, 1 − CER)`.

Đây là metric ở mức **ký tự**, không phải xác suất một mẫu đúng: nhãn 20 ký tự sai 1 ký tự vẫn có char-accuracy ~95% nhưng exact = 0. Nó cũng **không đồng nhất** với `1−NED`: NED lấy trung bình theo từng mẫu và chuẩn hóa theo `max(len(pred), len(gt))`, còn CER cộng dồn toàn bộ ký tự nên nhãn dài có trọng số lớn hơn.

**Bảng 1c — Accuracy theo ký tự (char-accuracy, phân biệt hoa/thường):**

| Model | US (2.847) | VN (2.000) | VN trong phạm vi (1.556) |
|---|---|---|---|
| **parseq_ft** | **94,18%** | **33,67%** | **55,87%** |
| **trba_ft** | 89,58% | 27,81% | 45,07% |
| **crnn_ft** | 85,99% | 19,43% | 41,14% |
| **svtrctc** | 82,11% | 12,89% | 28,91% |

- Cột **VN (2.000)** là end-to-end, vẫn tính 444 mẫu ngoài phạm vi; vì CER cộng dồn ký tự, các nhãn dài/ngoài phạm vi kéo điểm xuống mạnh.
- Cột **VN trong phạm vi (1.556)** là ước lượng sạch hơn cho năng lực model; vẫn không thay thế exact match.
- Char-accuracy **không dùng để chọn checkpoint** thay cho `val_accuracy`; chỉ là chỉ số bổ sung để đọc mức độ gần đúng.

**Cụ thể — Bảng 1c chấm trên bộ đầy đủ:**

- `test_us` = **2.847** mẫu, `test_vn` = **2.000** mẫu.
- Model được train trên `train` đầy đủ **51.230** mẫu US; validation **2.846** mẫu.
- `char-accuracy` chấm trên **toàn bộ** 2.847 ảnh US và 2.000 ảnh VN — không phải bản 500 mẫu, không phải 50 mẫu VN.
- Cột **“VN trong phạm vi (1.556)”** là tập con đã loại 444 mẫu ngoài phạm vi; cột **“VN (2.000)”** là end-to-end.
- Nguồn: `reports/archive/2026-11-15_23-20-58/*_us.summary.json` (`n = 2847`) và `*_vn.summary.json` (`n = 2000`).
- Đây là metric tính từ dự đoán cũ, **không phải** một lần train mới.

**Bảng 2 — Sụt giảm US → VN:**

| Model | Δ strict | Δ bỏ hoa/thường (CI 95%) | Δ bỏ cả dấu | Δ VN không dấu | Đọc đúng 558 nhãn VN có dấu (strict / bỏ hoa/thường) |
|---|---|---|---|---|---|
| **parseq_ft** | −0,611 | −0,476 [−0,502; −0,453] | −0,431 | −0,319 [−0,347; −0,291] | 1/558 (0,2%) / 2/558 (0,4%) |
| **trba_ft** | −0,604 | −0,482 [−0,506; −0,458] | −0,448 | −0,342 [−0,371; −0,313] | 0/558 / 0/558 |
| **crnn_ft** | −0,555 | −0,463 [−0,490; −0,439] | −0,447 | −0,353 [−0,384; −0,323] | 0/558 / 0/558 |
| **svtrctc** | −0,580 | −0,530 [−0,554; −0,507] | −0,524 | −0,466 [−0,495; −0,440] | 0/558 / 0/558 |

- Δ bỏ hoa/thường loại phần sai do quy ước ghi nhãn (US viết hoa, VN viết thường).
- Δ bỏ cả dấu loại thêm phần sai do chưa học chữ có dấu.
- **Δ VN không dấu** (1.442 nhãn) là ước lượng sạch nhất cho khác biệt **hình ảnh**, vì đã loại cả quy ước hoa/thường lẫn dấu.
- Cột cuối: chỉ `parseq_ft` đọc đúng **1 nhãn** ở mức strict và **2 nhãn** khi bỏ hoa/thường; ba model còn lại **0/558**.

**Bảng 3 — Theo loại nhãn hiệu (US, bỏ hoa/thường):**

| Model | `standard_character` (2.288) | `typeset_old` (29) | `stylized_words` (112) | `design_with_words` (418) |
|---|---|---|---|---|
| **parseq_ft** | 98,3% | 96,6% | **67,9%** | **40,9%** |
| **trba_ft** | 96,4% | 96,6% | 58,0% | 23,7% |
| **crnn_ft** | 87,0% | 96,6% | 42,9% | 15,6% |
| **svtrctc** | 83,9% | 89,7% | 13,4% | 3,3% |
| E1 `crnn` từ đầu | 95,1% | 96,6% | 35,7% | 14,4% |
| E2 `crnn_mix` | 88,5% | 96,6% | 29,5% | 8,6% |

- Nguồn: `reports/figures/err_summary.md`, mục "Accuracy theo loại hình (drawing_kind)" (chạy lại 11/12/2026). Ô `svtrctc` / `design_with_words` sửa từ 3,4% thành 3,3% (14/418 = 3,35%; bản cũ làm tròn hai lần).
- **Test US có 80,4% là chữ đánh máy** (`standard_character`, 2.288/2.847), loại mà mọi model đọc đúng 84–98%. Tập train cũng vậy: 40.693/51.230 (79,4%) chữ đánh máy, chỉ 7.347 (14,3%) logo và 2.496 (4,9%) chữ cách điệu.
- Vì vậy con số 88,7% trên US của `parseq_ft` chủ yếu đến từ chữ đánh máy. Trên logo (`design_with_words`), `parseq_ft` chỉ đúng 40,9%.
- Ảnh VN không có cột loại hình, nhưng quan sát ảnh cho thấy phần lớn là logo. Nhóm nhãn VN không chữ thường, không dấu được `parseq_ft` đọc đúng 63,0% (Bảng 5), cao hơn logo US. Nhận định: mức sụt US→VN về mặt hình ảnh chủ yếu là khác biệt giữa chữ đánh máy và logo, không hẳn giữa US và VN.

**Bảng 4 — Hai thí nghiệm mới (kết quả thực):**

| # | Thí nghiệm | Train / validation | Test US | Test VN | Trạng thái |
|---|---|---|---|---|---|
| E1 | **CRNN from-scratch, 50 epoch** (#1 baseline) | 51.230 US / 2.846 US; `val_accuracy` tốt nhất **82,33%** (epoch 50) | 2.847 ảnh: **80,96% exact / 89,16% char** | 2.000 ảnh (zero-shot): **29,25%** bỏ hoa/thường (20,00% strict) / 24,42% char, coverage 77,80% | **Xong** (`2026-12-02_01-41-04`) |
| E2 | **CRNN from-scratch US+VN mix, 30 epoch (thiết kế 1b)** — tách `test_vn` 2.000 thành 1000 train / 500 val VN / 500 test VN (seed 1111, stratified), không crawl | 51.230 US + 1.000 VN (hiệu dụng 788 VN sau lọc >25 ký tự) / val VN 394 / 2.846 US + 500 VN | 2.847 ảnh: **74,53% exact / 85,64% char** | 500 ảnh VN (in-domain): **25,00%** bỏ hoa/thường (17,80% strict) / 18,37% char, coverage 77,80% | **Xong** (`2026-12-03_12-00-03`, val tốt nhất 74,14% @ epoch 30) |

- **E1** giữ nguyên bộ test US/VN như Bảng 1a–1b để so sánh trực tiếp; mục tiêu là baseline/đối chứng, **không kỳ vọng vượt** các model `*_ft`. Kết quả E1 sẽ báo **cả accuracy exact và char-accuracy**.
- **E2 (1b, chốt 02/12/2026)** chạy trên cùng CRNN baseline, cùng ngân sách epoch, để tách ảnh hưởng của dữ liệu VN khỏi kiến trúc. Theo lựa chọn 1b, `test_vn` 2.000 được tách 1000 train / 500 val VN / 500 test VN (seed 1111, stratified; backup gốc tại `data/lmdb/test/test_vn_full2000_backup`, `data/processed/split_vn_*_1b.csv`). Vì vậy kết quả E2 **không so trực tiếp** với cột VN zero-shot 2.000 mẫu ở Bảng 1b; báo riêng như in-domain VN 500 mẫu, kèm exact + char-accuracy, và nêu rõ tradeoff mất bộ test zero-shot sạch.
- E1 và E2 đã điền số thực. E2 từng chết ngay batch đầu vì `lmdb_vn/train/mix/vn_1..vn_2` là symlink tới cùng `data.mdb` (python-lmdb không mở trùng environment trong một tiến trình); đã sửa `vn_train layout` để `repeat > 1` chép file, dữ liệu hiện tại đã là bản chép.

**Nhận xét:**

1. **`parseq_ft` tốt nhất ở mọi cột**, kể cả nhóm khó nhất `design_with_words` (40,9% so với 23,7% / 15,6% / 3,4%). Đây là lý do mô hình này được chọn làm kết quả chính của đồ án.
2. **Chưa đủ căn cứ để kết luận "fine-tune thắng train từ đầu".**
   - `svtrctc` (từ đầu, 10 epoch) chỉ đạt 69,4% US, thấp hơn `crnn_ft` (74,9%) và `trba_ft` (84,2%). Nhưng mỗi cặp so khác nhau cả kiến trúc lẫn số epoch.
   - Thí nghiệm **cùng kiến trúc** đã chạy (mục 2.3): E1 `crnn` từ đầu 50 epoch đạt 80,96% US, cao hơn `crnn_ft` 20 epoch (74,9%). Hai run vẫn khác số epoch (50 so với 20) nên đây chưa phải cặp cùng ngân sách như kế hoạch 8 epoch ban đầu.
   - Điều đã thấy được: các model fine-tune hơn rõ nhất ở ảnh có hình vẽ (`design_with_words`).
3. **Khoảng cách giữa các model thu hẹp trên nhãn dễ**: ở `standard_character`, cả bốn đều 83,9–98,3%; khác biệt chủ yếu đến từ nhãn cách điệu và có hình.
4. **Chữ có dấu gần như không đọc được** (`parseq_ft` 1/558 ở mức strict, 2/558 khi bỏ hoa/thường; ba model còn lại 0/558): dữ liệu train USPTO gần như không có dấu. Đây là hạn chế của **dữ liệu**, không phải lỗi pipeline hay overfit — và là hướng cải thiện rõ nhất nếu bổ sung dữ liệu tiếng Việt.
5. **Val và test cùng nguồn US rất sát nhau**: `parseq_ft` 89,46% → 88,69%, `trba_ft` 86,47% → 84,23%, `crnn_ft` 76,35% → 74,89%, `svtrctc` (SWA) 70,52% → 69,37%. Chênh 1–2 điểm, tức tập val đại diện tốt cho test US, không có dấu hiệu overfit.
6. **Số test VN nên đọc kèm cảnh báo**: nhãn VN **chưa được duyệt tay** và 22,2% mẫu nằm ngoài phạm vi model (quá dài/ký tự lạ), nên accuracy VN là **cận dưới**, không phải chất lượng thật của model trên tiếng Việt.
7. **Char-accuracy cao hơn exact match nhưng không đổi kết luận**: `parseq_ft` đạt 94,2% ký tự trên US, 33,7% trên VN (55,9% trong phạm vi); `trba_ft` 89,6% / 27,8% (45,1%); `crnn_ft` 86,0% / 19,4% (41,1%); `svtrctc` 82,1% / 12,9% (28,9%). Model đọc gần đúng nhiều ký tự hơn là đúng cả chuỗi, nhưng khoảng cách US→VN vẫn rất lớn, nhất là nhóm có dấu.

#### Phân tích lỗi theo từng model

Bản trước gộp mọi model và mọi tập vào chung một hình. Hai bảng dưới tách riêng **từng model trên từng tập**:

1. **Nguyên nhân sai.** Mỗi mẫu thuộc đúng một nhóm, xét theo thứ tự: đúng → quá dài (> 25 ký tự) → ngoài bảng ký tự → chỉ sai hoa/thường → sai dấu (có thể kèm hoa/thường) → sai khác.
   - Nhóm "sai dấu" dùng mức so khớp bỏ dấu **và** bỏ hoa/thường, nên có thể gồm cả mẫu vừa sai dấu vừa sai hoa/thường. Từ 11/12/2026 công cụ `error_analysis` in đúng tên nhóm này (trước đó in nhầm là "chỉ sai dấu").
   - Hai nhóm "quá dài" và "ngoài bảng ký tự" là giới hạn của model: không đọc được dù nhìn tốt đến đâu.
   - Hai nhóm "chỉ sai hoa/thường" và "sai dấu" đến từ quy ước ghi nhãn (nhãn USPTO luôn viết HOA) và việc thiếu dữ liệu có dấu.
   - Nhóm cuối ("sai khác") gồm lỗi đọc hình ảnh và nhãn không khớp chữ trên ảnh. Trong 16 mẫu sai chọn ngẫu nhiên thuộc nhóm nhãn không chữ thường, không dấu của `parseq_ft` trên VN, 7 mẫu có nhãn chép thêm chữ cái trong logo theo thứ tự không suy ra được từ ảnh (`docs/hinh_phan_tich_vn/vn_chu_hoa_bi_sai.png`); đây là mẫu minh hoạ, chưa phải thống kê.
2. **Recall theo loại ký tự** (HOA / thường / có dấu / số / khoảng trắng / khác): đo trực tiếp model đọc đúng bao nhiêu phần trăm chữ có dấu.

```bash
python -m trademark_ocr.error_analysis --reports reports/error_analysis --out-dir reports/figures --no-plot
# -> reports/figures/err_summary.md: chạy lại 11/12/2026 trên 12 CSV đã commit (4 model cũ + E1 + E2).
#    Bảng 1 và 2 dưới đây (4 model cũ) trùng với lần chạy trên archive 2026-11-15_23-20-58.
```

**Bảng 1 — Nguyên nhân sai (mỗi mẫu thuộc đúng một nhóm):**

| model | tập | n | đúng | quá dài (> 25 ký tự) | ngoài bảng ký tự | chỉ sai hoa/thường | sai dấu (có thể kèm hoa/thường) | sai khác |
|---|---|---|---|---|---|---|---|---|
| crnn_ft | US | 2847 | 2132 (74,9%) | 0 (0,0%) | 0 (0,0%) | 0 (0,0%) | 4 (0,1%) | 711 (25,0%) |
| crnn_ft | VN | 2000 | 388 (19,4%) | 425 (21,2%) | 19 (0,9%) | 183 (9,2%) | 36 (1,8%) | 949 (47,5%) |
| parseq_ft | US | 2847 | 2525 (88,7%) | 0 (0,0%) | 0 (0,0%) | 0 (0,0%) | 6 (0,2%) | 316 (11,1%) |
| parseq_ft | VN | 2000 | 552 (27,6%) | 425 (21,2%) | 19 (0,9%) | 269 (13,4%) | 95 (4,8%) | 640 (32,0%) |
| svtrctc | US | 2847 | 1975 (69,4%) | 0 (0,0%) | 0 (0,0%) | 0 (0,0%) | 4 (0,1%) | 868 (30,5%) |
| svtrctc | VN | 2000 | 228 (11,4%) | 425 (21,2%) | 19 (0,9%) | 100 (5,0%) | 15 (0,8%) | 1213 (60,6%) |
| trba_ft | US | 2847 | 2398 (84,2%) | 0 (0,0%) | 0 (0,0%) | 0 (0,0%) | 9 (0,3%) | 440 (15,5%) |
| trba_ft | VN | 2000 | 477 (23,9%) | 425 (21,2%) | 19 (0,9%) | 244 (12,2%) | 75 (3,8%) | 760 (38,0%) |

**Bảng 5 — Accuracy bỏ hoa/thường theo loại nhãn thật** (VN; ô = accuracy, trong ngoặc là số mẫu):

| model | không chữ thường, không dấu | có chữ thường, không dấu | có dấu | có dấu, chấm bỏ dấu | quá dài (> 25 ký tự) | ngoài bảng ký tự |
|---|---|---|---|---|---|---|
| parseq_ft | **63,0%** (874) | **64,6%** (415) | 0,7% (267) | 36,3% (267) | 0,0% (425) | 0,0% (19) |
| trba_ft | 54,6% (874) | 58,8% (415) | 0,0% (267) | 28,1% (267) | 0,0% (425) | 0,0% (19) |
| crnn_ft | 44,4% (874) | 44,1% (415) | 0,0% (267) | 13,5% (267) | 0,0% (425) | 0,0% (19) |
| svtrctc | 26,1% (874) | 24,1% (415) | 0,0% (267) | 5,6% (267) | 0,0% (425) | 0,0% (19) |
| E1 `crnn` | 45,7% (874) | 44,6% (415) | 0,4% (267) | 12,4% (267) | 0,0% (425) | 0,0% (19) |
| E2 `crnn_mix` (500 mẫu 1b) | 40,8% (218) | 34,6% (104) | 0,0% (67) | 6,0% (67) | 0,0% (107) | 0,0% (4) |

- Nguồn: `reports/figures/err_summary.md`, mục "Accuracy theo loại nhãn". Nhóm xét lần lượt: quá dài → ngoài bảng ký tự → có dấu → có chữ thường → còn lại. Cột "có dấu, chấm bỏ dấu" chấm cùng nhóm "có dấu" nhưng bỏ thêm dấu.
- Dòng E2 chấm trên 500 mẫu test 1b, không so ngang hàng với các dòng 2.000 mẫu.
- **Trần của thước đo chính trên VN 2.000:** model hiện tại chỉ đọc được hai nhóm không dấu (1.289 mẫu, 64,5%). Nhóm quá dài và ngoài bảng ký tự (444 mẫu) luôn sai; nhóm có dấu (267 mẫu) gần như luôn sai.
- Trong hai nhóm không dấu, `parseq_ft` đúng 63,0% và 64,6%: hai mức gần nhau, nên bỏ hoa/thường đã loại được ảnh hưởng của quy ước ghi nhãn.
- Nhóm có dấu chấm bỏ dấu cũng chỉ đúng 36,3%, thấp hơn nhiều so với 63–65%. Nhận định: chữ có dấu không chỉ sai phần dấu mà còn làm model đọc sai cả chữ gốc.

**Bảng 2 — Recall theo loại ký tự** (tỉ lệ ký tự của nhãn thật được đọc đúng y hệt; số trong ngoặc là số ký tự của loại đó):

| model | tập | HOA | thường | có dấu | số | khoảng trắng | khác |
|---|---|---|---|---|---|---|---|
| crnn_ft | US | 87,5% (28.105) | – | 10,0% (10) | 61,7% (141) | 76,7% (1.963) | 51,2% (289) |
| crnn_ft | VN | 33,5% (19.722) | 0,0% (8.094) | 0,0% (3.004) | 5,9% (387) | 10,6% (5.170) | 6,8% (809) |
| parseq_ft | US | 95,7% (28.105) | – | 20,0% (10) | 78,7% (141) | 91,2% (1.963) | 77,5% (289) |
| parseq_ft | VN | 56,7% (19.722) | 0,0% (8.094) | 0,1% (3.004) | 18,6% (387) | 34,6% (5.170) | 11,4% (809) |
| svtrctc | US | 83,6% (28.105) | – | 0,0% (10) | 41,1% (141) | 75,5% (1.963) | 43,3% (289) |
| svtrctc | VN | 22,9% (19.722) | 0,0% (8.094) | 0,0% (3.004) | 2,1% (387) | 6,2% (5.170) | 4,6% (809) |
| trba_ft | US | 93,3% (28.105) | – | 0,0% (10) | 70,9% (141) | 90,1% (1.963) | 67,1% (289) |
| trba_ft | VN | 50,9% (19.722) | 0,0% (8.094) | 0,0% (3.004) | 16,3% (387) | 33,0% (5.170) | 9,9% (809) |

**Nhận xét:**

1. **Trên US, gần như toàn bộ lỗi là lỗi nhận dạng hình ảnh** ("sai khác" 11,1–30,5%); sai hoa/thường bằng 0 vì nhãn USPTO luôn viết hoa. Vì vậy bảng này xác nhận kết luận ở mục 2.4: khoảng cách giữa các model trên US đến từ khả năng đọc ảnh, không phải quy ước nhãn.
2. **Trên VN, 22,2% mẫu không thể đọc đúng do giới hạn của model** (444/2.000: 425 quá dài + 19 ngoài bảng ký tự; sửa 16/12/2026, bản trước cộng hai số đã làm tròn thành 22,1%) — phần này không phản ánh chất lượng nhận dạng. Trong 1.556 mẫu còn lại, lỗi "sai khác" vẫn là 41,1% với `parseq_ft`, 48,8% `trba_ft`, 61,0% `crnn_ft`, 78,0% `svtrctc`.
3. **Hai nhóm lỗi do quy ước/thiếu dữ liệu cũng đáng kể trên VN**: chỉ sai hoa/thường 5,0–13,4%, sai dấu (có thể kèm hoa/thường) 0,8–4,8%. Với thước đo chính (bỏ hoa/thường), `parseq_ft` từ 27,6% lên 41,05%; bỏ thêm dấu thì lên 45,8%.
4. **Recall chữ thường và chữ có dấu trên VN gần bằng 0** (thường: 0,0% ở cả 4 model; có dấu: 0–0,1%).
   - Chữ thường: model đã nhìn thấy chữ thường trên ảnh US nhưng được dạy viết ra chữ HOA (mục "Chọn thước đo chính" ở trên), nên không bao giờ sinh chữ thường.
   - Chữ có dấu: dữ liệu train gần như không có dấu, nên model gần như **chưa từng học** loại ký tự này.
5. **Recall chữ HOA trên VN vẫn giảm mạnh so với US** (56,7% so với 95,7% ở `parseq_ft`), dù chữ HOA là loại duy nhất model được học. Phần sụt này mới là khác biệt **hình ảnh/domain** (font, bố cục, chất lượng ảnh) — lớn hơn nhiều so với chênh lệch giữa các model trên US. Theo Bảng 3, phần lớn khác biệt này là chữ đánh máy so với logo: trên US, `parseq_ft` đúng 98,3% chữ đánh máy nhưng chỉ 40,9% logo.
6. **Recall chữ số và khoảng trắng trên VN cũng thấp** (số 2,1–18,6%, khoảng trắng 6,2–34,6%). Một phần do căn nhãn trên chuỗi dài bị đọc thiếu/đọc thừa, nên nên đọc con số này cùng bảng nguyên nhân sai, không tách riêng.

#### Bổ sung phân tích VN/US (từ hand-off 2026-12-10, không đổi số liệu gốc)

> Nguồn: `docs/hand_off_phan_tich_vn_2026-12-10.md`, tính lại từ `reports/error_analysis/*_vn.csv`, `reports/parseq_ft_vn500.csv` (file local, bị gitignore), `reports/nhanh_c/parseq_ft_vn_c/2026-12-03_17-56-38/eval_*_test_vn*.summary.json`, và `data/processed/split_train.csv`. Không trích nguyên văn nhãn VN.

**Bảng A — Chia 2.000 mẫu VN theo khả năng đọc đúng (zero-shot, cùng test VN 2.000):**

| Nhóm nhãn | Số mẫu (tỷ lệ) | `parseq_ft` đúng | E1 (`crnn` scratch) đúng | Ghi chú |
|---|---:|---:|---:|---|
| Dài hơn 25 ký tự | 425 (21,2%) | 0 (0%) | 0 (0%) | Ngoài giới hạn decode 25 ký tự |
| Ngoài charset (≤25 ký tự) | 19 (0,9%) | 0 (0%) | 0 (0%) | Ký tự không thuộc charset 217 |
| Trong phạm vi, có chữ thường, không dấu | 415 (20,8%) | 0 (0,0%; nocase 64,6%) | 0 (0,0%; nocase 44,6%) | Model không sinh chữ thường; nocase cho thấy đọc đúng phần chữ ở mức đáng kể |
| Trong phạm vi, có dấu | 267 (13,4%) | 1 (0,4%; bỏ dấu+hoa/thường 36,3%) | 1 (0,4%; bỏ dấu+hoa/thường 12,4%) | Gần như chưa học dấu |
| Trong phạm vi, toàn HOA, không dấu | 874 (43,7%) | 551 (63,0%) | 399 (45,7%) | Nhóm model hiện đọc được |

*Đọc bảng:* 551/552 mẫu đúng của `parseq_ft` nằm ở nhóm cuối; 27,6% ≈ 43,7% × 63,0%. Cột nocase/bỏ dấu là chỉ số tham khảo để tách lỗi quy ước hoa/thường-dấu khỏi lỗi đọc ảnh; thước đo chính vẫn là accuracy bỏ hoa/thường theo mục 2.4. (Nhất quán với Bảng 5.)

**Bảng B — Test US theo `drawing_kind` (từ `reports/error_analysis/*_us.csv`, n=2.847) và thành phần train:**

| Loại hình | Train (51.230) | Test US | `parseq_ft` | `trba_ft` | E1 | `crnn_ft` | `svtrctc` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `standard_character` (chữ đánh máy) | 40.693 (79,4%) | 2.288 | 98,3% | 96,4% | 95,1% | 87,0% | 83,9% |
| `design_with_words` (logo/chữ kèm hình) | 7.347 (14,3%) | 418 | 40,9% | 23,7% | 14,4% | 15,6% | 3,3% |
| `stylized_words` (chữ cách điệu) | 2.496 (4,9%) | 112 | 67,9% | 58,0% | 35,7% | 42,9% | 13,4% |
| `typeset_old` (đánh máy kiểu cũ) | 694 (1,4%) | 29 | 96,6% | 96,6% | 96,6% | 96,6% | 89,7% |

*Nhận định (cần thận trọng):* US cao chủ yếu nhờ nhóm chữ đánh máy (79,4% train, 80,4% test US). Logo/chữ cách điệu khó hơn rõ rệt ở mọi model. VN không có cột `drawing_kind`, nhưng quan sát ảnh cho thấy phần lớn là logo; nhóm VN “đọc được” (63,0% với `parseq_ft`) vẫn thấp hơn chữ đánh máy US nhưng cao hơn logo US.

**Bổ sung 17/12/2026: ảnh VN chỉ có hình, không có chữ, không phải nguyên nhân chính khiến VN thấp.** Kiểm bằng mắt một lượt trên các mẫu model sai xa và 100 mẫu ngẫu nhiên; chưa đối chiếu chéo.
- Chỉ 4 ảnh chắc chắn và 2 ảnh nghi ngờ trên 2.000 ảnh VN là chỉ có hình, khoảng 0,3%. Nhãn của 6 ảnh này không phải tên chủ đơn.
- Ảnh hưởng tối đa: khoảng 0,3 điểm trên VN 2.000 và 0,4 điểm (2 mẫu) trên test VN 500 của bộ 1b. Con số này không giải thích được mức sụt 46–53 điểm từ US sang VN.
- Trường kiểu nhãn của WIPO không dùng để lọc logo được: 992.696/992.820 bản ghi ghi "Combined".
- Ảnh VN gần như luôn có chữ. Cái khó nằm ở dạng chữ: chữ chạy vòng, chữ lồng, dòng chữ phụ rất nhỏ trên ảnh rộng 200 px, trong khi nhãn ghi cả dòng chữ phụ đó.
  - Danh sách WIPO không có ảnh cỡ lớn, nên cào lại cũng không sửa được.
  - Câu "phần lớn là logo" ở trên nên hiểu là "phần lớn là chữ trong logo", không phải ảnh thiếu chữ.

**Bảng C — B/E2/C/C2/H3/T2/W1 trên test VN 1b (500 mẫu, in-domain cho B/C/C2/H3; mốc gốc zero-shot; dòng C2/H3 bổ sung 14/12/2026, dòng T2/W1 bổ sung 25/12/2026):**

| Model | Accuracy | Nocase | HOA không dấu (n=218) | Có chữ thường, nocase (n=104) | Có dấu, bỏ dấu+hoa/thường (n=67) | Số pred có dấu |
|---|---:|---:|---:|---:|---:|---:|
| `parseq_ft` gốc (mốc) | 26,60% | 40,80% | 61,0% (133) | 68,3% | 34,3% | 3 |
| C best (epoch 9) | 26,40% | 39,20% | 60,6% (132) | 61,5% | 31,3% | 18 |
| C last (epoch 23) | 27,20% | 39,00% | 62,4% (136) | 56,7% | 29,9% | 22 |
| C2a (epoch 9) | 26,80% | 40,60% | 61,5% (134) | 66,3% | 26,9% | 10 |
| C2b best (epoch 8) | 27,60% | 41,40% | 63,3% (138) | 66,3% | 26,9% | 8 |
| H3 (epoch 28) | 26,60% | 40,40% | 61,0% (133) | 66,3% | 26,9% | 17 |
| B / E2 (`crnn_mix`) | 17,80% | 25,00% | 40,8% (89) | 34,6% | 6,0% | 0 |
| T2 (`parseq_ft_synth`, epoch 1) | 27,20% | 40,80% | 62,4% (136) | 65,4% | 28,4% | 21 |
| **W1** (`parseq_ft_wipo`, epoch 2) | **32,20%** | **47,80%** | **65,6%** (143) | **72,1%** | **46,3%** | 154 |

*Đọc bảng:* C, C2 và H3 đều chưa vượt mốc gốc trên 500 mẫu (chênh vài mẫu, trong biên CI 95% khoảng ±4,3 điểm ở mức bỏ hoa/thường quanh 40%, khoảng ±3,9 điểm ở mức strict quanh 27%). Số dự đoán có dấu tăng (3 → 8–22) nhưng trước W1 chưa nhãn có dấu nào được đọc đúng (0/67 ở mọi model). Ở cột bỏ dấu, nhóm có dấu còn giảm từ 34,3% xuống 26,9–31,3%; nhóm này chỉ có 67 mẫu (một mẫu là 1,5 điểm) nên chưa kết luận được. Không suy ra B/C/C2/H3 cải thiện VN từ bảng này.

*Đọc dòng T2/W1 (25/12/2026):*
- Số của T2 và W1 lấy từ lượt chấm VN 2.000, tách 500 mẫu theo `serial_number`.
- T2 ngang mốc, giống các dòng trên.
- **W1 vượt mốc ở mọi nhóm** và là model đầu tiên đọc đúng nhãn có dấu: 17/67 mẫu đúng strict (25,4%), 29,9% nocase.
- So từng mẫu (McNemar exact, ghép theo `serial_number`, mức nocase):
  - W1 so với mốc `parseq_ft`: W1 đúng thêm 39 mẫu, sai thêm 4 mẫu (p = 3,1e-08);
  - so với C2b best: đúng thêm 37, sai thêm 5 (p = 4,4e-07);
  - so với C2a: đúng thêm 41, sai thêm 5 (p = 4,4e-08).
  - Chưa ghép được với H3, vì file chấm của H3 thiếu `serial_number`.
- W1 train trên dữ liệu cùng nguồn WIPO. Không serial nào trong dữ liệu train W1 trùng với VN 2.000, và VN 500 cũng không nằm trong val của W1. Caveat đầy đủ ở mục 2.8.

### 2.5 Đường cong huấn luyện và kiểm tra overfit

**Mục đích.** Xem model còn học thêm được hay đã bắt đầu học thuộc tập train (overfit), để quyết
định có nên train thêm epoch hay không.

**Số liệu lấy từ đâu.** Trong lúc train, `third_party/parseq/train.py` tự ghi log TensorBoard vào
thư mục run (`runs/<model>/<giờ>/events.out.tfevents.*`). Không cần sửa code train để có đồ thị:
module `trademark_ocr.train_curves` đọc log đó rồi vẽ. Log gồm:

| Đại lượng | Đo trên | Khi nào | Ghi chú |
|---|---|---|---|
| loss train | tập train **đã augment** (xoay, nhiễu, đổi màu…), model ở chế độ train (có dropout) | mỗi batch; đồ thị lấy trung bình theo epoch | **không so độ lớn** với val_loss: có model cao hơn, có model thấp hơn (xem đính chính bên dưới) |
| val_loss | tập val (2.846 ảnh US, không augment) | cuối mỗi epoch | |
| val_accuracy | tập val | cuối mỗi epoch | tỉ lệ ảnh đọc đúng **toàn bộ** chuỗi |

Accuracy trên tập **train** không được đo (parseq chỉ ghi loss train). Accuracy trên tập **test**
cố ý không đo theo epoch: tập val đóng vai trò đó, còn tập test chỉ chấm **một lần** ở cuối. Nếu
nhìn kết quả test để quyết định dừng train thì con số test không còn khách quan.

**Cách đọc.** Overfit là khi **loss train vẫn giảm nhưng val_loss quay đầu tăng**: model khớp tập
train ngày càng tốt mà dự đoán trên ảnh chưa thấy lại kém đi. Vì loss train tính trên ảnh đã
augment, chỉ so **xu hướng** của hai đường, không so độ lớn. Module tự kết luận theo luật: val_loss
thấp nhất ở epoch k, sau đó ít nhất 2 epoch, epoch cuối cao hơn mức thấp nhất trên 5%, trong khi
loss train vẫn giảm, thì là "có dấu hiệu overfit".

#### Cách đọc một ảnh `train_curves_*.png`

Mỗi ảnh có **hai ô cạnh nhau**, chung trục hoành `epoch`, không phải hai bộ dữ liệu khác nhau:

| Ô | Trục tung | Đường được vẽ |
|---|---|---|
| **trái** | loss (thang **log** nếu dải loss trải rộng hơn 3 lần — ghi rõ ở tiêu đề "Loss (thang log)") | `train` và `val` |
| **phải** | accuracy trên **tập val** (%), trục tung bắt đầu từ 0 | **chỉ** `val` — không có đường train |

- Nhãn chữ nằm ngay **cuối đường**, không phải legend rời; nhờ vậy không cần phân biệt màu.
- Hình thoi rỗng `◇` kèm nhãn **"val (sau SWA)"** chỉ xuất hiện khi run có bước SWA được đánh giá.
  Trong 4 ảnh của mục này, **chỉ `svtrctc` có** hình thoi này.
- Chú thích **"tốt nhất X% (epoch N)"** là `val_accuracy` cao nhất trong các epoch train, **không**
  tính điểm SWA.
- Dòng chữ nhỏ dưới cùng nhắc lại: loss train là trung bình batch trên ảnh augment, **accuracy trên
  tập train không được ghi lại**. Đây là lý do không thể nói "train kém hơn val".
- Vạch đứt dọc = chỗ nối hai lần train (`--continue`, mục 2.6). **Không ảnh nào trong 4 ảnh có
  vạch này**, tức cả 4 run đều là một lần train liền mạch (trba_ft bị ngắt nhiều phiên nhưng vẫn nối
  trong cùng một run).

#### Đính chính: không thể kết luận "val tốt hơn train" từ các ảnh này

Cụm "val tốt hơn train" xuất hiện vì nhìn **đường val nằm dưới đường train** ở ô loss. Cách đọc đó
sai ở ba điểm.

**1. Không có accuracy của train để so.** Ô phải chỉ vẽ `val_accuracy`; pipeline không chấm accuracy
trên tập train (quá tốn thời gian: 51.230 ảnh mỗi epoch). Nếu thấy "val cao hơn train", rất có thể
đang so **val_accuracy (%)** ở ô phải với **đường loss** ở ô trái — hai đại lượng khác đơn vị, khác
ô, không so được.

**2. `loss train` và `val_loss` được đo trong điều kiện khác nhau**, nên chênh lệch **không phản ánh
năng lực tổng quát hoá**:

| | loss train | val_loss |
|---|---|---|
| Ảnh | **đã augment** (xoay, nhiễu, mờ, đổi màu — `rand_augment_transform`) | ảnh gốc, **không** augment |
| Model | chế độ `train`: BatchNorm dùng thống kê của batch, dropout/stochastic depth bật nếu model có | chế độ `eval`: tắt dropout, BatchNorm dùng running stats |
| Thời điểm | trung bình **mọi batch trong epoch**, gồm cả các batch đầu với trọng số cũ hơn | **sau khi hết epoch**, chỉ dùng trọng số cuối |
| Batch | 8 (crnn_ft) hoặc 64 | cùng `batch_size`, không ảnh hưởng |

Vì vậy chiều chênh lệch **không cố định**: crnn_ft và svtrctc có `train` cao hơn `val` ở **mọi**
epoch; parseq_ft và trba_ft lại có `train` **thấp** hơn `val` ở các epoch sau. Cùng một pipeline,
hai chiều ngược nhau — đủ để thấy không thể dùng độ lớn hay chiều của hai đường loss để kết luận.

**3. Muốn biết model có tổng quát hoá tốt không, phải so val với test cùng miền.** Đó mới là phép so
đúng, và cả 4 model đều chênh **1–2 điểm**:

| Model | val của checkpoint đem chấm | Test US (2.847) | Chênh val → test |
|---|---:|---:|---:|
| `parseq_ft` | 89,46% (epoch 6, checkpoint chấm) | 88,69% | −0,8 |
| `trba_ft` | 86,47% (epoch 20) | 84,23% | −2,2 |
| `crnn_ft` | 76,35% (epoch 20) | 74,89% | −1,5 |
| `svtrctc` | 70,52% (sau SWA) | 69,37% | −1,2 |

Chênh lệch nhỏ như vậy nghĩa là **tập val đại diện tốt cho test cùng nguồn US**, không có dấu hiệu
val bị "dễ" hay bị rò rỉ. Còn khoảng cách lớn giữa US và VN (mục 2.4) là **khác miền dữ liệu**,
không phải overfit: overfit chỉ đo được trên dữ liệu **cùng phân bố** với tập train.

**Kiểm tra thực nghiệm trên tập con train (`train_sample`, 04/12/2026).** Để trả lời trực tiếp góp ý #6,
đã lấy 2.846 mẫu ngẫu nhiên từ `data/lmdb/train/trademark` (seed 1111, cùng cỡ val) bằng
`python -m trademark_ocr.build_lmdb --subset train_sample --sample-from data/lmdb/train/trademark --n 2846 --seed 1111`
(theo `docs/p2_baseline_scratch.md`, nhánh `18-baseline-scratch`), rồi chấm checkpoint đem chấm test
(chế độ eval, không augment) trên tập con này. Kết quả lưu tại `reports/train_sample/*.summary.json`.

| Model (checkpoint chấm) | Val của checkpoint chấm | Train-sample (2.846, không augment) exact / char | Chênh train-sample − val |
|---|---:|---:|---:|
| `crnn` E1 (`last.ckpt`, SWA epoch 50) | 82,33% | **90,06%** / 92,40% | +7,73 điểm |
| `crnn_mix` E2 1b (`last.ckpt`, SWA epoch 30) | 74,14% | **86,54%** / 90,14% | +12,40 điểm |
| `crnn_ft` (`last.ckpt`, epoch 20) | 76,35% | **78,39%** / 86,47% | +2,04 điểm |
| `parseq_ft` (`last.ckpt`, epoch 6) | 89,46% | **91,25%** / 95,11% | +1,79 điểm |
| `trba_ft` (`last.ckpt`, epoch 20) | 86,47% | **86,89%** / 90,05% | +0,42 điểm |
| `svtrctc` (`last.ckpt`, SWA) | 70,52% | **70,70%** / 82,29% | +0,18 điểm |

Dữ kiện: với cùng cách chấm (eval, không augment), 6/6 checkpoint cho `train_sample >= val` (chênh từ
+0,18 đến +12,40 điểm). Riêng E1 cho 90,06% trên train-sample so với 82,33% trên val. Nhận định: kết
quả này phù hợp với giải thích ở điểm 2 (loss train cao hơn val_loss do augment/BatchNorm/thời điểm đo),
và không cho thấy val "dễ hơn" train. Trường hợp `svtrctc` gần sát (70,70% vs 70,52%) cũng cho thấy
chênh lệch có thể nhỏ tùy model/checkpoint; cần đọc cùng ngữ cảnh SWA của run này (mục 2.5, tiểu mục SWA).

> **Tóm lại:** chỉ đọc **xu hướng** của hai đường loss (cùng giảm → còn học; val_loss quay đầu tăng
> trong khi train vẫn giảm → chớm overfit) và đọc **`val_accuracy`** để chọn checkpoint. Không so
> trị tuyệt đối giữa loss train và val_loss, càng không so loss với accuracy.

#### "val (sau SWA)" là gì

**SWA = Stochastic Weight Averaging** (Izmailov et al., 2018): thay vì lấy trọng số ở **một** epoch,
lấy **trung bình cộng trọng số** của các epoch cuối. Trung bình nhiều điểm gần đáy thường cho nghiệm
phẳng hơn, ít nhạy với nhiễu hơn một điểm đơn lẻ. Trong pipeline này, `third_party/parseq/train.py`
bật SWA từ **75% tiến trình** (`swa_epoch_start = 0.75`).

Điểm "val (sau SWA)" trên ảnh được tạo như sau:

1. Train xong epoch cuối, Lightning **không** train thêm epoch nào. Nó lấy bản trung bình trọng số
   đã tích luỹ từ các epoch cuối.
2. Với model có **BatchNorm** (CRNN, SVTR), thống kê trung bình/ch phương sai đang thuộc về bộ trọng
   số cũ, không dùng được cho bộ trung bình. Lightning chạy thêm **một lượt qua tập train** (không
   cập nhật trọng số) để tính lại running stats.
3. Sau đó validate **trên đúng tập val 2.846 ảnh** và ghi điểm này ở **cùng epoch cuối**, với cờ
   `swa = true`. Đồ thị vẽ nó thành hình thoi rỗng.

Vì vậy:

- Nó **không phải epoch mới**, không phải tập val khác, không phải test, và **không** phải kết quả
  của một lần train thứ hai.
- Nó **không được tính** vào "epoch tốt nhất" và **không** tham gia luật phát hiện overfit (hàm
  `overfit_check` loại các dòng `swa` ra trước khi tính).
- Model **không có BatchNorm** (PARSeq) không cần lượt tính lại này, nên **không có** điểm SWA —
  đúng như ảnh `parseq_ft` không có hình thoi.

**Điểm SWA có thể kém hơn epoch cuối thường.** Hai run có số:

| Run | Epoch cuối (thường) | Sau SWA | Chênh |
|---|---|---|---|
| `svtrctc` (10 epoch) | val_loss 0,5325 / **71,82%** | val_loss 0,5611 / **70,52%** | **−1,30 điểm** |
| `crnn_ft` bản 8 epoch (04/11) | val_loss 0,4254 / **74,07%** | val_loss 0,4445 / **72,59%** | **−1,48 điểm** |

Hệ quả thực tế: `last.ckpt` của `svtrctc` **là model sau SWA** (nó lọt top-3 theo val_accuracy), nên
test US 69,37% là điểm của model 70,52%, **không phải** model 71,82%. Nếu chấm `epoch=9` thì kết quả
US có thể cao hơn khoảng 1 điểm. Bản CRNN 8 epoch thì ngược lại: checkpoint dùng để test là epoch 8
thường (74,07%), không phải model SWA.

#### Đọc trực tiếp 4 ảnh

Bảng tóm tắt những gì nhìn thấy trên từng ảnh (số lấy từ `reports/figures/train_curves.json`, khớp
với bảng chi tiết ở các mục dưới):

| Ảnh | Thang loss | `train` so với `val` | `val_accuracy` | Kết luận |
|---|---|---|---|---|
| `train_curves_crnn_ft.png` | log (9,54 / 0,39 ≈ 24×) | train **luôn cao hơn**; epoch 20: 0,5012 vs 0,3896 (+29%) | 0% → **76,35%**, tăng 19/20 epoch | chưa overfit, **còn học được** |
| `train_curves_parseq_ft.png` | log (2,15 / 0,19 ≈ 11×) | epoch 1 train **gấp 4 lần** val; từ epoch 2 train **thấp hơn** val; epoch 7: 0,1883 vs 0,4969 | 84,26% → **89,49%** (epoch 5) → 89,14% (epoch 7) | gần bão hoà, **chớm** overfit |
| `train_curves_svtrctc.png` | log (6,20 / 0,53 ≈ 12×) | train **luôn cao hơn**; epoch 10: 0,7910 vs 0,5325 (+49%) | 0% → **71,82%**; hình thoi SWA **70,52%** | chưa overfit, còn học được |
| `train_curves_trba_ft.png` | **thường** (0,53 / 0,29 ≈ 1,8×) | train **luôn thấp hơn** val; epoch 20: 0,2938 vs 0,4639 | 84,75% (epoch 9) → **86,72%** (19) → 86,47% (20) | chưa overfit, gần bão hoà |

**1. `crnn_ft` — 20 epoch.** Hai đường loss **không bao giờ cắt nhau**: train luôn nằm trên val,
khoảng 0,10–0,12 đơn vị ở nửa sau. Đây là hệ quả của **augment + cách đo**, không phải "val dễ hơn":
CRNN không có dropout nhưng chạy BatchNorm theo thống kê batch khi train, batch chỉ 8 nên thống kê
nhiễu hơn, và loss train là trung bình cả epoch chứ không phải tại trọng số cuối. Đường `val_loss`
**giảm đơn điệu** từ 3,3840 xuống 0,3896 (thấp nhất ở epoch cuối), `val_accuracy` tăng 19/20 epoch
(chỉ epoch 17 hụt 0,03 điểm) và **+0,52 điểm ở riêng epoch 20** — chưa có điểm quay đầu, nên chưa
overfit và **còn học thêm được**. Ảnh này cũng cho thấy vì sao phải dùng thang log: nếu để thang
thường, epoch 1 (loss 9,5) sẽ ép toàn bộ 19 epoch còn lại thành một đường phẳng.

**2. `parseq_ft` — 7 epoch.** Đây là ảnh duy nhất trong 4 ảnh có **hai đường loss cắt nhau**: epoch 1
train 2,1533 > val 0,5365 (train gấp 4 lần, vì loss train là trung bình cả epoch, gồm cả những batch
đầu khi lớp ra còn đoán ngẫu nhiên, loss ≈ ln 217 ≈ 5,4), từ epoch 2 train 0,3033 < val 0,4813. Nếu
chỉ nhìn nửa phải của ảnh sẽ thấy "train tốt hơn val" — nhưng đó chỉ là chuyện bình thường của một
model pretrained học rất nhanh (84,26% ngay epoch 1). Điều **đáng chú ý** nằm ở hình dạng val:
`val_loss` đáy ở epoch 5 (0,4791) rồi **tăng** lên 0,4927 và 0,4969 (+4%) trong khi train vẫn giảm
(0,2041 → 0,1883); `val_accuracy` cũng đỉnh 89,49% ở epoch 5 rồi 89,46% và 89,14%. Đó đúng là **chiều**
của overfit, nhưng mới 2 epoch và chỉ −0,35 điểm (≈10/2.846 ảnh), chưa đạt ngưỡng 5% của luật → kết
luận "gần bão hoà, chớm overfit, chưa đủ mạnh để khẳng định". Ảnh không có hình thoi vì PARSeq
không có BatchNorm.

**3. `svtrctc` — 10 epoch, train from-scratch.** Ảnh có **hai điểm ở epoch 10**: hình tròn
**71,82%** (epoch thường) và hình thoi rỗng **70,52%** ("val (sau SWA)") — hai điểm cùng hoành độ nên
trông như một cú nhảy dọc, thực chất là **hai model khác nhau** trên cùng tập val (xem tiểu mục SWA).
Cùng với đó, ở ô loss, hình thoi nằm **trên** đường val (0,5611 so với 0,5325), tức SWA **tệ hơn**
ở cả hai thước đo trong run này. Ngoài điểm SWA, 10 epoch đều đặn: train luôn cao hơn val (epoch 10:
0,7910 vs 0,5325, +49% — model from-scratch không có pretrained nên phải học cả cách canh vị trí ký
tự, augment lại làm ảnh train khó hơn hẳn), `val_loss` giảm liên tục và `val_accuracy` vẫn tăng
(+1,33 rồi +0,74 điểm ở hai epoch cuối) → **chưa overfit, dừng vì hết ngân sách CPU chứ không phải
vì đã học xong**. Ảnh bắt đầu từ 0% ở hai epoch đầu vì CTC cần thời gian mới canh được alignment.

**4. `trba_ft` — 20 epoch (ảnh chỉ có epoch 9–20).** Ảnh **bắt đầu ở epoch 9**, không phải epoch 1:
log TensorBoard của phiên Colab đầu tiên bị mất, nên nửa đầu quá trình học (val 81,17% → 84,15%, biết
qua tên checkpoint) **không nằm trên ảnh**; đừng đọc "đường bắt đầu ở 84,75%" thành "model khởi đầu
tốt như vậy". Khác ba ảnh còn lại, ô loss dùng **thang thường** vì dải loss chỉ 1,8 lần (0,2938–0,5270)
— dấu hiệu model đã ổn định, không còn cú nhảy hàng chục lần như epoch 1 của các model kia. `train`
luôn **thấp hơn** val (epoch 20: 0,2938 vs 0,4639) nhưng `val_loss` **dao động** 0,4639–0,5270 quanh
một mức ngang, đáy ở epoch cuối; `val_accuracy` tăng chậm dần và đỉnh 86,72% ở epoch 19 rồi 86,47% ở
epoch 20. Đây là **gần bão hoà**, không phải overfit: val_loss không quay đầu đủ 2 epoch và không
vượt đáy 5%. Lượt SWA cuối bị ngắt giữa chừng nên ảnh **không có** hình thoi, checkpoint chấm test là
epoch 20.

> Chi tiết từng epoch của cả 4 run (kèm bản CRNN 8 epoch có SWA) ở các mục dưới; phần trên chỉ đọc
> những gì **nhìn thấy trên ảnh**.

#### Tổng hợp các model đã train (cập nhật 15/11/2026; bổ sung E1/E2/C 04/12/2026; C2 11/12/2026; H3/H4/H5 14/12/2026; K/T2/W1 25/12/2026)

| Model | Train | val tốt nhất | Checkpoint đem chấm test | Test US | Test VN: bỏ hoa/thường (strict) | Đường cong |
|---|---|---|---|---|---|---|
| `parseq_ft` | 7 epoch, CPU, 7,3 giờ | **89,49%** (epoch 5) | epoch 6 (val 89,46%) | **88,7%** | **41,05%** (27,60%) | gần bão hoà, chưa rõ overfit |
| `trba_ft` | 20 epoch, Colab GPU T4, 4 phiên | **86,72%** (epoch 19) | epoch 20 (val 86,47%) | **84,2%** | **36,05%** (23,85%) | chưa overfit, gần bão hoà |
| `crnn_ft` | 20 epoch, CPU, train lại từ đầu (epoch 16–20 batch 8) | **76,35%** (epoch 20) | epoch 20 (val 76,35%) | **74,9%** | **28,55%** (19,40%) | chưa overfit, còn học được |
| `crnn_ft` (bản 8 epoch, 04/11) | 8 epoch, CPU, 2,5 giờ | 74,07% (epoch 8) | epoch 8 (val 74,07%) | 73,0% | 27,0% (18,3%) | chưa overfit; giữ để so sánh với bản 20 epoch |
| `svtrctc` | 10 epoch, CPU, 2,7 giờ, train từ đầu | 71,82% (epoch 10) | model sau SWA (val 70,52%) | 69,4% | 16,40% (11,40%) | chưa overfit, còn học được |
| `crnn` E1 (`2026-12-02_01-41-04`) | 50 epoch, CPU, from-scratch (có resume sau mất điện) | **82,33%** (epoch 50, sau SWA; đỉnh trước SWA 82,26%) | epoch 50 model sau SWA (val 82,33%) | **80,96%** | **29,25%** (20,00%), zero-shot n=2.000 | gần bão hoà, chưa rõ overfit; val đi ngang sau ~epoch 32 |
| `crnn_mix` E2 1b (`2026-12-03_12-00-03`) | 30 epoch, CPU, from-scratch US+VN mix | **74,14%** (epoch 30, sau SWA; đỉnh trước SWA 73,98% @ epoch 24) | epoch 30 model sau SWA (val 74,14%) | **74,53%** | **25,00%** (17,80%), in-domain VN 500 mẫu 1b | gần bão hoà, chưa rõ overfit; val trộn 2.846 US + 500 VN |
| `parseq_ft_vn_c` (nhánh C) | 30 epoch, PARSeq pretrained fine-tune trên 1.000 VN 1b | **37,56%** (epoch 9, val chỉ VN) | best theo val VN: epoch 9 (37,56%); last: epoch 23 (37,06%) | 84,44% (best) / 82,44% (last) | 39,20% (26,40%) best / 39,00% (27,20%) last, in-domain 500 | gần như phẳng; `val_loss` giảm đều nhưng `val_accuracy` không tăng rõ (xem mục 1.4) |
| `parseq_ft_vn_c_hoa` (C2a) | 30 epoch, như C nhưng nhãn VN train/val viết HOA (giữ dấu) | **52,54%** (epoch 9, val VN viết HOA) | best = last: epoch 9 | 88,72% | 40,60% (26,80%), in-domain 500 | phẳng từ epoch 2 (khoảng 52%) |
| `parseq_ft_vn_c_hoa_us788` (C2b) | 60 epoch, như C2a, trộn thêm 788 mẫu US | **53,05%** (epoch 8, val VN viết HOA) | best: epoch 8; last: epoch 12 (52,28%) | 88,90% (best và last) | 41,40% (27,60%) best / 41,20% (27,00%) last, in-domain 500 | phẳng 51–53% suốt 60 epoch |
| `parseq_ft_vn_upper` (H3) | 30 epoch, như C2a nhưng batch 16 | **52,28%** (epoch 28, val VN viết HOA) | best = last: epoch 28 | 88,65% | 40,40% (26,60%), in-domain 500 | phẳng 51–52% suốt 30 epoch (mục 2.7) |
| `parseq_ft_logo5k` (H4) | 15 epoch, train tiếp `parseq_ft` trên 51.230 US + 2.751 logo US mới, có resume | **90,65%** (epoch 12, cùng val US với `parseq_ft`) | best: epoch 12; last: epoch 14 (90,62%) | **90,17%** (best) / 90,24% (last) | chưa chấm | `val_accuracy` tăng chậm 89,67% → 90,65%; `val_loss` thấp nhất ở epoch đầu rồi tăng 7% (mục 2.7) |
| `parseq_ft_vn_ip5` (H5) | 30 epoch, fine-tune trên 1.864 mẫu IP Vietnam crawl thêm, batch 16 | **62,23%** (epoch 11, val H5 233 mẫu) | best: epoch 11; last: epoch 13 | 88,76% (best) / 88,80% (last) | chưa chấm trên VN 500; test riêng H5 (233 mẫu) 56,22% | phẳng 61–62% ngay từ epoch đầu (mục 2.7) |
| `captcha_ctc` (K) | 20 epoch, CPU, 3 giờ 6 phút, train từ đầu chỉ trên US; từ epoch 5 dùng `lmdb_cap2048` sau 2 lần OOM | **77,13%** (epoch 19, val US) | best = last: epoch 19 | 76,12% | 18,55% (12,90%), zero-shot n=2.000 | val tăng vọt ở epoch 5–6 rồi gần bão hoà; `val_loss` vẫn giảm tới cuối (mục 2.8) |
| `parseq_ft_synth` (T2) | 2 epoch, CPU, 3 giờ 39 phút, train tiếp `parseq_ft` trên 51.230 US + 20.000 ảnh chữ Việt tổng hợp | **89,04%** (epoch 1, val US) | best = last: epoch 1 | 88,76% | 41,35% (27,85%), zero-shot với ảnh VN thật, n=2.000 | 2 điểm, chưa đủ kết luận; loss train còn giảm (mục 2.8) |
| `parseq_ft_wipo` (W1) | 3 epoch, CPU, 6 giờ 57 phút, train tiếp `parseq_ft` trên 60.000 ảnh WIPO + 20.000 US | **85,49%** (epoch 2, val gộp 2.846 US + 394 VN) | best = last: epoch 2 | **89,08%** | **47,05%** (31,75%), n=2.000 cùng nguồn WIPO với dữ liệu train; VN 500: **47,80%** (32,20%) | `val_loss` đi ngang, loss train còn giảm (mục 2.8) |

Test US: 2.847 ảnh. Test VN: 2.000 ảnh (E2 và C: 500 ảnh test 1b), **chưa duyệt tay** nhãn. Val của W1 gộp US với VN nên không so trực tiếp với val US của `parseq_ft`. W1 không còn là zero-shot với VN; caveat ở mục 2.8. Sửa 11/12/2026: ô C last bỏ hoa/thường trước ghi nhầm 39,60%, đúng là 39,00% (`eval_last_test_vn.summary.json`). Cũng sửa 11/12/2026: `last.ckpt` của C là epoch 23 (val 37,06%), không phải epoch 29 (36,55%). Với C, C2 và H3–H5, epoch ghi theo tên file checkpoint, đếm từ 0; đồ thị `train_curves` đếm từ 1. Val của C2 và H3 chấm trên nhãn VN đã viết HOA, không so trực tiếp với val của C. Val của H5 là 233 mẫu IP Vietnam, khác hẳn val của C/C2/H3.

#### Đường cong E1 / E2 / C (bổ sung 04/12/2026)

Các hình dưới đây sinh từ log TensorBoard bằng `python -m trademark_ocr.train_curves --runs <thư mục run> --models crnn,crnn_mix,parseq_ft_vn_c --out-dir reports/figures/e1_e2_c` (số liệu đi kèm: `reports/figures/e1_e2_c/train_curves.md`). Đây là hình bổ sung; các hình/bảng cũ ở mục 2.5 giữ nguyên.

**E1 — `crnn` from-scratch (`2026-12-02_01-41-04`, 50 epoch, 51 điểm đo).**

![Đường cong huấn luyện E1 crnn](reports/figures/e1_e2_c/train_curves_crnn.png)

- Dữ kiện: run có 4 file TensorBoard event (có resume sau mất điện). `train_curves` nối các điểm theo thứ tự bước; bảng số liệu cho thấy vùng bước lặp lại quanh epoch 43–49 trước điểm cuối epoch 50 (dấu vết của lần resume), nên đường cong cần được đọc có lưu ý đó.
- Dữ kiện: `val_accuracy` tăng nhanh ở các epoch đầu rồi đi ngang sau khoảng epoch 32 (đỉnh trước SWA 82,26%; sau SWA epoch 50 đạt 82,33%). `val_loss` thấp nhất ở epoch 32 (0,3669), epoch cuối 0,3770 (+2,7%) — chưa vượt ngưỡng 5%.
- Nhận định: xu hướng phù hợp với "gần bão hoà, chưa rõ overfit"; điểm cuối cao hơn là do bước SWA cuối (cập nhật BatchNorm), không phải do học thêm bình thường.

**E2 — `crnn_mix` US+VN 1b (`2026-12-03_12-00-03`, 30 epoch, 31 điểm đo).**

![Đường cong huấn luyện E2 crnn_mix](reports/figures/e1_e2_c/train_curves_crnn_mix.png)

- Dữ kiện: `val` của E2 là tập trộn **2.846 US + 500 VN** (VN hiệu dụng 394/500 sau lọc >25 ký tự), nên `val_loss`/`val_accuracy` trên hình phản ánh chủ yếu phần US của tập val; chất lượng VN in-domain được chấm riêng ở bảng test 500 mẫu.
- Dữ kiện: `val_accuracy` 0% ở epoch 1–2 rồi tăng dần, đỉnh trước SWA 73,98% (epoch 24), sau SWA epoch 30 đạt 74,14%. `val_loss` thấp nhất ở epoch 22 (0,6725), epoch cuối 0,7141 (+6,2%).
- Nhận định: đường cong cho thấy mô hình vẫn cải thiện trên val trộn đến cuối run, nhưng mức val (≈74%) thấp hơn E1 (≈82%) trên cùng kiểu val (chủ yếu US); đây là dữ kiện phù hợp với việc pha VN và đổi phân phối train, chưa đủ để kết luận nguyên nhân đơn lẻ.
- Tiêu đề ảnh ghi "chưa xong hoặc đang train" là sai nhãn: `train_curves` chỉ ghi "train xong" khi thư mục run có file đánh dấu `DONE`, mà run E2 không có file này. Log có đủ 30 epoch và điểm sau SWA, tức run đã xong (bổ sung 14/12/2026).

**C — `parseq_ft_vn_c` fine-tune VN 1b (`2026-12-03_17-56-38`, 30 epoch, 30 điểm đo).**

![Đường cong huấn luyện C parseq_ft_vn_c](reports/figures/e1_e2_c/train_curves_parseq_ft_vn_c.png)

- Dữ kiện: tập val của C chỉ gồm mẫu VN dùng được (**394 mẫu** sau lọc độ dài/ký tự). `val_accuracy` gần phẳng: 36,04% (epoch đầu) → 37,56% (epoch 9 theo tên file checkpoint, đỉnh) → 36,55% (epoch cuối). `val_loss` giảm từ 4,5234 xuống 3,1917 (thấp nhất 3,1848 ở epoch 28).
- Dữ kiện: đồ thị C **không có** điểm "sau SWA" (không có hình thoi); `reports/figures/e1_e2_c/train_curves.json` không đánh dấu điểm SWA nào cho C. parseq bắt đầu lấy trung bình trọng số SWA từ 75% số epoch (`swa_epoch_start = 0.75` trong `third_party/parseq/train.py`, tức khoảng epoch 23 của 30), nhưng PARSeq không có BatchNorm nên Lightning không chạy thêm lượt đánh giá sau SWA, giống `parseq_ft`. Sửa 11/12/2026: bản trước ghi nhầm có hình thoi "sau SWA" từ khoảng epoch 22. Val ở các epoch thuộc giai đoạn SWA vẫn đo trên trọng số đang train, không phải trọng số trung bình.
- Nhận định: `val_loss` giảm trong khi `val_accuracy` không tăng rõ là dấu hiệu cần đọc thận trọng (loss và exact-match đo hai thứ khác nhau; val VN nhỏ 394 mẫu nên dao động nhỏ cũng khó diễn giải). Không suy ra overfit hay cải thiện chỉ từ một trong hai đường.

#### Đường cong C2a / C2b (bổ sung 14/12/2026)

Sinh bằng `python -m trademark_ocr.train_curves --runs data/runs --models parseq_ft_vn_c_hoa,parseq_ft_vn_c_hoa_us788 --out-dir reports/figures/c2` (số liệu đi kèm: `reports/figures/c2/train_curves.md`). Đồ thị đếm epoch từ 1, nên lớn hơn epoch trong tên file checkpoint 1 đơn vị. Val của C2 là 394 mẫu VN dùng được, nhãn viết HOA; một mẫu tương ứng 0,25 điểm.

**C2a — `parseq_ft_vn_c_hoa` (`2026-12-11_10-27-23`, 30 epoch).**

![Đường cong huấn luyện C2a parseq_ft_vn_c_hoa](reports/figures/c2/train_curves_parseq_ft_vn_c_hoa.png)

- Dữ kiện: `val_accuracy` 50,76% sau epoch đầu, cao nhất 52,54% (epoch 10 trên đồ thị, tức checkpoint epoch 9), cuối 52,03%; cả quãng chỉ chênh 7 mẫu. `val_loss` giảm từ 2,2328 xuống thấp nhất 1,9822 (epoch 15) rồi đi ngang (cuối 2,0042).
- Nhận định: gần bão hoà ngay từ vài epoch đầu, chưa rõ overfit.

**C2b — `parseq_ft_vn_c_hoa_us788` (`2026-12-11_11-20-19`, 60 epoch, trộn 788 mẫu US).**

![Đường cong huấn luyện C2b parseq_ft_vn_c_hoa_us788](reports/figures/c2/train_curves_parseq_ft_vn_c_hoa_us788.png)

- Dữ kiện: `val_accuracy` 50,76% sau epoch đầu, cao nhất 53,05% (epoch 9 trên đồ thị, tức checkpoint epoch 8), sau đó dao động 51–53% đến hết 60 epoch (cuối 52,03%). `val_loss` thấp nhất 2,0224 ở epoch 9 rồi tăng 6% tới 2,1531 ở epoch 60, trong khi loss train vẫn giảm (0,5942 → 0,4232).
- Nhận định: theo `val_loss` có dấu hiệu overfit sau khoảng epoch 9, nhưng `val_accuracy` gần như không đổi. Thêm epoch không giúp, khớp với kết luận ở mục 1.4.
- Trên ảnh C2b, chú thích "train/val" ở góc trên bên phải đè lên nhãn cuối đường val. Đây là lỗi trình bày của `train_curves`, không ảnh hưởng số liệu.

**Checkpoint đem chấm test** là file `checkpoints/last.ckpt` của run. Với Lightning 2.6, file này chỉ
được ghi lại ở epoch có checkpoint lọt **top-3 theo val_accuracy**, nên nó là "epoch gần nhất lọt
top-3", không nhất thiết là epoch cuối hay epoch tốt nhất. Cột "Checkpoint đem chấm test" ghi epoch
thật sự được chấm. Chọn checkpoint chỉ dựa trên tập val, không nhìn tập test.

Bổ sung 11/12/2026, kiểm lại bằng epoch đọc trong các file `last.ckpt` và code Lightning 2.6.6
(`model_checkpoint.py`):

- Lightning chỉ ghi `last.ckpt` cùng lúc với một bản top-3. Nếu các epoch cuối không lọt top-3 thì
  lúc kết thúc train cũng không ghi thêm. Vì vậy "C last" là epoch 23 (không phải 29), C2a last trùng
  best (epoch 9), C2b last là epoch 12 (không phải 59).
- Với PARSeq (không có BatchNorm), trọng số trung bình SWA chỉ được chép vào model lúc kết thúc train
  và không được ghi ra file checkpoint nào. `last.ckpt` có lưu trung bình SWA tính đến epoch của nó,
  nhưng nằm trong trạng thái callback, còn `evaluate` chỉ nạp trọng số model. Nghĩa là chưa run PARSeq
  nào trong báo cáo được chấm trên trọng số SWA.
- Với C và C2, kết quả chính lấy theo checkpoint val tốt nhất (`pick_ckpt.json`), nên không bị ảnh
  hưởng. Dòng "last" chỉ để đối chiếu, không đại diện cho cuối quá trình train.

#### CRNN fine-tune (`crnn_ft`) — 20 epoch, train lại từ đầu trên CPU, 07–08/11/2026

![Đường cong huấn luyện crnn_ft](reports/figures/train_curves_crnn_ft.png)

| epoch | loss train | val_loss | val_accuracy (%) | val 1−NED (%) | ghi chú |
|---|---|---|---|---|---|
| 1 | 9,5351 | 3,3840 | 0,00 | 0,00 | lớp ra vừa khởi tạo lại cho 217 ký tự |
| 2 | 2,9972 | 1,7728 | 0,46 | 42,34 | |
| 3 | 1,2300 | 0,7039 | 55,45 | 84,01 | |
| 4 | 0,8218 | 0,5779 | 63,28 | 86,25 | |
| 5 | 0,7191 | 0,5244 | 66,27 | 87,29 | |
| 6 | 0,6644 | 0,4916 | 68,66 | 87,81 | |
| 7 | 0,6290 | 0,4690 | 70,38 | 88,39 | |
| 8 | 0,6042 | 0,4542 | 71,01 | 88,66 | |
| 9 | 0,5845 | 0,4448 | 71,86 | 88,93 | |
| 10 | 0,5689 | 0,4352 | 72,77 | 89,21 | |
| 11 | 0,5596 | 0,4276 | 73,08 | 89,38 | |
| 12 | 0,5476 | 0,4238 | 73,23 | 89,36 | |
| 13 | 0,5391 | 0,4197 | 73,82 | 89,59 | |
| 14 | 0,5359 | 0,4164 | 74,21 | 89,68 | |
| 15 | 0,5324 | 0,4144 | 74,35 | 89,73 | |
| 16 | 0,5386 | 0,4119 | 74,49 | 89,67 | từ đây: SWA, batch 8 |
| 17 | 0,5334 | 0,4075 | 74,46 | 89,79 | |
| 18 | 0,5241 | 0,4034 | 75,33 | 89,86 | |
| 19 | 0,5076 | 0,3950 | 75,83 | 90,01 | |
| 20 | 0,5012 | **0,3896** | **76,35** | 90,27 | tốt nhất |

**Nhận xét:**

1. **Chưa overfit, vẫn chưa bão hoà.** val_loss giảm liên tục tới epoch 20 và val_accuracy vẫn tăng
   (+0,5 điểm ở epoch cuối). So với bản 8 epoch (74,07%, bên dưới), 20 epoch được thêm **2,3 điểm**
   val.
2. **Đây là train lại từ đầu, không phải `--continue`** (mục 2.6): máy CPU dùng để train không có
   checkpoint 8 epoch. Máy đó yếu (thiếu RAM), tiến trình bị kill 5 lần và được train tiếp từ
   checkpoint mỗi lần ([`docs/nhat_ky_chay.md`](docs/nhat_ky_chay.md), lần 4).
3. **Batch không đồng nhất:** epoch 1–15 batch 16, epoch 16–20 batch 8 (đổi để đỡ tốn RAM). Từ
   epoch 16 SWA giữ learning rate cố định, nên việc đổi batch không làm lệch lịch learning rate, nhưng
   đây không phải một lần train "sạch" với một batch duy nhất.
4. **Khởi đầu chậm hơn bản 8 epoch** (epoch 2: 0,5% so với 60,9%): parseq nhân learning rate với
   batch/256, nên batch 16 có learning rate đỉnh nhỏ hơn 4 lần so với batch 64.
5. **Test:** US **74,9%** (val 76,35% của checkpoint, chênh 1,5 điểm), VN **28,6%** bỏ hoa/thường (strict 19,4%). So với bản 8 epoch (US 73,0%, VN 27,0% bỏ hoa/thường), 12 epoch thêm được **+1,9 điểm US** và **+1,6 điểm VN** (strict +1,1). Chi tiết ở mục 2.4.

##### Bản 8 epoch (04/11/2026, batch 64) — giữ để so sánh

| epoch | loss train | val_loss | val_accuracy (%) | val 1−NED (%) | ghi chú |
|---|---|---|---|---|---|
| 1 | 6,8885 | 2,5449 | 0,00 | 5,30 | lớp ra vừa khởi tạo lại cho 217 ký tự |
| 2 | 1,3157 | 0,6365 | 60,93 | 85,74 | |
| 3 | 0,7338 | 0,5189 | 67,64 | 87,49 | |
| 4 | 0,6431 | 0,4765 | 70,48 | 88,59 | |
| 5 | 0,6020 | 0,4575 | 71,61 | 88,86 | |
| 6 | 0,5769 | 0,4456 | 72,63 | 89,08 | |
| 7 | 0,5632 | 0,4354 | 73,05 | 89,35 | |
| 8 | 0,5503 | **0,4254** | **74,07** | 89,52 | tốt nhất, checkpoint dùng để test |
| 8 (SWA) | — | 0,4445 | 72,59 | 89,10 | model sau khi gộp trọng số SWA |

**Nhận xét (bản 8 epoch):**

1. **Chưa overfit.** val_loss giảm liên tục tới epoch cuối (0,4254 là mức thấp nhất) và
   val_accuracy vẫn tăng (73,05% → 74,07% ở epoch cuối). Model **chưa bão hoà**: dừng ở 8 epoch là
   do ngân sách 3 giờ CPU, không phải vì đã học xong. Bản 20 epoch ở trên xác nhận điều này.
2. Mức tăng mỗi epoch giảm dần (+6,7 → +2,8 → +1,1 → +1,0 → +0,4 → +1,0 điểm %), nên train thêm có
   lẽ chỉ được vài điểm %.
3. Epoch 1 có accuracy 0%: lớp ra được khởi tạo lại cho bảng 217 ký tự tiếng Việt. Từ epoch 2 trở đi
   phần trọng số pretrained mới phát huy tác dụng.
4. Điểm "SWA" (Stochastic Weight Averaging, lấy trung bình trọng số 2 epoch cuối) được đo sau khi
   train xong. Ở đây nó kém epoch 8 (72,59% so với 74,07%). Lightning không ghi checkpoint cho điểm
   này, nên checkpoint dùng để test (`last.ckpt`) là epoch 8.
5. Kết quả test của checkpoint này (`docs/nhat_ky_chay.md`, lần 1): test US **73,0%** (sát val 74,1%, tức val đại diện
   tốt cho test cùng nguồn); test VN 27,0% bỏ hoa/thường (18,3% strict). Mức sụt US→VN là do khác miền dữ liệu (chữ có dấu,
   nhãn viết thường, kiểu chữ), **không** phải overfit. Overfit chỉ đo được trên dữ liệu cùng phân
   bố với tập train.

#### PARSeq fine-tune (`parseq_ft`) — 7 epoch trên CPU, đêm 05→06/11/2026

![Đường cong huấn luyện parseq_ft](reports/figures/train_curves_parseq_ft.png)

| epoch | loss train | val_loss | val_accuracy (%) | val 1−NED (%) | ghi chú |
|---|---|---|---|---|---|
| 1 | 2,1533 | 0,5365 | 84,26 | 94,47 | lớp ra vừa khởi tạo lại cho 217 ký tự |
| 2 | 0,3033 | 0,4813 | 87,81 | 95,60 | |
| 3 | 0,2492 | 0,4797 | 88,65 | 95,97 | |
| 4 | 0,2224 | 0,4792 | 89,39 | 96,18 | |
| 5 | 0,2041 | **0,4791** | **89,49** | 96,28 | tốt nhất (cả val_loss lẫn val_accuracy) |
| 6 | 0,1963 | 0,4927 | 89,46 | 96,23 | checkpoint dùng để test |
| 7 | 0,1883 | 0,4969 | 89,14 | 96,23 | |

**Nhận xét:**

1. **Gần bão hoà, mới chớm dấu hiệu overfit, chưa đủ để kết luận.**
   - Từ epoch 4, val_accuracy chỉ dao động trong khoảng 89,1–89,5%.
   - val_loss thấp nhất ở epoch 5 (0,4791), rồi tăng 4% trong 2 epoch cuối, trong khi loss train
     vẫn giảm (0,204 → 0,188). Đó đúng là chiều của overfit.
   - Nhưng mức tăng chưa tới ngưỡng 5% của luật, và val_accuracy chỉ giảm 0,35 điểm (khoảng 10
     trên 2.846 ảnh).
   - Kết luận: train thêm với cùng dữ liệu khó cải thiện, nên **không** train thêm parseq_ft.
2. **Học rất nhanh:** đạt 84,3% ngay sau epoch 1, trong khi crnn_ft ở epoch 1 là 0%. Loss train
   epoch 1 (2,15) cao hơn hẳn val_loss vì nó là trung bình cả epoch, gồm cả những bước đầu khi lớp ra
   còn đoán ngẫu nhiên (loss 5,39 = ln 217).
3. **Vì sao lần train trước (2 epoch, 04→05/11) không học được.**
   - Cùng cấu hình, cùng trọng số khởi tạo: lần trước sau 1.602 bước val vẫn 0%, lần này sau 801
     bước đã 84,3%.
   - Trong epoch đầu, hai lần chỉ khác độ dài lịch learning rate OneCycle (tính theo tổng số epoch).
     Lần trước, learning rate lên đỉnh ở bước 120, khi lớp ra còn đoán ngẫu nhiên (loss ~5,3). Lần
     này lên đỉnh ở bước 420, khi loss đã 1,23.
   - Giả thuyết: learning rate cao quá sớm làm hỏng phần trọng số pretrained. Chưa kiểm chứng bằng
     thí nghiệm đối chứng; số liệu từng bước ở
     [`docs/nhat_ky_chay.md`](docs/nhat_ky_chay.md), lần 2.
4. **Checkpoint dùng để test là epoch 6** (89,46%), không phải epoch 7. Epoch 7 (89,14%) không lọt
   top-3 nên Lightning không ghi lại `last.ckpt`. Chênh lệch với epoch tốt nhất (89,49%) không đáng
   kể.
5. **Không có điểm SWA trên đồ thị.** PARSeq không có BatchNorm, nên Lightning không chạy lượt đánh
   giá thêm cho model sau SWA. Model đó cũng không được lưu, và không được đem chấm.
6. **Test:** US 88,7%, sát val 89,5%. VN 41,05% bỏ hoa/thường (strict 27,6%): tốt nhất trong các model đã
   train. Tuy vậy, trên 558 nhãn VN có dấu chỉ đọc đúng 2 nhãn (0,4%), vì dữ liệu train USPTO gần
   như không có chữ có dấu.

#### SVTR-CTC (`svtrctc`) — 10 epoch trên CPU, train từ đầu, 06/11/2026

![Đường cong huấn luyện svtrctc](reports/figures/train_curves_svtrctc.png)

| epoch | loss train | val_loss | val_accuracy (%) | val 1−NED (%) | ghi chú |
|---|---|---|---|---|---|
| 1 | 6,1960 | 3,4441 | 0,00 | 0,00 | khởi tạo ngẫu nhiên, không có pretrained |
| 2 | 3,3263 | 2,4724 | 0,74 | 36,34 | |
| 3 | 2,0051 | 0,8851 | 50,46 | 78,45 | |
| 4 | 1,3090 | 0,7054 | 61,38 | 82,25 | |
| 5 | 1,1181 | 0,6392 | 64,86 | 83,77 | |
| 6 | 0,9806 | 0,5984 | 68,13 | 84,32 | |
| 7 | 0,8959 | 0,5807 | 69,22 | 84,93 | |
| 8 | 0,8486 | 0,5627 | 69,75 | 85,10 | |
| 9 | 0,8139 | 0,5439 | 71,08 | 86,08 | |
| 10 | 0,7910 | **0,5325** | **71,82** | 85,93 | tốt nhất |
| 10 (SWA) | — | 0,5611 | 70,52 | 85,36 | model sau SWA; checkpoint dùng để test |

**Nhận xét:**

1. **Chưa overfit, chưa bão hoà.** val_loss giảm liên tục tới epoch cuối, và val_accuracy vẫn tăng
   (+1,3 rồi +0,7 điểm ở hai epoch cuối). Dừng ở 10 epoch là do ngân sách 3 giờ CPU còn lại của đêm.
   Có thể train thêm bằng cơ chế ở mục 2.6.
2. **Khởi đầu chậm:** hai epoch đầu gần 0%, epoch 3 mới vọt lên 50%. Đây là model duy nhất train từ
   đầu, không có trọng số pretrained, và loss CTC thường cần một thời gian trước khi canh được vị trí
   ký tự.
3. **Checkpoint dùng để test là model sau SWA** (70,52%), kém epoch 10 khoảng 1,3 điểm val.
   - Sau epoch cuối, Lightning chạy thêm một lượt qua tập train để tính lại BatchNorm cho model SWA.
     Lượt này được ghi thành checkpoint, và lọt top-3 vì hơn epoch 8 (69,75%).
   - Hệ quả: số test của svtrctc có thể thấp hơn một chút so với nếu chấm epoch 10.
4. **Test:** US 69,4%, VN 16,4% bỏ hoa/thường (strict 11,4%): thấp nhất trong bốn model. Kém rõ nhất ở nhãn
   có hình vẽ (`design_with_words`, US: 3,3% so với 15,6% của crnn_ft và 40,9% của parseq_ft).
5. **Đồ thị đủ 10 epoch** sau khi bổ sung `events.out.tfevents.*` từ máy train ngày 15/11. Không có
   log này thì `train_curves` bỏ qua svtrctc; số val theo epoch vẫn đối chiếu được với
   [`docs/nhat_ky_chay.md`](docs/nhat_ky_chay.md).

#### TRBA fine-tune (`trba_ft`) — 20 epoch trên Colab GPU T4, 05–07/11/2026

![Đường cong huấn luyện trba_ft](reports/figures/train_curves_trba_ft.png)

| epoch | loss train | val_loss | val_accuracy (%) | val 1−NED (%) | ghi chú |
|---|---|---|---|---|---|
| 6 | — | — | 81,17 | 92,70 | chỉ biết qua tên checkpoint (thiếu log phiên 1) |
| 7 | — | — | 82,22 | 93,10 | như trên |
| 8 | — | — | 84,15 | 93,39 | như trên |
| 9 | 0,3649 | 0,4863 | 84,75 | 93,62 | |
| 10 | 0,3529 | 0,5270 | 84,68 | 93,64 | |
| 11 | 0,3430 | 0,4750 | 85,14 | 93,61 | |
| 12 | 0,3284 | 0,4677 | 85,84 | 93,88 | |
| 13 | 0,3200 | 0,4930 | 85,59 | 93,78 | |
| 14 | 0,3125 | 0,5033 | 85,87 | 94,00 | |
| 15 | 0,3058 | 0,5045 | 86,05 | 94,02 | |
| 16 | 0,3036 | 0,4775 | 86,19 | 94,06 | từ đây: SWA |
| 17 | 0,3000 | 0,4756 | 86,30 | 93,96 | |
| 18 | 0,2995 | 0,4842 | 86,26 | 94,03 | |
| 19 | 0,2952 | 0,4730 | **86,72** | 93,99 | tốt nhất |
| 20 | 0,2938 | **0,4639** | 86,47 | 93,88 | checkpoint dùng để test (`last.ckpt`) |

**Nhận xét:**

1. **Chưa overfit, gần bão hoà.** val_loss dao động trong khoảng 0,46–0,53 nhưng thấp nhất ở epoch
   cuối, trong khi loss train giảm đều. val_accuracy chỉ còn tăng khoảng 0,2 điểm mỗi epoch ở cuối.
2. **Train qua 4 phiên Colab** vì giới hạn tài nguyên miễn phí: hết hạn mức GPU sau epoch 8, và 3 lần
   tiến trình đọc dữ liệu bị kill vì hết RAM. Mỗi lần đều train tiếp đúng run cũ bằng `ckpt_path`
   (mục 2.6), nên lịch learning rate liền mạch như một lần train không bị ngắt.
3. **Thiếu đường cong epoch 1–8:** file log TensorBoard của phiên đầu không có trong các file mang
   về. Đồ thị bắt đầu từ epoch 9; val của epoch 6–8 lấy từ tên checkpoint dự phòng.
4. **Lượt SWA cuối không hoàn tất** (phiên cuối bị ngắt giữa lượt này), nên không có điểm "model sau
   SWA". Checkpoint dùng để test là epoch 20 (val 86,47%), kém epoch tốt nhất 0,25 điểm.
5. **Tốc độ:** khoảng 25–33 phút/epoch trên T4 (batch 64). Có lẽ khâu đọc và augment ảnh trên CPU
   của Colab mới là chỗ nghẽn, không phải GPU (chưa đo riêng).
6. **Test:** US **84,2%** (val 86,47%, chênh 2,2 điểm — bình thường), VN **36,1%** bỏ hoa/thường (strict 23,9%). Ở cả hai tập, trba_ft đứng thứ hai sau parseq_ft (88,7% / 41,05%); khoảng cách val–test của parseq_ft chỉ 0,8 điểm. Chi tiết ở mục 2.4.

**Vẽ lại / cập nhật đồ thị.** `bash scripts/06_eval.sh` (hoặc bước `eval` của
`09_full_pipeline_cpu.sh`) tự vẽ lại sau mỗi lần đánh giá. Vẽ riêng, không cần đánh giá:

```bash
python3 -m trademark_ocr.train_curves --out-dir reports/figures
# chỉ vài model:  --models crnn_ft,parseq_ft     thư mục runs khác:  --runs /đường/dẫn/runs
```

Kết quả: `reports/figures/train_curves_<model>.png`, bảng số theo epoch và kết luận ở
`reports/figures/train_curves.md` (dán thẳng vào báo cáo được), số liệu máy đọc ở `train_curves.json`.

### 2.6 Train thêm epoch từ checkpoint cũ (không train lại từ đầu)

**Vấn đề.** crnn_ft dừng ở 8 epoch khi vẫn đang tốt lên. Train lại từ đầu với 20 epoch sẽ bỏ phí 8
epoch đã có (khoảng 2,3 giờ CPU). Cơ chế "train tiếp" sẵn có của Lightning (`ckpt_path=`) chỉ áp
dụng cho lần train **bị ngắt giữa chừng**. Nó khôi phục cả lịch learning rate OneCycle, mà lịch này
đã chạy hết số bước của 8 epoch, rồi chuyển sang SWA. Kéo dài thêm epoch theo cách đó sẽ báo lỗi.

**Cách làm** (`scripts/09_full_pipeline_cpu.sh --continue`, DESIGN 16.12):

1. Tạo một run **mới**, nạp **toàn bộ** trọng số từ checkpoint cuối của run cũ (cùng kiến trúc, cùng
   bảng ký tự: nạp đủ 46/46 tensor của CRNN).
2. Tạo optimizer và lịch learning rate **mới** cho số epoch còn thiếu. Learning rate tăng lại lên
   đỉnh rồi giảm dần (kiểu *warm restart*, SGDR — Loshchilov & Hutter 2017). Vì vậy 1–2 epoch đầu
   của đợt mới val có thể chững hoặc giảm nhẹ rồi mới tăng tiếp.
3. `--max-epochs` là **tổng** số epoch. crnn_ft đã có 8, nên `--max-epochs 20` train thêm 12. Chạy
   lại đúng lệnh thì an toàn: đủ 20 thì bỏ qua; nếu bị ngắt giữa chừng thì train tiếp chính run mới.
4. Run mới ghi lại nó được train tiếp từ run nào và đã có bao nhiêu epoch trước đó. Nhờ vậy đồ thị ở
   mục 2.5 nối hai run thành một đường epoch 1 → 20, có vạch đứt ở chỗ nối.

```bash
bash scripts/09_full_pipeline_cpu.sh --from train --models crnn_ft --continue --max-epochs 20 --max-hours 8
```

**Thực tế (09/11):** máy CPU yếu hơn không có checkpoint 8 epoch, nên crnn_ft được **train lại từ
đầu 20 epoch** (mục 2.5) thay vì dùng `--continue`. Cơ chế `--continue` vẫn dùng được cho lần sau.
**Kế hoạch ban đầu:** crnn_ft 8 → 20 epoch, chạy trên một máy Ubuntu khác (yếu hơn). Từng bước, gồm cả
cách mang dữ liệu và checkpoint qua lại giữa hai máy, ở
[`docs/nhat_ky_chay.md`](docs/nhat_ky_chay.md) mục "Việc tiếp theo → 4". Kết quả cuối cùng (20 epoch, val 76,35%) đã có ở mục 2.5. svtrctc (10 epoch, chưa bão hoà) cũng có thể train thêm theo cách này.

**Phân biệt với train tiếp một run bị ngắt.** `trba_ft` trên Colab dừng ở epoch 8/20 (rồi bị ngắt
thêm 3 lần nữa trước khi xong 20 epoch) vì hết hạn mức
GPU, tức run **chưa** chạy hết lịch learning rate. Trường hợp này dùng cơ chế sẵn có
`ckpt_path=<run>/checkpoints/last.ckpt`: Lightning khôi phục trọng số, optimizer, lịch learning rate
và bộ đếm epoch, rồi chạy nốt các epoch còn lại của **chính run đó**. Về nguyên tắc, kết quả tương
đương một lần train liền mạch, chỉ khác thứ tự xáo dữ liệu. `--continue` chỉ dùng cho run đã train
**xong** như crnn_ft. Các bước làm
trên Colab ở [`docs/nhat_ky_chay.md`](docs/nhat_ky_chay.md) mục "Việc tiếp theo → 3a".

### 2.7 Thí nghiệm H3 / H4 / H5 (12/12/2026, sau checkpoint 1)

> **Tên gọi.** H3/H4/H5 đặt theo tên nhánh `exp/huong3-vn-upper`, `exp/huong4-logo-us-5k`, `exp/huong5-vn-ip-1k`. Số này **không trùng** số hướng trong `docs/hand_off_phan_tich_vn_2026-12-10.md`: H3 là biến thể của hướng 2 (C2a với batch 16), H4 là hướng 3 (thêm dữ liệu logo), H5 là hướng 4a (thêm dữ liệu VN thật).
>
> **Epoch.** Epoch trong mục này ghi theo tên file checkpoint, đếm từ 0, như C và C2. Đồ thị và bảng `train_curves` đếm từ 1, nên epoch trên đồ thị lớn hơn 1 đơn vị.
>
> **Nguồn.** Ba run chạy trên máy khác; checkpoint và LMDB không có trên máy viết báo cáo. Số liệu lấy từ `reports/huong3/`, `reports/huong4/`, `reports/huong5/` và `reports/figures/huong345/`. Các phép so từng mẫu và số strict/char trên nhãn gốc của H3 tính lại ngày 14/12/2026 từ các CSV đó, khớp mẫu theo `idx` (cột `serial_number` của CSV H3/H5 bị trống).

**Tóm tắt:**

| Thí nghiệm | Thay đổi so với mốc `parseq_ft` | Test US (2.847) | So từng mẫu US với mốc | Test VN 500 (1b): bỏ hoa/thường (strict) | So từng mẫu VN 500 với mốc |
|---|---|---:|---|---:|---|
| Mốc `parseq_ft` | — | 88,69% | — | 40,80% (26,60%) | — |
| H3 (best = last, epoch 28) | fine-tune 1.000 VN 1b, nhãn viết HOA giữ dấu, batch 16, 30 epoch | 88,65% | đúng thêm 17, sai thêm 18 (p = 1,0) | 40,40% (26,60%) | đúng thêm 5, sai thêm 7 (p ≈ 0,77) |
| H4 best (epoch 12) | train tiếp trên 51.230 US + 2.751 logo US mới, 15 epoch | **90,17%** | đúng thêm 61, sai thêm 19 (p < 0,001) | chưa chấm | — |
| H4 last (epoch 14) | như trên | 90,24% | đúng thêm 61, sai thêm 17 (p < 0,001) | chưa chấm | — |
| H5 best (epoch 11) | fine-tune 1.864 mẫu IP Vietnam crawl thêm, batch 16, 30 epoch | 88,76% | đúng thêm 12, sai thêm 10 (p ≈ 0,83) | chưa chấm | — |

- Test US: hai mức bỏ hoa/thường và strict trùng nhau. Kiểm định dấu hai phía.
- **Đọc nhanh:** H4 là thí nghiệm đầu tiên tăng US vượt biên nhiễu (+1,48 điểm, biên CI 95% khoảng ±1,3 điểm). H3 và H5 giữ US ngang mốc. Trên VN 500 chưa thí nghiệm nào vượt mốc; H4 và H5 chưa được chấm trên bộ này.

#### H3 — C2a với batch 16 (nhánh `exp/huong3-vn-upper`)

- **Cấu hình:** `configs/hydra/tm_parseq_ft_vn_upper.yaml`. Dữ liệu `data/lmdb_vn_upper`, dựng từ `data/lmdb_vn` (1.000 train / 500 val / 500 test 1b), nhãn viết HOA, giữ dấu. Khởi tạo từ `parseq_ft` gốc (`2026-11-05_20-59-08/checkpoints/last.ckpt`), chọn checkpoint theo val VN, 30 epoch, batch 16. Run `parseq_ft_vn_upper/2026-12-11_00-05-04`.
- **Khác C2a duy nhất ở batch** (16 thay vì 64): cùng dữ liệu, cùng khởi tạo, cùng số epoch.
- **Val VN** (394 mẫu dùng được, nhãn viết HOA): 51,02% sau epoch đầu, cao nhất 52,28% (epoch 25, 26 và 28), cuối 51,78%. Cả quãng chỉ chênh 5 mẫu. Checkpoint chọn là epoch 28. `last.ckpt` cũng là epoch 28, vì epoch 29 không lọt top-3; kết quả chấm best và last trùng nhau hoàn toàn.
- **Test:** chấm trên bản test 1b có nhãn viết HOA (`test_vn_1b_upper`). Khớp theo `idx`, cả 500 nhãn trùng nhãn gốc sau khi viết HOA, nên accuracy trên bản này chính là accuracy bỏ hoa/thường trên nhãn gốc.

| Checkpoint | Test US: exact / char | Test VN 500: bỏ hoa/thường (strict) / char | Trên 389 mẫu chấm được (bỏ hoa/thường) |
|---|---:|---:|---:|
| best = last (epoch 28) | 88,65% / 94,08% | 40,40% (26,60%) / 35,52% | 51,93% |

- **So từng mẫu trên VN 500 (bỏ hoa/thường):** so với mốc đúng thêm 5, sai thêm 7 (p ≈ 0,77); so với C2a đúng thêm 2, sai thêm 3 (p = 1,0); so với C2b best đúng thêm 1, sai thêm 6 (p ≈ 0,13).
- **Nhận định:** đổi batch 64 → 16 không làm thay đổi kết quả. Điều này phù hợp với nhận định ở `docs/hand_off_phan_tich_vn_2026-12-10.md` (phần sửa hướng 2): parseq nhân `lr` theo `batch/256`, nên batch nhỏ cho nhiều bước hơn nhưng mỗi bước nhỏ hơn, tổng mức học gần như không đổi.

#### H4 — thêm 2.751 logo US mới (nhánh `exp/huong4-logo-us-5k`)

- **Dữ liệu thêm:** crawl USPTO trong khoảng 01/01/2024–10/12/2026, chỉ lấy nhãn có hình (`--drawing-codes 3,5`), tối đa 5.000 dòng, xáo với seed 1111; tải được 3.290 ảnh vào `data/raw/images_us_logo5k/`. Bỏ các mẫu trùng `serial_number` hoặc trùng nhãn với bộ US hiện có, còn 2.751 mẫu mới.
- **LMDB:** `data/lmdb_logo5k`. Train = 51.230 US cũ + 2.751 logo mới = 53.981 mẫu. Val giữ nguyên 2.846 mẫu US cũ, nên val của H4 so trực tiếp được với val của `parseq_ft`.
- **Quá trình train:** `configs/hydra/tm_parseq_ft_logo5k.yaml`, khởi tạo từ `parseq_ft` gốc, 15 epoch, run `parseq_ft_logo5k/2026-12-12_11-19-21`.
  - Lần thử đầu hết RAM ngay epoch 0 (ghi ở commit `0ec31c6`).
  - Lần chạy lại dừng sau epoch 4 vì giới hạn thời gian 10 giờ.
  - Epoch 5–14 chạy tiếp trong cùng run bằng `scripts/05_train.sh ... --resume <last.ckpt>`; cờ `--resume/--ckpt-path` thêm ở commit `f4f0957`. Cách này khôi phục cả optimizer và lịch learning rate (mục 2.6), nên tương đương một lần train liền mạch, chỉ khác thứ tự xáo dữ liệu.
- **Val US:** 89,67% sau epoch đầu, cao nhất 90,65% (epoch 12), cuối 90,62% (epoch 14). `parseq_ft` gốc đạt 89,49% trên cùng tập val. `last.ckpt` là epoch 14, tức epoch cuối; điều này suy ra từ log theo quy tắc top-3 ở mục 2.5 và khớp với ghi chép của người chạy.

| Checkpoint | Test US: exact / char | CER | 1−NED |
|---|---:|---:|---:|
| Mốc `parseq_ft` | 88,69% / 94,18% | 5,82% | 95,74% |
| H4 best (epoch 12) | 90,17% / 95,14% | 4,86% | 96,38% |
| H4 last (epoch 14) | 90,24% / 95,18% | 4,82% | 96,43% |

- Sửa 14/12/2026: bản trước ghi 1−NED của mốc là 96,43%; `reports/parseq_ft_us.summary.json` cho 95,74%. Vậy H4 cũng tăng 1−NED khoảng 0,6–0,7 điểm.
- **So từng mẫu với mốc:** best đúng thêm 61, sai thêm 19; last đúng thêm 61, sai thêm 17 (cả hai p < 0,001). Mức tăng +1,48 đến +1,55 điểm vượt biên CI 95% khoảng ±1,3 điểm của 2.847 mẫu.
- **Theo `drawing_kind`** (H4 best so với mốc):

| Loại hình | Số mẫu | Mốc | H4 best | Đúng thêm / sai thêm |
|---|---:|---:|---:|---|
| `design_with_words` (logo/chữ kèm hình) | 418 | 40,9% | 46,7% | 36 / 12 (p < 0,001) |
| `standard_character` (chữ đánh máy) | 2.288 | 98,3% | 99,1% | 20 / 2 (p < 0,001) |
| `stylized_words` (chữ cách điệu) | 112 | 67,9% | 67,9% | 5 / 5 |
| `typeset_old` | 29 | 96,6% | 96,6% | 0 / 0 |

- **Nhận định:** phần lớn mức tăng nằm ở nhóm logo, đúng nhóm dữ liệu được thêm. Nhóm chữ cách điệu không đổi. Mỗi cấu hình chạy một lần, chưa lặp seed.
- **Chưa có:** kết quả trên VN. Mục đích thêm logo là để giúp VN, vì ảnh VN phần lớn là logo, nên đây là lượt chấm cần làm tiếp.

#### H5 — thêm 1.864 mẫu IP Vietnam (nhánh `exp/huong5-vn-ip-1k`)

- **Dữ liệu:**
  - Crawl 3.000 đơn từ IP Vietnam (WIPO Publish) bằng `crawl_ip_vietnam.py`, ghi vào thư mục tạm để không ghi đè `data/processed/split_test_vn.csv`.
  - Lọc tự động còn 2.330 mẫu: nhãn chỉ chứa ký tự trong charset hiện có và dài tối đa 25 ký tự; nhãn viết HOA, giữ dấu. Nhãn chưa duyệt tay.
  - Chia ngẫu nhiên 8/1/1 (seed 42) thành 1.864 train / 233 val / 233 test (`data/lmdb_vn_ip5`). Chia theo mẫu, chưa chia theo nhóm chủ đơn hay thương hiệu.
- **Train:** `configs/hydra/tm_parseq_ft_vn_ip5.yaml`, khởi tạo từ `parseq_ft` gốc, 30 epoch, batch 16, chọn checkpoint theo val VN. Run `parseq_ft_vn_ip5/2026-12-11_20-45-37`.
- **Val** (233 mẫu): 61,37% sau epoch đầu, cao nhất 62,23% (epoch 11–25 và 28), cuối 61,80%. Cả quãng chỉ chênh 2 mẫu. Checkpoint chọn là epoch 11, bản đầu tiên trong các epoch bằng điểm. `last.ckpt` là epoch 13, lần cuối val lọt top-3, không phải epoch 29; điều này suy ra từ log, chưa đọc trong file.

| Checkpoint | Test US: exact / char | Test H5 (233 mẫu): exact / 1−NED |
|---|---:|---:|
| best (epoch 11) | 88,76% / 94,02% | 56,22% / 82,59% |
| last (epoch 13) | 88,80% / 94,01% | 56,22% / 82,45% |

- Trên test H5, bỏ hoa/thường trùng strict vì nhãn đã viết HOA.
- **Chưa kết luận được H5 có giúp VN không**, vì ba lý do:
  1. Chưa chấm mốc `parseq_ft` trên cùng 233 mẫu test, nên chưa biết 56,22% là nhờ fine-tune hay vốn đã đạt. Val đạt 61,37% ngay sau epoch đầu rồi gần như không đổi, nên có thể phần lớn mức này đã có từ trước.
  2. Test H5 đã lọc bỏ nhãn dài hơn 25 ký tự và nhãn có ký tự lạ, nên mọi mẫu đều chấm được. Con số này chỉ gần với mức "trên 389 mẫu chấm được" của VN 500 (52–53%), không so với 40% trên cả 500 mẫu. Hai bộ vẫn khác cách chọn mẫu.
  3. Hai nguồn có thể chồng lấn: 3/233 nhãn test H5 trùng một nhãn trong bộ VN 2.000, 1 nhãn trùng test VN 500 (so sau khi viết HOA và chuẩn hoá NFC; chỉ đếm). Muốn chấm H5 trên VN 500 thì phải kiểm chồng lấn giữa train H5 và bộ VN 2.000 trước.

#### Đường cong H3 / H4 / H5

**H3 — `parseq_ft_vn_upper`.**

![Đường cong huấn luyện H3 parseq_ft_vn_upper](reports/figures/huong345/train_curves_parseq_ft_vn_upper.png)

**H4 — `parseq_ft_logo5k`.**

![Đường cong huấn luyện H4 parseq_ft_logo5k](reports/figures/huong345/train_curves_parseq_ft_logo5k.png)

**H5 — `parseq_ft_vn_ip5`.**

![Đường cong huấn luyện H5 parseq_ft_vn_ip5](reports/figures/huong345/train_curves_parseq_ft_vn_ip5.png)

- Tiêu đề ba ảnh ghi "chưa xong hoặc đang train" là **sai nhãn**, không phải run dở dang. `train_curves` chỉ ghi "train xong" khi thư mục run có file đánh dấu `DONE`, mà ba run này không chạy qua script có ghi file đó. Log của cả ba có đủ số epoch đã đặt (30 / 15 / 30). Ảnh sẽ được vẽ lại sau khi thêm file `DONE` trên máy chạy.
- Trên ảnh H4, chú thích "train/val" ở góc trên bên phải đè lên nhãn cuối đường val. Đây là lỗi trình bày, không ảnh hưởng số liệu.

![Val loss theo epoch — H3/H4/H5](reports/figures/huong345/val_loss_so_sanh.png)

- Nguồn: log TensorBoard của các run `parseq_ft_vn_upper/2026-12-11_00-05-04`, `parseq_ft_logo5k/2026-12-12_11-19-21` (nối file events của lần chạy đầu và lần resume), `parseq_ft_vn_ip5/2026-12-11_20-45-37`; số liệu máy đọc ở `reports/figures/huong345/val_loss_so_sanh.json`. Không so độ lớn val_loss giữa ba mô hình vì khác tập val/nhãn. Đồ thị đếm epoch từ 1.
- H3: val_loss giảm 2,2494 → đáy 1,9828 (epoch 27 trên đồ thị) rồi đi ngang (epoch cuối 2,0073, +1%).
- H4: val_loss đáy 0,4877 (epoch 1 trên đồ thị) rồi tăng 7% tới 0,5219 (epoch 15) trong khi loss train tiếp tục giảm (0,2141 → 0,1625). Theo val_loss có dấu hiệu overfit, nhưng val_accuracy vẫn cao nhất ở epoch 13 trên đồ thị (checkpoint epoch 12) và test US tăng rõ.
- H5: val_loss giảm 2,4670 → đáy 2,1933 (epoch 28 trên đồ thị), epoch cuối 2,2942 (+5%) — gần bão hoà, chưa rõ overfit.

### 2.8 Thí nghiệm K / T1 / T2 / W1 / W2 (22–26/12/2026)

> - Các thí nghiệm này train và chấm trên máy craw (CPU) từ 22 đến 26/12/2026. Checkpoint và `data/runs` chỉ có trên máy đó; repo chỉ chứa mã, đồ thị và số tổng hợp.
> - Thước đo chính là nocase. VN 500 là tập con tách từ lượt chấm VN 2.000 theo `serial_number`.
> - McNemar dùng binomial exact hai phía trên cùng tập mẫu.

#### K — mô hình captcha Keras viết lại bằng PyTorch (train từ đầu chỉ trên US)

- Mã/config: `captcha_ctc.py`, `configs/hydra/tm_captcha_ctc.yaml` (nhánh `29-keras-captcha`). Mô hình nhỏ kiểu ví dụ Keras `captcha_ocr`, 0,46 triệu tham số.
- Train: 20 epoch trên CPU, 3 giờ 6 phút; gặp OOM 2 lần, từ epoch 5 train trên `lmdb_cap2048` (nhánh `32-gioi-han-anh-lon`). Val US tốt nhất 77,13% (epoch 19, trùng last).

| | K | crnn_ft | crnn_e1 | parseq_ft |
|---|---:|---:|---:|---:|
| Test US | 76,12% | 74,89% | 80,96% | 88,69% |
| VN 2.000 nocase (strict) | 18,55% (12,90%) | 28,55% (19,40%) | 29,25% (20,00%) | 41,05% (27,60%) |
| VN 500 nocase (strict) | 18,00% (12,80%) | — | 28,60% (19,40%) | 40,80% (26,60%) |
| 1.352 mẫu VN đọc được (*) | 27,4% | 42,2% | 43,3% | 60,7% |
| Số chữ Việt phát / trúng (đếm ký tự) | 0 / 0 | 2 / 0 | 10 / 1 | 11 / 2 |

(*) Bỏ 444 mẫu ngoài phạm vi và 204 mẫu có chữ Việt chưa từng có trong train US.

- McNemar (K so với `crnn_ft`): US p = 0,042 (K hơn); VN p = 5,5e-39 (K kém).
- K sai 1.629 mẫu VN: 444 mẫu ngoài phạm vi, 204 mẫu có chữ chưa thấy, 981 mẫu đọc được mà vẫn sai.
- **Nhận định:** mô hình nhỏ đủ đọc chữ in HOA của US, nhưng sụt từ US sang VN mạnh nhất trong các model CTC (VN 2.000 chỉ hơn `svtrctc`). K kém chủ yếu vì đọc sai cả những mẫu đọc được, không chỉ vì chữ Việt chưa thấy. Đổi kiến trúc không thay được dữ liệu có dấu.

#### T1 — ảnh test US thu nhỏ như thumbnail WIPO

- Mã: `degrade_lmdb.py` (nhánh `30-t1-anh-nho`). Thu ảnh test US về khung 200×200, JPEG q75 như thumbnail WIPO.
- 2.839/2.847 ảnh test US bị thu nhỏ, cỡ trung vị 600×250 → 200×83 px.

| Mô hình | US gốc | US sau T1 | McNemar p |
|---|---:|---:|---:|
| parseq_ft | 88,69% | 88,76% | 0,754 |
| crnn_ft | 74,89% | 75,34% | 0,066 |

- **Nhận định:** cỡ ảnh và kiểu nén của thumbnail WIPO không phải nguyên nhân VN thấp, vì mọi model đều resize ảnh về 32×128 khi vào model.

#### T2 — fine-tune thêm chữ Việt tổng hợp

- Mã/config: `synth_vi.py`, `configs/hydra/tm_parseq_ft_synth.yaml` (nhánh `31-t2-chu-viet-tong-hop`). Fine-tune `parseq_ft` 2 epoch với US + 20.000 ảnh chữ Việt tổng hợp.
- best = last (epoch 1, val 89,04%). lr đỉnh thật 3,5e-5 (config ghi 1,4e-4 và strhub nhân thêm `batch/256`). Loss train vẫn đang giảm khi dừng.

| | parseq_ft | T2 | McNemar p |
|---|---:|---:|---:|
| Test US | 88,69% | 88,76% | 0,87 |
| VN 2.000 nocase (strict) | 41,05% (27,60%) | 41,35% (27,85%) | 0,54 |
| VN 500 nocase | 40,80% | 40,80% | — |
| 204 mẫu có chữ Việt chưa thấy | 0% | 0% | — |
| 267 mẫu có dấu, nocase | 0,75% | 2,62% | 0,0625 |
| 267 mẫu có dấu, chấm bỏ dấu | 36,33% | 29,21% | 0,0034 |
| Held-out tổng hợp | 0,40% | 0,70% | — |
| Số chữ Việt phát / trúng (đếm ký tự) | 11 / 2 | 88 / 9 | — |

- **Nhận định:** 2 epoch với lr nhỏ chưa đủ để học các lớp có dấu mới. Mô hình bắt đầu phát dấu nhưng phần lớn sai dấu, nên điểm chấm bỏ dấu giảm. T2 dài hơn mới chỉ là đề xuất, chưa chạy.

#### W1 — fine-tune `parseq_ft` trên ảnh WIPO thật (24–25/12/2026)

**Dữ liệu** (`wipo_lmdb.py`, nhánh `33-wipo-train`; nguồn ở mục 1.2):
- Xuất phát từ 992.820 bản ghi. Các bản ghi bị bỏ:
  - 26.119 bản ghi không có chữ nhãn;
  - 168.702 bản ghi có nhãn dài hơn 25 ký tự;
  - 9.474 bản ghi có ký tự ngoài bảng;
  - 1.556 bản ghi trùng serial với VN 2.000;
  - 5.824 bản ghi trùng nhãn với VN 2.000.
- Còn 781.145 bản ghi. Khử trùng nhãn bỏ thêm 194.822, còn kho 94.363 nhãn có chữ Việt và 491.960 nhãn không dấu.
- **Lấy 40.000 nhãn có chữ Việt và 20.000 nhãn không dấu** (seed 2312). Nhãn chứa 12 chữ hiếm (dưới 700 lượt trong kho) được lấy trước. Loại thêm 3 ảnh gần trùng với ảnh VN 2.000.
  - Đủ 67 chữ Việt viết HOA; chữ ít nhất có 46 lượt, chữ nhiều nhất 8.288 lượt.
  - Nhãn train viết HOA, như `parseq_ft`.
- Ghép thêm 20.000 ảnh US lấy ngẫu nhiên từ `lmdb_cap2048`. Tổng 80.000 mẫu, WIPO chiếm 75%.
- **Val:** 2.846 mẫu US và 500 mẫu VN viết HOA của bộ 1b (`lmdb_ft_vn_hoa/val/vn`). strhub bỏ nhãn dài hơn 25 ký tự nên phần VN còn 394.

**Kiểm rò rỉ** (25/12/2026, chỉ đếm):
- 60.000 serial WIPO và 20.000 serial US trong dữ liệu train đều không trùng VN 2.000.
- Cả 500 mẫu val VN đều thuộc VN 2.000, nhưng không mẫu nào thuộc test VN 500.
  - Val chỉ dùng để chọn checkpoint, và checkpoint được chọn là epoch cuối, nên việc chọn không tận dụng val.
  - Bảng dưới vẫn có thêm dòng "VN 2.000 trừ 500 mẫu val".

**Train** (`configs/hydra/tm_parseq_ft_wipo.yaml`):
- Train tiếp `parseq_ft` (`last.ckpt`, nạp 175 tensor, không bỏ tensor nào). 3 epoch, batch 64, 3 worker, CPU.
- lr ghi 7e-4 như `parseq_ft`, tức lr đỉnh thật 1,75e-4. Mức này gấp 5 lần T2, vì strhub nhân lr với `batch/256`.
- Chạy từ 17:30 ngày 24/12 đến 00:27 ngày 25/12, tức 6 giờ 57 phút; chấm mất thêm 4 phút.
  - Epoch 0 mất khoảng 1 giờ 58 phút (0,18 it/s).
  - Epoch 1–2 mất 2 giờ 24 phút và 2 giờ 35 phút, chậm hơn vì máy chạy song song bước dựng dữ liệu của W2.
- RSS đỉnh của tiến trình lớn nhất là 4,8 GB (`/usr/bin/time -v`). Đỉnh của cả nhóm tiến trình là 7,6 GB RAM cộng 1,3 GB swap.
- **Diễn biến train:**
  - Val gộp US + VN: 84,60% → 85,34% → 85,49%.
  - val_loss: 0,687 → 0,695 → 0,690.
  - Loss train trung bình theo từng 1/10 quãng giảm đều từ 1,485 xuống 0,801, vẫn đang giảm khi dừng.
  - Best là epoch 2, giống hệt `last.ckpt` từng byte.

**Kết quả** (cột McNemar so W1 với `parseq_ft` trên cùng tập mẫu):

| Tập | Chỉ số | `parseq_ft` | T2 | **W1** | Chỉ `parseq_ft` đúng / chỉ W1 đúng | McNemar p |
|---|---|---:|---:|---:|---:|---:|
| Test US 2.847 | strict = nocase | 88,69% | 88,76% | **89,08%** | 39 / 50 | 0,29 |
| Test US | 1−NED | 0,9574 | 0,9557 | 0,9597 | | |
| VN 2.000 | nocase | 41,05% | 41,35% | **47,05%** | 36 / 156 | 5,3e-19 |
| VN 2.000 | strict | 27,60% | 27,85% | **31,75%** | 27 / 110 | 4,4e-13 |
| VN 2.000 | bỏ dấu | 45,80% | 44,95% | **50,10%** | 36 / 122 | 3,9e-12 |
| VN 2.000 | 1−NED (phân biệt hoa/thường) | 0,5336 | 0,5338 | 0,5659 | | |
| VN 2.000 trừ 500 mẫu val (1.500) | nocase | 41,33% | 41,80% | **48,33%** | 22 / 127 | 3,8e-19 |
| VN trong phạm vi (1.556) | nocase | 52,76% | 53,15% | **60,41%** | 36 / 155 | 8,6e-19 |
| VN: 204 nhãn có chữ chưa có trong train US | nocase | 0,00% | 0,00% | **29,90%** | 0 / 61 | 8,7e-19 |
| VN: 1.352 nhãn còn lại trong phạm vi | nocase | 60,72% | 61,17% | **65,01%** | 36 / 94 | 3,7e-07 |
| VN: 267 nhãn có dấu trong phạm vi | nocase | 0,75% | 2,62% | **30,71%** | 1 / 81 | 3,4e-23 |
| VN: 267 nhãn có dấu trong phạm vi | bỏ dấu | 36,33% | 29,21% | **50,56%** | 6 / 44 | 3,2e-08 |
| VN 500 (1b) | nocase (strict) | 40,80% (26,60%) | 40,80% (27,20%) | **47,80% (32,20%)** | nocase 4 / 39 | 3,1e-08 |
| Held-out tổng hợp 1.000 (của T2) | strict = nocase | 0,40% | 0,70% | **11,80%** | 2 / 116 | 4,2e-32 |
| Held-out tổng hợp | bỏ dấu | 76,50% | 46,50% | **88,70%** | 62 / 184 | 3,2e-15 |

- **Theo nhóm của Bảng A** (VN 2.000, mục 2.4), W1 so với `parseq_ft`:
  - 874 nhãn HOA không dấu: 551 → 573 mẫu đúng (63,0% → 65,6%);
  - 415 nhãn có chữ thường: nocase 64,6% → 68,7%;
  - 267 nhãn có dấu: 1 → 61 mẫu đúng strict (22,8%);
  - 425 nhãn dài hơn 25 ký tự: 1 mẫu đúng ở mức nocase (0,24%).
- **Số chữ Việt model phát ra** (đếm ký tự, không xét vị trí): trên VN 2.000, nhãn có 2.998 chữ Việt.
  - `parseq_ft` phát 11, trúng 2; T2 phát 88, trúng 9; W1 phát 1.857, trúng 508.
  - Về số loại chữ (gộp hoa/thường): nhãn có 65 loại. W1 phát 60 loại và trúng ít nhất một lần 50 loại; `parseq_ft` phát 1 loại, T2 phát 4.
  - Trên held-out tổng hợp, W1 trúng 58/67 loại.
- **Tác dụng phụ:** W1 phát 358 chữ Việt ở các nhãn không có chữ Việt (`parseq_ft` phát 1).

**Nhận định:**
- **W1 là cấu hình đầu tiên làm VN tăng có ý nghĩa thống kê:**
  - VN 2.000 tăng 6,0 điểm nocase.
  - VN 500 tăng 7,0 điểm. W1 cũng vượt C2b best (41,40%): đúng thêm 37 mẫu, sai thêm 5 (p = 4,4e-07).
  - Trên 1.500 mẫu không dùng làm val, mức tăng vẫn giữ nguyên.
- **Mức tăng đến từ hai nguồn:**
  - Nhóm 204 nhãn có chữ chưa có trong train US đi từ 0% lên 29,9%.
  - Nhóm 1.352 nhãn không cần chữ mới cũng tăng 4,3 điểm. Vậy ngoài việc học lớp chữ mới, model còn thích nghi được với kiểu ảnh VN: thumbnail, phông chữ, bố cục.
- **Lớp chữ có dấu mới học được.** Trên held-out tổng hợp, W1 đạt 11,8% dù không train trên ảnh tổng hợp; T2, được train trên chính kiểu ảnh đó, chỉ đạt 0,7%. Như vậy kiến trúc không chặn việc học lớp mới, và lần T2 không thành công nhiều khả năng nằm ở khâu train.
- **Chưa tách được yếu tố nào quyết định:** so với T2, W1 đổi cùng lúc dữ liệu (thật thay vì tổng hợp), lr (gấp 5), số epoch (3 thay vì 2) và tỉ lệ dữ liệu mới (75% thay vì 28%).
- **US không bị quên:** 88,69% → 89,08%, p = 0,29.
- **Trần còn lại là giới hạn độ dài:** 425 nhãn dài hơn 25 ký tự (21,3%) gần như chắc chắn sai, nên trần nocase trên VN 2.000 là 77,8%. W1 đạt 60,41% trên phần trong phạm vi.
- **Caveat: VN 2.000 không còn là zero-shot với W1.**
  - Dữ liệu train cùng nguồn WIPO với VN 2.000.
  - Đã chặn trùng serial, trùng nhãn và ảnh gần trùng. Chưa đo được việc train có nhãn khác chữ của cùng chủ đơn hoặc cùng series với mẫu test hay không; nếu có thì số trên VN có thể cao hơn thực tế.
  - Nên đọc W1 là "thêm dữ liệu cùng nguồn thì VN tăng bao nhiêu", không phải "model tổng quát hoá tốt hơn".

**Tái lập** (`PYTHONPATH=compat:src:third_party/parseq`, `<repo>` là thư mục repo, `<wipo_crawl>` là thư mục dữ liệu cào):
- **Dựng dữ liệu:**
  - `python -m trademark_ocr.wipo_lmdb build --run <wipo_crawl>/data/raw/wipo_publish/trademarks/dt=2026-12-17/run=220021 --out <repo>/data/w1_wipo/wipo --exclude-csv <repo>/data/raw/vn_marks.csv --ref-lmdb <repo>/data/lmdb/test/test_vn --n-vn 40000 --n-plain 20000 --seed 2312 --rare-below 700`
  - `python -m trademark_ocr.wipo_lmdb subset --src <repo>/data/lmdb_cap2048/train/trademark --dst <repo>/data/w1_wipo/us20k --n 20000 --seed 2312`
  - `python -m trademark_ocr.wipo_lmdb layout --root <repo>/data/w1_wipo --wipo <repo>/data/w1_wipo/wipo --us <repo>/data/w1_wipo/us20k --val-us <repo>/data/lmdb/val --val-vn <repo>/data/lmdb_ft_vn_hoa/val/vn`
- **Train:** `DATA_ROOT=<repo>/data bash scripts/05_train.sh tm_parseq_ft_wipo --accelerator cpu --num-workers 3`.
- **Chấm:** `python -m trademark_ocr.evaluate --ckpt <run>/checkpoints/last.ckpt --subset {test_us,test_vn} --data-root <repo>/data --device cpu --batch-size 32 --out <run>/eval_best_{test_us,test_vn}.csv`.
  - Held-out tổng hợp: CLI không nhận tên tập này, nên gọi `trademark_ocr.evaluate.run(..., subset="synth_heldout", data_root="<repo>/data/t2_synth")`.
- **Số tổng hợp** (không có nhãn): `reports/w1/`, gồm các file `*.summary.json` và bảng so sánh `so_sanh_w1.txt`, `bang_nhom_w1.txt`.

#### W2 — fine-tune trên cả kho WIPO (đang chạy; trạng thái lúc 08:20 ngày 25/12/2026)

- **Mã:** nhánh `35-w2-wipo-full`.
  - `wipo_lmdb.build` ghi LMDB theo từng đợt để không phải giữ cả kho trong RAM (testcase221–225).
  - Config `configs/hydra/tm_parseq_ft_wipo2.yaml`.
- **Dữ liệu:**
  - Lấy toàn bộ kho sau khử trùng: 586.284 mẫu WIPO (seed 2412). Cách loại trùng với VN 2.000 như W1.
  - Thêm 51.230 mẫu US, tổng 637.514 mẫu train. Val giống W1: 2.846 mẫu US và 394 mẫu VN.
- **Train:** 2 epoch, val mỗi 1/4 epoch, các tham số còn lại như W1.
- **Tiến độ:**
  - Dựng dữ liệu từ 21:00 ngày 24/12 đến 00:46 ngày 25/12 (3 giờ 46 phút, RAM đỉnh 0,93 GB).
  - Train bắt đầu 00:47. Mỗi epoch có 9.962 bước, tốc độ 0,18 it/s.
  - Lần val đầu (1/4 epoch) đạt 84,85% trên val gộp. W1 đạt 84,60% sau epoch đầu, trên cùng tập val.
- **Dự kiến:** train xong khoảng 07:30–08:00 ngày 26/12/2026. Kết quả sẽ bổ sung vào mục này.

#### Đường cong K / T2 / W1

Hình sinh bằng `python -m trademark_ocr.train_curves --models captcha_ctc,parseq_ft_synth,parseq_ft_wipo --out-dir reports/figures/k_t2_w1`. Bảng số theo epoch ở `reports/figures/k_t2_w1/train_curves.md`. Đồ thị đếm epoch từ 1.

**K — `captcha_ctc`.**

![Đường cong huấn luyện K captcha_ctc](reports/figures/k_t2_w1/train_curves_captcha_ctc.png)

**T2 — `parseq_ft_synth`.**

![Đường cong huấn luyện T2 parseq_ft_synth](reports/figures/k_t2_w1/train_curves_parseq_ft_synth.png)

**W1 — `parseq_ft_wipo`.**

![Đường cong huấn luyện W1 parseq_ft_wipo](reports/figures/k_t2_w1/train_curves_parseq_ft_wipo.png)

- **K:**
  - Epoch 1–4 val bằng 0%, vì model chỉ phát ký tự trống.
  - Val tăng vọt từ epoch 5 (15,92%) đến epoch 7 (66,51%), rồi tăng chậm tới 77,13% ở epoch 20.
  - val_loss vẫn giảm tới cuối, nên model còn học thêm được.
  - Run có 3 file events do resume sau 2 lần OOM; `train_curves` nối các file này lại.
- **T2:** chỉ có 2 điểm val (88,86% → 89,04%), chưa đủ để kết luận về overfit.
- **W1:** val gộp tăng 84,60% → 85,49% trong khi val_loss đi ngang (0,687 → 0,690) và loss train còn giảm. Đây là dấu hiệu gần bão hoà trên val, chưa rõ overfit.
- Val gộp của W1 và val US của T2/K là hai tập khác nhau, nên không so độ lớn giữa các ảnh.

## 3. Lệnh tổng kết nhanh

```bash
# 1) Thiết lập môi trường
cd "/media/zaibachkhoa/education/GenAI 2025/đồ án chuyên ngành 1"
export DATA_ROOT="$PWD/data"
export PYTHONPATH="$PWD/compat:$PWD/src:$PWD/third_party/parseq"

# 2) Đánh giá toàn bộ model có checkpoint (CPU)
#    gọn hơn: bash scripts/06_eval.sh --device cpu --batch-size 8 --num-workers 0
for m in crnn trba parseq svtrctc crnn_ft trba_ft parseq_ft; do
  ckpt=$(ls -dt "$DATA_ROOT/runs/$m"/*/checkpoints/last.ckpt 2>/dev/null | head -1)
  [ -z "$ckpt" ] && continue
  python -m trademark_ocr.evaluate --ckpt "$ckpt" --subset test_us \
    --out "reports/${m}_us.csv" --device cpu --batch-size 8 --num-workers 0
  python -m trademark_ocr.evaluate --ckpt "$ckpt" --subset test_vn \
    --out "reports/${m}_vn.csv" --device cpu --batch-size 8 --num-workers 0
done
python -m trademark_ocr.eval_domain_shift --reports reports/ --out reports/domain_shift.csv
python -m trademark_ocr.error_analysis --reports reports/ --out-dir "$DATA_ROOT/processed/eda_figures"
python -m trademark_ocr.report --reports reports/ --out reports/final_summary.md

# 3) Train (khuyến nghị trên Colab/GPU) - ví dụ
python third_party/parseq/train.py --config-dir configs/hydra --config-name tm_parseq_ft \
  model.batch_size=64 trainer.max_epochs=20
# hoặc
python third_party/parseq/train.py --config-dir configs/hydra --config-name tm_svtrctc \
  model.batch_size=64 trainer.max_epochs=20

# 4) Demo suy luận
python -m trademark_ocr.demo_app --ckpt data/runs/parseq_ft/2026-11-05_20-59-08/checkpoints/last.ckpt --image demo_images/*.png
```

## 4. Phản hồi góp ý buổi checkpoint 1

Cột cuối ghi code và hướng dẫn đã chuẩn bị trên nhánh riêng; mục nào đã chạy thì ghi **Đã chạy** kèm chỗ xem kết quả (cập nhật 04/12/2026; dòng 1 và 3 cập nhật 14/12/2026, cập nhật lại 25/12/2026).

| # | Góp ý | Đã sửa trong báo cáo | Đã chuẩn bị / đã chạy |
|---|---|---|---|
| 1 | Trộn US + VN để train thay vì chỉ dùng VN để đánh giá, hoặc fine-tune trên VN | Mục 1.0 nói rõ VN hiện chỉ dùng để chấm | Nhánh `19-train-vn`, hướng dẫn `docs/p3_train_vn.md`: crawl thêm VN (`fetch_vn --pool`, không đụng tập test); chia train/val không rò rỉ sang test (`vn_train split`); hai model `parseq_ft_vn` (fine-tune tiếp `parseq_ft` trên VN) và `parseq_mix` (trộn US + VN); chấm trên đúng bộ test cũ. **Đã chạy theo thiết kế 1b** (tách `test_vn` 2.000, không crawl): B/E2 `crnn_mix`, C `parseq_ft_vn` (nhánh `20-finetune-vn`), C2a/C2b nhãn VN viết HOA (11/12/2026), H3 là C2a với batch 16 (12/12/2026); kết quả ở mục 1.4. **Thêm dữ liệu** (12/12/2026, mục 2.7): H4 thêm 2.751 logo US, H5 thêm 1.864 mẫu IP Vietnam. **Kết luận đến 14/12/2026:** chưa cấu hình nào vượt rõ mốc `parseq_ft` trên VN 500 (cao nhất C2b best 41,40% so với 40,80%, p ≈ 0,55). H4 tăng US rõ (88,69% → 90,17%, p < 0,001; nhóm logo 40,9% → 46,7%) nhưng chưa chấm VN. H5 chưa có mốc trên test riêng của nó. **Cập nhật 25/12/2026 (mục 2.8):** W1 fine-tune `parseq_ft` trên 60.000 ảnh WIPO thật (40.000 nhãn có dấu) cộng 20.000 ảnh US, và là cấu hình đầu tiên vượt rõ mốc: VN 500 47,80% so với 40,80% (p = 3,1e-08), VN 2.000 47,05% so với 41,05%; US không giảm (89,08%). Caveat: dữ liệu train cùng nguồn WIPO với bộ test VN (đã loại trùng serial, trùng nhãn, ảnh gần trùng). Trước đó, T2 (20.000 ảnh chữ Việt tổng hợp) không giúp VN. W2 (cả kho WIPO) đang chạy |
| 2 | EDA dữ liệu + phân tích lỗi | Mục 1.0 (thành phần nhãn bộ thật); mục 2.4 phần "Phân tích lỗi theo từng model" | **Đã chạy** `label_stats`, `error_analysis --no-plot` (nguyên nhân sai, recall theo loại ký tự), nhánh `17-bao-cao-gop-y`; từ 11/12/2026 thêm accuracy theo loại nhãn và theo loại hình (nhánh `21-thuoc-do-nocase`) |
| 3 | Thử một kiến trúc train từ đầu làm baseline | Viết lại nhận xét 2 ở mục 2.4; bảng 2.3 ghi rõ `svtrctc` là train từ đầu | Nhánh `18-baseline-scratch`, hướng dẫn `docs/p2_baseline_scratch.md`: `crnn` từ đầu 8 epoch, batch 64, so cặp với `crnn_ft` 8 epoch. **Đã chạy** E1 `crnn` từ đầu **50 epoch**: kết quả và quá trình (máy, thời gian, resume sau mất điện) ở mục 2.3 (Bảng 4) và mục 1.4; đường cong và kiểm tra trên tập con train ở mục 2.5. Chưa chạy cặp cùng 8 epoch với `crnn_ft` như kế hoạch, nên so E1 (50 epoch) với `crnn_ft` (20 epoch) còn lẫn tác động của số epoch. **Bổ sung 22/12/2026 (mục 2.8):** K, mô hình nhỏ kiểu ví dụ Keras `captcha_ocr` viết lại bằng PyTorch, train từ đầu 20 epoch: US 76,12% (hơn `crnn_ft`, p = 0,042), nhưng VN 2.000 chỉ 18,55% nocase, kém nhất trong các model CTC trừ `svtrctc` |
| 4 | LMDB bản đầy đủ gồm những gì? Thị trường đăng ký? Ngôn ngữ nhãn? | Mục 1.0 (mới); sửa câu gây hiểu nhầm ở mục 1.3 | Gán nhãn ngôn ngữ cho một mẫu tay (khoảng 200 nhãn VN), làm cùng đợt duyệt tay |
| 5 | Accuracy theo nhãn hoặc theo chữ | Bảng 1 mục 2.4: cột cấp nhãn và cấp ký tự (1−CER); định nghĩa ba cách đo | **Đã chạy** recall theo loại ký tự (mục 2.4) |
| 6 | CRNN: val tốt hơn train? SWA? | Mục 2.5: giải thích loss train > val_loss và SWA; bỏ câu "có dropout" với CRNN | **Đã chạy** (04/12/2026): chấm checkpoint trên 2.846 ảnh train (`train_sample`, seed 1111, `build_lmdb` nhánh `18-baseline-scratch`); kết quả ở mục 2.5 "Kiểm tra thực nghiệm trên tập con train" và `reports/train_sample/` |
| 7 | "cần bổ sung" (góp ý bị cắt) | — | Cần hỏi lại người góp ý |

**Bước tiếp theo:**

| Việc | Người làm | Thời điểm |
|---|---|---|
| ~~Chạy `label_stats` và `error_analysis --no-plot`, dán bảng vào mục 1.0 và 2.4 (vài phút)~~ **đã xong 02/12/2026** | người viết báo cáo | — |
| ~~Chạy nhánh 18: baseline `crnn` + kiểm tra train_sample~~ **đã xong** E1 50 epoch (`2026-12-02_01-41-04`); đã chấm 6 checkpoint trên `train_sample` (2.846 mẫu, seed 1111) và ghi mục 2.5 / `reports/train_sample/` (04/12/2026) | người chạy thí nghiệm | — |
| ~~Chạy nhánh 19: train B/E2~~ **đã xong** theo thiết kế 1b (`2026-12-03_12-00-03`); duyệt tay nhãn VN chưa có kết quả trong báo cáo | người chạy thí nghiệm | — |
| ~~Chạy nhánh 20: C fine-tune 2 giai đoạn~~ **đã xong** 03/12/2026 (`parseq_ft_vn_c/2026-12-03_17-56-38`) | người chạy thí nghiệm | — |
| ~~Chấm lại trực tiếp `parseq_ft` trên LMDB test VN 500 mẫu để xác nhận mốc của C~~ **đã xong 04/12/2026**, khớp số đã điền | người chạy thí nghiệm | — |
| ~~Vẽ đường cong E1/E2/C cho mục 2.5~~ **đã xong 04/12/2026** (`reports/figures/e1_e2_c/`) | người chạy thí nghiệm | — |
| ~~Đổi thước đo chính sang accuracy bỏ hoa/thường~~ **đã xong 11/12/2026** (mục 2.4, "Chọn thước đo chính") | người viết báo cáo | — |
| ~~Chạy C2a/C2b (nhãn VN viết HOA)~~ **đã xong 11/12/2026** (mục 1.4) | người chạy thí nghiệm | — |
| ~~Chạy H3/H4/H5~~ **đã xong 12/12/2026** (mục 2.7) | người chạy thí nghiệm | — |
| ~~Chạy K / T1 / T2~~ **đã xong 23/12/2026** (mục 2.8, đường cong ở `reports/figures/k_t2_w1/`) | người chạy thí nghiệm | — |
| ~~Chạy W1 (60.000 ảnh WIPO)~~ **đã xong 25/12/2026** (mục 2.8, số tổng hợp ở `reports/w1/`) | người chạy thí nghiệm | — |
| W2 (cả kho WIPO, nhánh `35-w2-wipo-full`): đang train, dự kiến xong sáng 26/12/2026; sau đó chấm và bổ sung vào mục 2.8 | người chạy thí nghiệm | 26/12/2026 |
| Đề xuất, chưa có lệnh chạy: (a) W3 nâng giới hạn 25 ký tự, vì 425/2.000 nhãn VN (21,3%) dài hơn và hiện chắc chắn sai; (b) tách yếu tố của W1 (lr, số epoch, dữ liệu thật hay tổng hợp), ví dụ chạy lại T2 với lr như W1 | nhóm đồ án | sau khi có kết quả W2 |
| Chấm bổ sung trên máy đã chạy H3–H5: mốc `parseq_ft` trên test riêng của H5; H4 và H5 trên VN 500 và VN 2.000 (H5 phải kiểm chồng lấn dữ liệu trước); đọc epoch thật trong `last.ckpt`; vẽ lại đồ thị H3–H5. Hướng dẫn: `docs/hand_off_cham_bo_sung_2026-12-14.md`. Ngày 25/12/2026 chưa thấy kết quả trên remote: không có nhánh `25-cham-bo-sung`, cũng không có thư mục `reports/cham_bo_sung/` | người chạy thí nghiệm | trước checkpoint 2 |
| Quyết định có dò `lr` cho C2 và chạy lại E2 50 epoch cho cùng ngân sách với E1 hay không (tăng epoch đã thử ở C2b, đổi batch đã thử ở H3, VN đều không tăng); nếu dò thì chỉ nhìn val VN, không nhìn test | nhóm đồ án | trước checkpoint 2 |
| Duyệt tay nhãn VN (góp ý #4) và hỏi lại góp ý #7 | nhóm đồ án | trước checkpoint 2 |

**Tài liệu tham khảo:** `README.md`, `DESIGN.md` (mục 01–16), `ACCEPTANCE.md` (mục 01–16), `REVIEW.md`, `docs/colab/*.ipynb`, [`docs/nhat_ky_chay.md`](docs/nhat_ky_chay.md), `reports/final_summary.md`, `reports/figures/train_curves.md`, `reports/figures/k_t2_w1/train_curves.md`, `reports/w1/`, `docs/hand_off_phan_tich_vn_2026-12-10.md`, `docs/hand_off_cham_bo_sung_2026-12-14.md`.
