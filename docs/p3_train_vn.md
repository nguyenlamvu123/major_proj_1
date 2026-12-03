# P3 — Train với dữ liệu nhãn hiệu Việt Nam

*Nhánh `19-train-vn`. Code đã chuẩn bị, **chưa chạy** (chưa crawl, chưa train). Viết ngày 01/12/2026.*

- **Mục đích:** trả lời góp ý #1 ở checkpoint 1: "trộn dữ liệu US và VN để train, thay vì train tất cả trên US rồi dùng VN để đánh giá; hoặc fine-tune trên dữ liệu VN".
- **Người đọc:** người chạy thí nghiệm.
- **Phạm vi:**
  - Crawl thêm nhãn VN để train.
  - Chia tập train/val VN, không rò rỉ sang tập test.
  - Train hai model mới, rồi chấm trên **đúng bộ test cũ** (US 2.847, VN 2.000).
  - Không đổi dữ liệu và config của các model cũ.

## Thiết kế thí nghiệm

Ba dòng được đặt cạnh nhau, cùng chấm trên `test_us` và `test_vn`.

| Model | Khởi tạo | Dữ liệu train | Trả lời câu hỏi |
|---|---|---|---|
| `parseq_ft` (đã có) | pretrained parseq | US 51.230 | Mốc so sánh: model chưa thấy dữ liệu VN |
| `parseq_ft_vn` (mới) | checkpoint `parseq_ft` đã DONE | chỉ VN | Fine-tune thêm trên VN có kéo VN lên không, và làm US tụt bao nhiêu? |
| `parseq_mix` (mới) | pretrained parseq, như `parseq_ft` | US + VN trộn (VN lặp `--repeat` lần) | Train chung từ đầu có cân bằng hai miền tốt hơn không? |

Có ba điểm cố định để kết quả so được với bản cũ:

- `configs/hydra/tm_parseq_mix.yaml` chỉ khác `tm_parseq_ft.yaml` ở tên model và thư mục dữ liệu (testcase115).
- `tm_parseq_ft_vn.yaml` khác thêm ở `init_from` (bắt buộc truyền), `lr` 1,4e-4 và 10 epoch (testcase116).
- Tập test giữ nguyên: `fetch_vn --pool` **không ghi đè** `split_test_vn.csv` (testcase100). Mẫu trùng số đơn hoặc trùng nhãn với test bị loại khỏi train/val (testcase103).

## Các bước

Tất cả lệnh chạy từ thư mục gốc của repo, với `DATA_ROOT=data` mặc định.

### 0. Khuyến nghị: duyệt tay nhãn test VN trước

Nhãn test VN vẫn chưa được duyệt tay (`docs/nhat_ky_chay.md`, mục "Việc tiếp theo → 1"). Nếu duyệt **sau** khi train thì phải chấm lại cả ba model.

### 1. Crawl pool VN để train

```bash
python3 -m trademark_ocr.fetch_vn --pool --limit 12000 --max-pages 300
```

- **Đầu ra:** `raw/vn_pool.csv` và `raw/vn_pool_report.json`. Ảnh được ghi vào `raw/images_vn/`; ảnh của tập test bị ghi đè bằng đúng ảnh đó.
- **Vì sao dùng `--max-pages`:** mỗi trang có 50 hàng và trần cũ là 200 trang, nên crawl dừng ở 10.000 hàng.
- **Thời gian:** chưa đo. Mỗi ảnh tải cách nhau 0,15 giây, nên 12.000 ảnh mất ít nhất 30 phút, còn chưa tính thời gian tải trang.
- **Trùng với tập test:** khoảng 2.000 hàng đầu nhiều khả năng trùng tập test (cùng thứ tự crawl). Bước 2 sẽ loại các hàng này.

### 2. Chia train/val VN

```bash
python3 -m trademark_ocr.vn_train split --val-size 500 --seed 1111
```

- **Đầu ra:** `processed/split_train_vn.csv`, `processed/split_val_vn.csv` và `processed/vn_train_split_report.json`.
- **Kiểm báo cáo trước khi đi tiếp:**
  - Ba số `overlap` phải bằng 0.
  - `dropped` cho biết số mẫu bị loại theo từng lý do: trùng test, rỗng, quá ngắn/dài, ngoài bảng ký tự, thiếu ảnh, trùng nhãn.
  - Nếu `train` còn quá ít, khoảng dưới 3.000, thì crawl thêm.

### 3. Build LMDB VN

```bash
python3 -m trademark_ocr.build_lmdb --subset train --split-csv data/processed/split_train_vn.csv --out data/lmdb_vn/train/vn
python3 -m trademark_ocr.build_lmdb --subset val   --split-csv data/processed/split_val_vn.csv   --out data/lmdb_vn/val/vn
```

### 4. Dựng `lmdb_vn`

Lệnh này tạo `train/mix` (US + VN) và `val` (US + VN).

```bash
python3 -m trademark_ocr.vn_train layout --repeat 2      # trên Google Drive: thêm --copy
```

> **`repeat > 1`:** các thư mục `train/mix/vn_1..vn_k` là **bản chép** của `train/vn/data.mdb`,
> không phải symlink. Lý do: `python-lmdb` không cho mở cùng một environment hai lần trong một
> tiến trình, mà `build_tree_dataset` của parseq mở từng `data.mdb` riêng — symlink hai lần sẽ
> báo `lmdb.Error: ... already open in this process`. `mix/us` vẫn là symlink (chỉ mở một lần).

**Chọn `--repeat`:** mục tiêu là VN chiếm khoảng 15–25% số mẫu trộn. Công thức ước lượng:

`repeat ≈ 0,2 × 51.230 / (0,8 × số mẫu train VN)`

Ví dụ: 8.000 mẫu VN thì repeat ≈ 1,6, làm tròn thành 2. Đây là **giả định, chưa dò**. Đổi `--repeat` rồi chạy lại lệnh thì các bản lặp thừa tự bị xoá (testcase112).

### 5. EDA dữ liệu mới

Bước này cần nhánh `17-bao-cao-gop-y` đã merge, vì module `label_stats` nằm ở nhánh đó.

```bash
python3 -m trademark_ocr.label_stats --subsets train,train_vn,val_vn,test_vn --out reports/label_stats_vn.md
```

### 6. Train

```bash
# trộn US+VN: 7 epoch = cùng số epoch với parseq_ft
bash scripts/09_full_pipeline_cpu.sh --accelerator cpu --only train --models parseq_mix --max-epochs 7
# fine-tune tiếp parseq_ft trên VN: tự nạp run parseq_ft mới nhất có DONE (dòng "init" trong kế hoạch)
bash scripts/09_full_pipeline_cpu.sh --accelerator cpu --only train --models parseq_ft_vn --max-epochs 10
```

- **Xem trước kế hoạch:** thêm `--dry-run` vào lệnh.
- **Thời gian CPU (ước tính):**
  - `parseq_mix`: khoảng 7,3 giờ × (51.230 + repeat × số mẫu VN) / 51.230. Ví dụ repeat 2 với 8.000 mẫu VN là khoảng 9,5 giờ.
  - `parseq_ft_vn`: ngắn hơn nhiều, vì chỉ train trên VN.
  - Bị ngắt (tắt máy, OOM) thì chạy lại đúng lệnh; pipeline sẽ train tiếp run đó.
- **Chạy trên Colab GPU** (`--copy` ở bước 4 vì Drive không giữ symlink):
  ```bash
  bash scripts/05_train.sh parseq_mix --max-epochs 7 data.root_dir=/content/lmdb_vn
  bash scripts/05_train.sh parseq_ft_vn --max-epochs 10 data.root_dir=/content/lmdb_vn \
       model.init_from="/content/drive/MyDrive/trademark_data/runs/parseq_ft/2026-11-05_20-59-08/checkpoints/last.ckpt"
  ```

### 7. Chấm và tổng hợp

```bash
bash scripts/06_eval.sh --only parseq_ft_vn,parseq_mix
python3 -m trademark_ocr.error_analysis --reports reports/ --out-dir reports/figures \
    --models parseq_ft,parseq_ft_vn,parseq_mix --no-plot      # cần nhánh 17
```

`reports/final_summary.md` sẽ có cả 6 model. Điền vào báo cáo theo mẫu sau.

| Model | Test US | Test VN (bỏ hoa/thường) | VN có dấu đúng / 558 | Ghi chú |
|---|---|---|---|---|
| `parseq_ft` | 88,7% | 27,6% (41,1%) | 2 | mốc |
| `parseq_ft_vn` | ⟨⟩ | ⟨⟩ | ⟨⟩ | US tụt bao nhiêu? |
| `parseq_mix` | ⟨⟩ | ⟨⟩ | ⟨⟩ | |

### 8. E2 trên CRNN baseline (đối chứng trực tiếp với E1)

E1 là CRNN train từ đầu trên US (nhánh 18). E2 giữ **nguyên kiến trúc CRNN**, chỉ đổi dữ liệu train sang `lmdb_vn/train/mix` (US + VN), cùng số epoch — nhờ vậy tách được ảnh hưởng của **dữ liệu VN** khỏi kiến trúc.

```bash
# sau khi đã dựng lmdb_vn (bước 3–4) và có ít nhất vài nghìn mẫu VN
bash scripts/11_train_crnn_mix.sh --data-root data --epochs 50 --batch-size 64 --num-workers 2
```

- Script dùng `scripts/05_train.sh crnn` với `data.root_dir=data/lmdb_vn` và `data.train_dir=mix`; checkpoint nằm ở `runs/crnn_mix/<giờ>/`.
- **Không** trộn 1.000 mẫu từ `test_vn` vào train: nhánh này crawl pool VN riêng để test VN 2.000 mẫu vẫn sạch (khác bản đề xuất ban đầu trong báo cáo).
- Chấm trên đúng bộ test cũ (dữ liệu test nằm ở `data/lmdb`, không phải `lmdb_vn`):

```bash
CK=$(ls -dt "$DATA_ROOT/runs/crnn_mix"/*/checkpoints/last.ckpt | head -1)
for s in test_us test_vn; do
  python3 -m trademark_ocr.evaluate --ckpt "$CK" --subset "$s" \
    --out "reports/crnn_mix_${s#test_}.csv" \
    --data-root "$DATA_ROOT/lmdb" --device cpu --batch-size 16 --num-workers 0
done
```

- So sánh với E1 ở **cùng số epoch**: cả accuracy cấp nhãn và cấp ký tự. E2 kỳ vọng tăng mạnh VN nhưng có thể giảm US; báo cả hai cột, không chỉ cột cao hơn.

## Giả định và rủi ro

| Mục | Nội dung | Cách kiểm |
|---|---|---|
| `lr` của `parseq_ft_vn` | 1,4e-4 (= 7e-4 / 5), chưa dò | Nếu val VN đứng yên hoặc val US sụt mạnh ngay epoch 1, thử 7e-5 hoặc 3,5e-4 |
| Tỉ trọng VN (`--repeat`) | Ước lượng theo công thức ở bước 4 | Nếu kết quả nghiêng hẳn một miền thì thử repeat khác; mỗi lần thử là một lần train |
| Chọn checkpoint | Val = US 2.846 + VN 500 gộp, nên checkpoint chọn theo accuracy chung | Ghi rõ trong báo cáo; có thể chấm thêm từng checkpoint top-3 |
| Nhãn VN chưa duyệt | Nhãn train bẩn làm giảm trần chất lượng; nhãn test bẩn làm số VN thấp giả | Duyệt tay tập test (bước 0); tập train chấp nhận nhiễu |
| `max_label_length` 25 | 425/2.000 nhãn test VN dài hơn 25 ký tự, vẫn nằm ngoài phạm vi; split cũng loại nhãn train dài | Muốn nâng ngưỡng thì phải khởi tạo lại một phần PARSeq. Đây là quyết định riêng, không nằm trong nhánh này |
| Phạm vi test | Code đã có golden test, nhưng **chưa** chạy train/crawl thật; `tests/test_train_utils.py::test_compose_all_configs` (cần hydra) chưa chạy trên máy viết code | Chạy `python -m pytest -q tests/test_train_utils.py` trên máy có `.venv` trước khi train |

## Bước tiếp theo

| Việc | Người làm | Khi nào |
|---|---|---|
| Duyệt tay nhãn test VN (bước 0) | người chạy thí nghiệm | trước khi train |
| Bước 1–5: crawl, chia, build, dựng `lmdb_vn`, EDA (khoảng nửa ngày, phụ thuộc mạng) | người chạy thí nghiệm | trước buổi checkpoint 2 |
| Bước 6–7: train hai model (1–2 đêm CPU, hoặc Colab) rồi chấm | người chạy thí nghiệm | trước buổi checkpoint 2 |
| Cập nhật báo cáo: mục dữ liệu (thêm tập train/val VN) và mục kết quả (bảng 3 dòng ở trên) | người viết báo cáo | sau khi chấm |
