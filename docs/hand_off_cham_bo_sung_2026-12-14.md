# Bàn giao: chấm bổ sung cho H3/H4/H5 (14/12/2026)

- **Mục đích:** chạy các lượt chấm còn thiếu để báo cáo kết luận được góp ý #1 (trộn US + VN / fine-tune trên VN). **Chỉ chấm, không train.**
- **Người đọc:** người hoặc AI làm việc trên máy đã chạy các nhánh `exp/huong3-vn-upper`, `exp/huong4-logo-us-5k`, `exp/huong5-vn-ip-1k`. Checkpoint và LMDB của H3/H4/H5 chỉ có trên máy đó.
- **Phạm vi:** 6 việc ở mục 2. Không train, không chia lại dữ liệu, không ghi đè `data/lmdb/test/test_vn`, không đổi tên hay xoá run.
- **Mốc tài liệu:** nhánh `24-sap-xep-bao-cao` (tách từ `17-bao-cao-gop-y` @ `d168c95`). Báo cáo đầy đủ đã gộp H3/H4/H5 vào **mục 2.7**; đọc mục đó trước.

## 1. Vì sao cần chấm thêm

| Thí nghiệm | Đã có | Còn thiếu | Hệ quả |
|---|---|---|---|
| H4 (thêm 2.751 logo US) | US 90,17%, tăng rõ so với mốc 88,69% (đúng thêm 61, sai thêm 19, p < 0,001); nhóm logo 40,9% → 46,7% | Chưa chấm VN | Chưa trả lời được "thêm logo có giúp VN không", mà đó là lý do làm H4 |
| H5 (thêm 1.864 mẫu IP Vietnam) | Test riêng 233 mẫu: 56,22% | Chưa có mốc `parseq_ft` trên cùng 233 mẫu; chưa chấm trên VN 500/2.000 | Chưa biết 56,22% là nhờ fine-tune hay vốn đã đạt. Val đạt 61,37% ngay sau epoch đầu rồi gần như không đổi |
| H3, H4, H5 | Kết quả chấm `last.ckpt` | Epoch thật trong `last.ckpt` | Báo cáo đang ghi epoch suy ra từ log (H3 = 28, H4 = 14, H5 = 13, đếm từ 0) |
| H3, H4, H5 | Đồ thị từng run | Tiêu đề ảnh sai ("chưa xong hoặc đang train") | Do thư mục run thiếu file đánh dấu `DONE` |
| H3, H4, H5 | Cấu hình, số epoch | Máy chạy, thời gian train | Báo cáo chưa ghi được phần "quá trình" của ba run |

## 2. Việc cần làm

### Chuẩn bị chung

- Môi trường như mục 3 báo cáo: `export PYTHONPATH="$PWD/compat:$PWD/src:$PWD/third_party/parseq"`.
- Checkpoint (đường dẫn tương đối gốc repo, lấy từ các `*.summary.json` đã commit):
  - mốc `parseq_ft`: `data/runs/parseq_ft/2026-11-05_20-59-08/checkpoints/last.ckpt`
  - H4 best: `data/runs/parseq_ft_logo5k/2026-12-12_11-19-21/checkpoints/epoch=12-step=10972-val_accuracy=90.6535-val_NED=96.8960.ckpt`
  - H5 best: `data/runs/parseq_ft_vn_ip5/2026-12-11_20-45-37/checkpoints/epoch=11-step=1404-val_accuracy=62.2318-val_NED=83.2908.ckpt`
- Bộ test, **giữ nhãn gốc** (không dùng bản viết HOA):
  - VN 500 (test 1b): `data/lmdb/test/test_vn`. Kiểm `num-samples` = 500 trước khi chấm.
  - VN 2.000 gốc: `data/lmdb/test/test_vn_full2000_backup`. Kiểm `num-samples` = 2.000.
  - Test H5: đúng LMDB 233 mẫu đã dùng khi chấm H5 (summary ghi `subset: test_vn_ip5`).
- CLI `python -m trademark_ocr.evaluate` chỉ nhận `--subset test_us|test_vn|val`. Với bộ khác, gọi thẳng `run()`; hàm này đọc `<data_root>/lmdb/test/<subset>`:

  ```bash
  python - <<'EOF'
  from trademark_ocr.evaluate import run
  run(ckpt="<checkpoint>", subset="<tên thư mục trong lmdb/test>", data_root="<thư mục chứa lmdb/>",
      out="data/eval_bo_sung/<tên>.csv", device="cpu", batch_size=16, num_workers=0)
  EOF
  ```

  Ví dụ VN 2.000: `subset="test_vn_full2000_backup", data_root="data"`.
- **Ghi CSV vào `data/eval_bo_sung/`** (thư mục `data/` bị `.gitignore`). `run()` ghi thêm `<tên>.summary.json` cạnh CSV.

### Việc 1 — Mốc `parseq_ft` trên test H5 (bắt buộc, làm trước)

1. Chấm mốc `parseq_ft` trên đúng 233 mẫu test H5 → `data/eval_bo_sung/parseq_ft_test_vn_ip5.csv`.
2. Nếu tiện, chấm thêm mốc trên 233 mẫu val H5. Con số này cho biết val H5 lúc chưa fine-tune là bao nhiêu, để so với 61,37% sau epoch đầu.
3. So từng mẫu với `reports/huong5/eval_best_test_vn_ip5.csv` (cách so ở mục 3).

### Việc 2 — H4 trên VN (bắt buộc)

1. Chấm H4 best trên VN 500 và VN 2.000 → `h4_best_vn500.csv`, `h4_best_vn2000.csv`.
2. So từng mẫu với mốc trên cùng bộ. Số mốc đã có: VN 500 bỏ hoa/thường 40,80% (strict 26,60%); VN 2.000 bỏ hoa/thường 41,05% (strict 27,60%). CSV mốc (`reports/parseq_ft_vn500.csv`, `reports/parseq_ft_vn.csv`) bị `.gitignore` nên có thể không có trên máy này. Nếu không có, chấm lại mốc trên cùng hai bộ → `parseq_ft_vn500.csv`, `parseq_ft_vn2000.csv`, và kiểm số khớp với hai số trên.

### Việc 3 — H5 trên VN (bắt buộc, kiểm chồng lấn trước)

H5 crawl từ cùng nguồn với bộ VN 2.000 (IP Vietnam / WIPO Publish). Trên các CSV đã commit, 3/233 nhãn test H5 trùng một nhãn trong VN 2.000 và 1 nhãn trùng test VN 500. Vì vậy train của H5 có thể chứa mẫu của test VN.

1. **Kiểm chồng lấn** giữa train + val H5 (2.097 mẫu) và VN 2.000 gốc:
   - theo số đơn, nếu dữ liệu crawl H5 còn giữ số đơn (CSV crawl hoặc `meta-*` trong LMDB);
   - theo nhãn: chuẩn hoá NFC, bỏ khoảng trắng đầu/cuối, viết HOA, rồi so bằng nhau.
   - Ghi ra: số mẫu VN 2.000 trùng, số mẫu VN 500 trùng, và cách so đã dùng. Danh sách `idx` trùng lưu vào `data/eval_bo_sung/trung_h5_vn2000.txt`, không commit.
   - Kiểm thêm chồng lấn giữa train H5 và test H5 theo cùng cách (chia 8/1/1 ngẫu nhiên, chưa chia theo nhóm).
2. Chấm H5 best trên VN 500 và VN 2.000 → `h5_best_vn500.csv`, `h5_best_vn2000.csv`.
3. So từng mẫu với mốc hai lần: trên toàn bộ, và trên phần không chồng lấn (bỏ các `idx` trùng ở bước 1, ghi rõ còn bao nhiêu mẫu).

### Việc 4 — Epoch thật trong `last.ckpt` (vài giây)

Với `last.ckpt` của H3, H4 và H5:

```bash
python -c "import torch,sys; c=torch.load(sys.argv[1], map_location='cpu', weights_only=False); print(c['epoch'], c['global_step'])" <đường dẫn last.ckpt>
```

Báo cáo đang ghi theo suy luận từ log: H3 = 28, H4 = 14, H5 = 13 (đếm từ 0). Nếu khác thì ghi số đọc được.

### Việc 5 — Vẽ lại đồ thị H3/H4/H5 (vài giây)

1. Mở log của từng run, xác nhận đã chạy đủ số epoch đặt trong `config/config.yaml` (30 / 15 / 30). Chỉ khi đủ mới tạo file đánh dấu:

   ```bash
   touch data/runs/parseq_ft_vn_upper/2026-12-11_00-05-04/DONE \
         data/runs/parseq_ft_logo5k/2026-12-12_11-19-21/DONE \
         data/runs/parseq_ft_vn_ip5/2026-12-11_20-45-37/DONE
   ```

2. Vẽ lại:

   ```bash
   python -m trademark_ocr.train_curves --runs data/runs \
     --models parseq_ft_vn_upper,parseq_ft_logo5k,parseq_ft_vn_ip5 --out-dir reports/figures/huong345
   ```

   Lệnh này ghi đè `train_curves.json/.md` trong thư mục đó, nên phải truyền đủ cả ba model. Tiêu đề ảnh phải đổi thành "train xong". `val_loss_so_sanh.*` không bị ảnh hưởng.
3. Chú thích "train/val" đè lên nhãn cuối đường val ở ảnh H4 là lỗi trình bày của `train_curves`. Việc này sửa riêng (cần test); không sửa ở đây.

### Việc 6 — Ghi nhận quá trình train

Cho từng run H3, H4, H5, ghi:

- máy chạy: CPU, RAM, GPU nếu có;
- thời gian train: giờ bắt đầu và kết thúc, lấy từ log hoặc thời điểm ghi file tfevents đầu và cuối;
- riêng H4: batch size, lần hết RAM ở epoch 0 xảy ra với cấu hình nào, lần bị dừng sau epoch 4 do giới hạn gì, và lệnh `--resume` đã dùng.

## 3. Cách so từng mẫu

- Khớp mẫu theo `idx` giữa hai CSV chấm **cùng một LMDB**. Cột `serial_number` có thể trống, nên không dùng.
- Trước khi so, kiểm hai CSV có cùng tập `idx`, và nhãn viết HOA trùng nhau ở mọi `idx`. Lệch thì dừng lại, không so.
- Với mỗi thước đo, gồm `correct_nocase` (chính) và `correct` (strict):
  - đếm số mẫu model mới đúng mà mốc sai ("đúng thêm"), và số mẫu mốc đúng mà model mới sai ("sai thêm");
  - p là kiểm định dấu hai phía: binomial với xác suất 0,5 trên tổng hai số đó.
- Script so sánh để ngoài repo, không commit. Nếu muốn đưa vào repo thì phải kèm test golden-file theo quy ước của dự án.

## 4. Ràng buộc bắt buộc

- **Dữ liệu cá nhân:** nhãn VN có thể chứa họ tên và số điện thoại.
  - Không in nhãn VN ra terminal, log, chat hay tài liệu. Mọi kết quả chỉ ghi số đếm.
  - **Không commit CSV chấm VN** (có cột `gt` và `pred`).
  - Các CSV VN đã commit trước đây trong `reports/huong3/`, `reports/huong5/`, `reports/error_analysis/` giữ nguyên; người dùng sẽ quyết định cách xử lý.
- **Thước đo:** chính là accuracy bỏ hoa/thường; strict là số phụ, ghi trong ngoặc. Char-accuracy (1 − CER) vẫn phân biệt hoa/thường.
- **Epoch:** ghi theo tên file checkpoint, đếm từ 0.
- **Không sửa** `BAO_CAO_TONG_KET_DAT_LIEU_HUAN_LUYEN.md` và `BAO_CAO_TONG_KET_DAT_LIEU_HUAN_LUYEN4person.md`. Người viết báo cáo sẽ điền số, để tránh xung đột khi gộp nhánh.

## 5. Kết quả cần giao lại

Commit lên nhánh mới `25-cham-bo-sung`, tách từ `24-sap-xep-bao-cao`. Việc push do người dùng làm. Commit gồm:

1. `reports/cham_bo_sung/*.summary.json`: chép từ `data/eval_bo_sung/`.
2. `reports/cham_bo_sung/ket_qua.md`, gồm:
   - bảng số: model, bộ test, n, bỏ hoa/thường, strict, char, accuracy trên mẫu chấm được;
   - kết quả so từng mẫu với mốc, có số mẫu và p;
   - số mẫu chồng lấn ở việc 3, kèm cách so;
   - epoch và step thật của ba `last.ckpt`;
   - thông tin quá trình train ở việc 6;
   - lệnh đã chạy.
3. Ảnh và `train_curves.json/.md` vẽ lại trong `reports/figures/huong345/`.

Commit message ghi "Tài liệu và kết quả chấm, không cần test" nếu không có code mới.

## 6. Bước tiếp theo

| Việc | Người làm | Thời hạn |
|---|---|---|
| Việc 1–6 ở trên, commit lên `25-cham-bo-sung` | người chạy thí nghiệm trên máy H3–H5 | trước checkpoint 2 (ngày chưa chốt) |
| Push nhánh `25-cham-bo-sung` | người dùng | sau khi xem lại kết quả |
| Điền số vào báo cáo mục 1.4, 2.7, bảng phản hồi góp ý #1 | người viết báo cáo | sau khi nhận nhánh `25-cham-bo-sung` |
