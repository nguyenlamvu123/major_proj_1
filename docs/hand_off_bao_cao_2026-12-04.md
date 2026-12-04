# Bàn giao: hoàn thiện báo cáo `BAO_CAO_TONG_KET_DAT_LIEU_HUAN_LUYEN.md` (04/12/2026)

- **Mục đích:** giao phần việc còn lại của báo cáo cho máy chạy E1/E2.
- **Người đọc:** AI trên máy chạy E1/E2, tức máy có log TensorBoard và checkpoint của E1, E2.
- **Phạm vi:** chỉ phần việc còn lại của báo cáo trên nhánh `17-bao-cao-gop-y`. Không gồm sửa code của các nhánh 18/19/20.
- Tài liệu bàn giao trước đó, `docs/hand_off_nhanh_c_2026-12-03.md` trên nhánh `20-finetune-vn`, viết trước khi C chạy xong. Từ nay dùng tài liệu này.

## 1. Trạng thái hiện tại

**Git**
- `origin/17-bao-cao-gop-y` là bản báo cáo chuẩn, đã có mọi kết quả.
- Hai commit của bạn trên `origin/17-bao-cao-gop-y_` (`bd3ab2e`, `e5f599b`) đã được cherry-pick sang thành `d9bda19` và `7e34cdc`, nội dung giữ nguyên. Không làm tiếp trên `17-bao-cao-gop-y_`, vì nhánh đó dựng trên lịch sử cũ, từ trước khi gộp commit.

**Báo cáo đã có (máy admin3t đối chiếu với file nguồn ngày 04/12/2026)**
- **Mục 1.4:** bảng supervised in-domain VN A/B/C, gồm:
  - E1 zero-shot và E2, lấy từ khối kết quả E1/E2 của bạn;
  - mốc `parseq_ft` gốc trên 500 mẫu test VN 1b, chấm trực tiếp;
  - C best (epoch 9) và C last (epoch 29);
  - phần nhận xét và các ghi chú bắt buộc.
- **Kết luận chính ở mục 1.4:**
  - C không cải thiện VN so với mốc của chính nó: 26,60% → 26,40% (best) / 27,20% (last).
  - C làm US tụt 4,25 điểm (best) / 6,25 điểm (last).
  - B so với A trên cùng 500 mẫu: 19,40% → 17,80%. Nhưng E2 chỉ train 30 epoch, còn E1 train 50 epoch.
- **Commit `8a16d8d`** sửa các câu sai và câu lỗi thời ở mục 1.0, 1.2, 1.4, 2.1, 2.2, 2.3, 2.4. Mục 1.2 thêm câu cảnh báo "Mọi số liệu VN đều chịu rủi ro nhãn nhiễu".

**Kết quả C kèm theo commit này**, trong `reports/nhanh_c/` (khoảng 0,7 MB, không có checkpoint):

| File | Nội dung |
|---|---|
| `parseq_ft_vn_c/2026-12-03_17-56-38/events.out.tfevents.*` | Log TensorBoard của C, dùng để vẽ đường cong |
| `.../eval_{best,last}_test_{us,vn}.{csv,summary.json}` | Kết quả chấm từng mẫu và số tổng hợp, đã nằm trong báo cáo |
| `.../pick_ckpt.json`, `hparams.yaml`, `config/`, `DONE` | Checkpoint được chọn (epoch 9, val 37,56%) và cấu hình run |
| `NGUON.txt`, `layout_ft.json` | Nguồn dữ liệu 1b trên admin3t; bố cục LMDB fine-tune của C |

- Checkpoint của C (khoảng 1,5 GB) chỉ nằm trên admin3t, nên **không chấm lại C được ở máy bạn**.
- `reports/parseq_ft_vn500.{csv,summary.json}` (mốc của C) đã có trong git từ commit `e9045a4`.

## 2. Đồng bộ git

```bash
git fetch origin
git status                                              # phải sạch trước khi chuyển nhánh
git log --oneline origin/17-bao-cao-gop-y_..HEAD        # nếu đang đứng trên nhánh _, kiểm còn commit nào chưa push
git switch -C 17-bao-cao-gop-y origin/17-bao-cao-gop-y  # nhánh local trỏ đúng bản trên origin
```

Nếu lệnh `git log` ở trên còn in ra commit nào, dừng lại và hỏi người dùng trước khi `switch -C`, vì lệnh đó bỏ các commit chưa push trên nhánh local.

## 3. Việc cần làm (theo thứ tự)

### V1. Mục 2.5: đường cong huấn luyện của E1, E2, C

Mục 2.5 hiện chỉ có 4 model cũ, và bảng "Tổng hợp các model đã train" vẫn ghi "cập nhật 15/11/2026". Mục 2.3 đã hứa có đồ thị `val_accuracy` theo epoch cho E1.

`train_curves` nhận một thư mục `--runs` duy nhất, mà run E1/E2 (ổ ngoài) và run C (`reports/nhanh_c/`) lại nằm ở hai nơi. Cách làm: tạo một thư mục tạm chứa symlink tới cả hai. Ghi kết quả ra **thư mục con riêng**, để không ghi đè `reports/figures/train_curves.{md,json}` của 4 model cũ.

```bash
RUNS_E1E2=/media/zaibachkhoa/AC84-F995/runs        # sửa cho đúng thư mục runs chứa crnn/ và crnn_mix/
T=$(mktemp -d)
ln -s "$RUNS_E1E2/crnn"     "$T/crnn"               # E1: run 2026-12-02_01-41-04
ln -s "$RUNS_E1E2/crnn_mix" "$T/crnn_mix"           # E2: run 2026-12-03_12-00-03
ln -s "$PWD/reports/nhanh_c/parseq_ft_vn_c" "$T/parseq_ft_vn_c"
PYTHONPATH=src:third_party/parseq .venv/bin/python -m trademark_ocr.train_curves \
  --runs "$T" --models crnn,crnn_mix,parseq_ft_vn_c --out-dir reports/figures/e1_e2_c
```

- Thư mục `crnn/` có thể chứa run cũ ngoài E1. Kiểm dòng `[train_curves] crnn: ...` in ra có đúng run `2026-12-02_01-41-04` không. Nếu sai, symlink thẳng tới thư mục của run đó, đặt bên trong một thư mục model riêng.
- Đã thử trên admin3t với C: đọc đủ 30 điểm, `val_accuracy` tốt nhất 37,56%. `val_loss` thấp nhất ở epoch 28 (3,1848); kết luận của công cụ là "gần bão hoà, chưa rõ overfit".

Cần viết vào báo cáo:
1. Thêm ba dòng E1, E2, C vào bảng "Tổng hợp các model đã train" và sửa ngày ở tiêu đề.
2. Thêm hình và một đoạn đọc hình cho mỗi run, theo cách đọc đã viết ở mục 2.5. Mỗi run có điểm riêng cần nêu:
   - **E1:** run có resume sau các lần mất điện. Công cụ tự nối các file events; kiểm lại chỗ nối trên hình. Có điểm SWA ở cuối.
   - **E2:** val trộn 2.846 US + 500 VN, nên `val_accuracy` chủ yếu phản ánh US.
   - **C:** val chỉ có VN, 394 mẫu dùng được, mỗi mẫu bằng 0,25 điểm. Đường gần như phẳng (36,04% → đỉnh 37,56% → 36,55%) trong khi `val_loss` giảm đều 4,52 → 3,19. Từ khoảng epoch 22 trở đi, SWA được bật.
3. Commit các file PNG/MD/JSON trong `reports/figures/e1_e2_c/`. Đường dẫn này không bị `.gitignore` chặn; chỉ `reports/*.json` ở cấp đầu bị chặn.

### V2. Mục 2.3: câu trạng thái đã cũ

Câu "Trạng thái kết quả tới **15/11/2026**" ngay trên bảng mục 2.3 đã cũ, vì bảng đã có E1 (02/12). Sửa thành ngày cập nhật thật.

### V3. Góp ý số 6: chấm E1 trên tập con của train

Làm theo `docs/p2_baseline_scratch.md` **mục B** trên nhánh `18-baseline-scratch`:
1. Dựng LMDB `train_sample`: 2.846 mẫu, seed 1111.
2. Chấm `crnn` (E1, checkpoint `2026-12-02_01-41-04`) và các model khác còn checkpoint.
3. So với `val_accuracy` của chính checkpoint đó.

Ghi kết quả vào báo cáo (mục 2.5, đoạn về "val tốt hơn train"), cập nhật dòng 6 của bảng mục 4 và bảng "Bước tiếp theo".

### V4. Mục 4: cập nhật bảng "Bước tiếp theo"

Gạch các việc đã xong sau V1–V3.

## 4. Không làm

- **Không tự làm khi người dùng chưa quyết:**
  - chạy lại C, dò `lr`/epoch cho C;
  - chạy lại E2 50 epoch;
  - xoá `origin/17-bao-cao-gop-y_`.
- **Không sửa các số đã đối chiếu:** C, mốc `parseq_ft` 500 mẫu, và các số E1/E2 đang khớp nhau giữa các chỗ trong báo cáo. Nếu thấy lệch so với file nguồn trên máy bạn, ghi rõ chỗ lệch rồi hỏi người dùng.
- **Không đụng dữ liệu:** không chia lại VN, không ghi đè `test_vn`, không so số test 500 mẫu với bảng zero-shot 2.000 mẫu.
- **Git:**
  - Không force-push `17-bao-cao-gop-y`.
  - Không push các nhánh `backup-*`.
  - Commit lên `17-bao-cao-gop-y`; việc push do người dùng quyết.
- **Không sửa code `error_analysis`** (nhóm "chỉ sai dấu" thực ra lẫn hoa/thường) trong đợt này. Sửa code cần test theo quy ước của repo, nên làm ở nhánh riêng.

**Cách viết:**
- Số theo định dạng Việt Nam (1.000,5; dd/mm/yyyy).
- Tách dữ kiện với nhận định.
- Không kết luận mạnh hơn số liệu. Ví dụ: hai run khác cả số epoch lẫn khởi tạo thì không quy chênh lệch cho riêng một yếu tố.

## 5. Bước tiếp theo

| Việc | Người làm | Thời hạn |
|---|---|---|
| V1–V4 ở mục 3, commit lên `17-bao-cao-gop-y` | AI máy chạy E1/E2 | trước checkpoint 2 |
| Push `17-bao-cao-gop-y`, `20-finetune-vn` | người dùng | sau khi rà lại |
| Duyệt tay nhãn VN; gán nhãn ngôn ngữ khoảng 200 mẫu (góp ý số 4); hỏi lại người góp ý số 7 | nhóm đồ án | trước checkpoint 2 |
| Quyết định có dò `lr`/epoch cho C và chạy lại E2 50 epoch không (nếu dò thì chỉ nhìn val VN) | nhóm đồ án | trước checkpoint 2 |

Nội dung bàn giao do AI soạn trên máy admin3t; người dùng rà lại trước khi giao việc.
