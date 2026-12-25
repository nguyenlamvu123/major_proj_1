# Số tổng hợp W1 (`parseq_ft_wipo`, run `2026-12-24_17-30-19`)

Các file trong thư mục này chỉ có số. Không có nhãn, dự đoán hay serial, vì nhãn VN/WIPO có thể chứa họ tên và số điện thoại.

| File | Nội dung |
|---|---|
| `eval_best_{test_us,test_vn,synth_heldout}.summary.json` | Tóm tắt của `trademark_ocr.evaluate` cho checkpoint epoch 2 (giống hệt `last.ckpt`) |
| `so_sanh_w1.txt` | W1 so với `parseq_ft` và T2: US, VN 2.000, VN 500, theo nhóm nhãn, held-out tổng hợp, McNemar exact hai phía, kiểm rò rỉ serial |
| `bang_nhom_w1.txt` | Số theo nhóm của Bảng A/C (mục 2.4 báo cáo đầy đủ); W1 so với C2a/C2b trên VN 500 |

- File CSV từng mẫu (có nhãn gốc) chỉ nằm trên máy craw, trong `data/runs/parseq_ft_wipo/2026-12-24_17-30-19/`. Repo không chứa chúng.
- Hai file `.txt` sinh bằng `so_sanh_w1.py` và `bang_nhom_w1.py` trên máy craw.
- Số K và T2 ở `reports/k/` và `reports/t2/`. Đường cong ở `reports/figures/k_t2_w1/`.
- Diễn giải và caveat: `BAO_CAO_TONG_KET_DAT_LIEU_HUAN_LUYEN.md`, mục 2.8.
