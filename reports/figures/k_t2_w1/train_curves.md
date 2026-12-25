# Đường cong huấn luyện

Sinh tự động bởi `python -m trademark_ocr.train_curves` từ log TensorBoard của từng run. `epoch` đánh số từ 1, tính dồn qua các lần train tiếp. Loss train tính trên ảnh đã augment nên thường cao hơn val_loss — so **xu hướng** hai đường, không so độ lớn.

## captcha_ctc

Run `captcha_ctc/2026-12-22_19-27-41` — **train xong** (`DONE`).

![captcha_ctc](train_curves_captcha_ctc.png)

| epoch | loss train | val_loss | val_accuracy (%) | val 1−NED (%) | ghi chú |
|---|---|---|---|---|---|
| 1 | 5,8511 | 3,5043 | 0,00 | 0,00 |  |
| 2 | 3,4403 | 3,3683 | 0,00 | 0,00 |  |
| 3 | 3,3709 | 3,3247 | 0,00 | 0,00 |  |
| 4 | 3,3000 | 3,0743 | 0,00 | 3,18 |  |
| 5 | 2,8112 | 1,3497 | 15,92 | 65,04 |  |
| 6 | 1,6841 | 0,7648 | 57,48 | 81,12 |  |
| 7 | 1,2707 | 0,6383 | 66,51 | 83,63 |  |
| 8 | 1,1079 | 0,6048 | 69,04 | 84,77 |  |
| 9 | 1,0219 | 0,5680 | 71,15 | 85,06 |  |
| 10 | 0,9550 | 0,5452 | 72,73 | 85,46 |  |
| 11 | 0,9180 | 0,5333 | 74,07 | 85,95 |  |
| 12 | 0,8770 | 0,5219 | 74,81 | 86,06 |  |
| 13 | 0,8592 | 0,5157 | 75,26 | 86,48 |  |
| 14 | 0,8361 | 0,5065 | 75,83 | 86,33 |  |
| 15 | 0,8219 | 0,5048 | 76,18 | 86,43 |  |
| 16 | 0,8045 | 0,5008 | 76,46 | 86,53 |  |
| 17 | 0,8001 | 0,4986 | 76,46 | 86,79 |  |
| 18 | 0,7924 | 0,4928 | 76,70 | 86,78 |  |
| 19 | 0,7866 | 0,4874 | 77,09 | 86,91 |  |
| 20 | 0,7780 | 0,4855 | 77,13 | 86,88 | tốt nhất |

**Kết luận:** chưa thấy overfit: val_loss vẫn giảm tới epoch 20 (0,4855); model còn học thêm được.

## parseq_ft_synth

Run `parseq_ft_synth/2026-12-22_22-34-50` — **train xong** (`DONE`).

![parseq_ft_synth](train_curves_parseq_ft_synth.png)

| epoch | loss train | val_loss | val_accuracy (%) | val 1−NED (%) | ghi chú |
|---|---|---|---|---|---|
| 1 | 0,6921 | 0,5229 | 88,86 | 96,17 |  |
| 2 | 0,5601 | 0,5131 | 89,04 | 96,17 | tốt nhất |

**Kết luận:** mới có 2 epoch có val_loss — chưa đủ để kết luận.

## parseq_ft_wipo

Run `parseq_ft_wipo/2026-12-24_17-30-19` — **train xong** (`DONE`).

![parseq_ft_wipo](train_curves_parseq_ft_wipo.png)

| epoch | loss train | val_loss | val_accuracy (%) | val 1−NED (%) | ghi chú |
|---|---|---|---|---|---|
| 1 | 1,1813 | 0,6872 | 84,60 | 94,14 |  |
| 2 | 0,9011 | 0,6953 | 85,34 | 94,58 |  |
| 3 | 0,8251 | 0,6898 | 85,49 | 94,59 | tốt nhất |

**Kết luận:** val_loss thấp nhất ở epoch 1 (0,6872), 2 epoch sau đó đi ngang (epoch cuối 0,6898, +0%) — gần bão hoà, chưa rõ overfit.
