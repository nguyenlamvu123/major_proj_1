# Bộ 20 câu hỏi – đáp án bảo vệ đồ án

> Tài liệu ôn vấn đáp, bám theo số liệu trong `BAO_CAO_TONG_KET_DAT_LIEU_HUAN_LUYEN.md` và bản đọc nhanh `BAO_CAO_TONG_KET_DAT_LIEU_HUAN_LUYEN4person.md`. Nguyên tắc trả lời: **nêu dữ kiện trước, nhận định sau**, không nói mạnh hơn số liệu. Trước khi bảo vệ nên mở lại báo cáo đối chiếu từng con số.

## Phần A — Bài toán và dữ liệu (câu 1–6)

### Câu 1. Bài toán của đồ án là gì? Đầu vào, đầu ra, phạm vi?

**Trả lời:** Bài toán là **nhận dạng chuỗi ký tự trong ảnh nhãn hiệu** (text recognition), không phải phát hiện vùng chữ (detection). Đầu vào là ảnh đã crop vùng word mark; đầu ra là chuỗi ký tự của nhãn. Dữ liệu chính là ảnh nhãn hiệu tiếng Anh từ USPTO (Text Trademark v2), kèm một bộ test tiếng Việt để đo khả năng tổng quát sang miền khác. Đồ án **không** giải bài toán đọc hiểu ngữ nghĩa hay phân loại nhãn hiệu; chỉ so chuỗi dự đoán với chuỗi nhãn.

### Câu 2. Dữ liệu lấy từ đâu, bao nhiêu mẫu, tiền xử lý thế nào?

**Trả lời:** Nguồn là USPTO Text Trademark v2 (ảnh crop quanh word mark). Sau khi lọc nhãn rỗng và ảnh hỏng còn **56.923 mẫu**. Chia thành **train 51.230 / val 2.846 / test_us 2.847**. Bộ VN (`test_vn`) gốc 2.000 mẫu lấy từ dữ liệu Việt Nam/đa ngữ. Ảnh được chuẩn hoá kích thước theo cấu hình của từng mô hình; nhãn giữ dạng NFC, **chưa** chuẩn hoá hoa/thường hay bỏ dấu.

### Câu 3. Vì sao chia train/val/test theo `serial_number` mà không chia ngẫu nhiên theo ảnh?

**Trả lời:** Vì một nhãn hiệu (một `serial_number`) có thể có nhiều ảnh/biến thể gần giống nhau. Nếu chia ngẫu nhiên theo ảnh, các ảnh cùng serial sẽ xuất hiện ở cả train và test, mô hình chỉ cần "nhớ" mẫu là đúng — kết quả bị **lạc quan giả tạo** (rò rỉ dữ liệu). Chia theo `serial_number` bảo đảm test là nhãn hiệu **chưa từng thấy**, phản ánh đúng khả năng tổng quát.

### Câu 4. "Thiết kế 1b" cho bộ test VN là gì và vì sao phải tách?

**Trả lời:** `test_vn` gốc có 2.000 mẫu. Để có thể **train có giám sát trên VN** mà vẫn giữ một test in-domain sạch, nhóm tách 2.000 mẫu thành **1.000 train / 500 val / 500 test** (seed 1111, stratified), gọi là thiết kế 1b. Test 500 mẫu này tách biệt hoàn toàn với train/val. Bản gốc 2.000 được backup (`test_vn_full2000_backup`). Vì vậy **không được so trực tiếp** con số trên 500 mẫu với bảng zero-shot 2.000 mẫu — hai tập khác nhau.

### Câu 5. Nhãn tiếng Việt có vấn đề gì? Ảnh hưởng đến kết luận ra sao?

**Trả lời:** Nhãn lấy từ `word_mark` gốc nhưng nhiều mẫu chứa **cả cụm/tên đầy đủ** thay vì chỉ phần word mark, có nhãn nhiễu (kể cả chuỗi trông giống số điện thoại). Vì vậy mọi số liệu VN nên đọc là **cận dưới**; cần duyệt tay trước khi kết luận. Đồ án ghi rõ điều này và **không** dùng chênh lệch vài phần trăm trên VN để khẳng định mô hình này hơn mô hình kia.

### Câu 6. Charset 217 ký tự gồm gì? "Coverage 77,8%" nghĩa là gì và 22,2% còn lại đi đâu?

**Trả lời:** Charset 217 ký tự theo bộ US (chữ, số, ký hiệu). "Coverage 77,8%" là tỉ lệ mẫu **nằm trong phạm vi model có thể đúng**: nhãn không quá `max_label_length = 25` ký tự và mọi ký tự thuộc charset. Trên test VN 500, có **107 nhãn dài hơn 25 ký tự** và **22 nhãn chứa ký tự ngoài charset**; các mẫu này **luôn bị tính sai** ở mọi mô hình. Vì vậy trần lý thuyết của test VN 500 là 77,8%; nếu chỉ chấm 389 mẫu trong phạm vi thì C best đạt 33,93% (thay vì 26,40% trên toàn bộ 500).

## Phần B — Mô hình và huấn luyện (câu 7–12)

### Câu 7. Vì sao chọn 4 kiến trúc này? CTC khác attention decoder ở đâu?

**Trả lời:** Bốn hướng đại diện: **CRNN** (CNN + BiLSTM + CTC) là baseline cổ điển; **SVTR-CTC** (Transformer + CTC) hiện đại hơn; **TRBA** (TPS + ResNet + BiLSTM + Attention) đại diện decoder tự hồi quy; **PARSeq** (transformer encoder–decoder) là mô hình mạnh có pretrained. **CTC** căn chuỗi đặc trưng với nhãn mà không cần căn từng ký tự, dùng token `blank` rồi gộp khi decode. **Attention decoder** sinh ký tự tuần tự và dùng `EOS` để dừng, linh hoạt hơn nhưng cần cơ chế decode riêng. Việc có cả hai nhánh giúp so sánh công bằng giữa "CTC + CNN" và "attention + transformer".

### Câu 8. Quy trình huấn luyện và chọn checkpoint thế nào? Vì sao `last.ckpt` có thể không phải epoch cuối?

**Trả lời:** Train qua `third_party/parseq/train.py` + Hydra, cùng LMDB và charset; theo dõi `val_accuracy`/`val_loss` mỗi epoch. **Chọn checkpoint chỉ dựa trên val, không nhìn test.** Với Lightning 2.6, `last.ckpt` chỉ được ghi lại ở epoch **lọt top-3 theo `val_accuracy`**, nên "checkpoint đem chấm" có thể là "epoch gần nhất lọt top-3", không nhất thiết là epoch cuối hay epoch tốt nhất. Đây là lý do có chỗ "val tốt nhất" và "val của checkpoint chấm" lệch nhau vài phần trăm.

### Câu 9. So sánh "fine-tune" với "train từ đầu" có thực sự công bằng không?

**Trả lời:** **Chưa hoàn toàn.** E1 chạy 50 epoch, `crnn_ft` 20 epoch, `svtrctc` 10 epoch — khác cả kiến trúc lẫn số epoch. Cặp gần công bằng nhất là `crnn` và `crnn_ft` bản 8 epoch (cùng cấu hình, chỉ khác khởi tạo), nhưng vẫn cần thêm thí nghiệm **cùng epoch** mới kết luận chắc "fine-tune thắng từ đầu". Trong báo cáo, nhận xét này đã được viết lại cho đúng mức.

### Câu 10. Vì sao loss train thường cao hơn `val_loss`? Có phải val "dễ" hơn train?

**Trả lời:** Không. `loss train` đo trên ảnh **đã augment**, ở **train mode** (BatchNorm dùng thống kê batch, dropout bật nếu có), và là trung bình cả epoch; `val_loss` đo ảnh **gốc**, ở **eval mode**, sau khi hết epoch. Hai đại lượng đo trong điều kiện khác nhau nên **không so trị tuyệt đối** được. Đồ án đã kiểm tra thực nghiệm: lấy 2.846 mẫu train (`train_sample`, seed 1111), chấm không augment, **6/6 checkpoint cho `train_sample ≥ val`** (chênh +0,18 đến +12,40 điểm). Ví dụ E1: val 82,33% nhưng train-sample 90,06%. Kết quả này phù hợp với giải thích "khác điều kiện đo", không cho thấy val dễ hơn train.

### Câu 11. SWA là gì? Có phải lúc nào cũng tốt hơn epoch cuối?

**Trả lời:** **SWA (Stochastic Weight Averaging)** lấy trung bình trọng số các epoch cuối rồi chạy thêm một epoch cập nhật BatchNorm. Nó **không luôn tốt hơn**: `svtrctc` sau SWA 70,52% so với epoch thường 71,82% (**kém 1,30 điểm**); `crnn_ft` bản 8 epoch 72,59% so với 74,07% (**kém 1,48 điểm**). Vì vậy khi cần kết luận phải chấm cả hai và ghi rõ đang chấm model nào. Điểm SWA cũng có thể chính là `last.ckpt` nếu nó lọt top-3 val.

### Câu 12. Vì sao PARSeq cho kết quả US cao nhất?

**Trả lời:** PARSeq là transformer encoder–decoder có **pretrained** (`baudm/parseq`) học từ dữ liệu lớn, rất phù hợp ảnh text; fine-tune trên 51.230 mẫu US cho **88,7% exact** trên test US — cao nhất trong bảng. Tuy nhiên trên VN zero-shot chỉ **27,6%** (41,1% nếu bỏ hoa/thường), cho thấy **khác miền** vẫn là nút thắt lớn hơn việc chọn kiến trúc.

## Phần C — Kết quả và diễn giải (câu 13–17)

### Câu 13. Các metric được định nghĩa thế nào? Vì sao exact thấp hơn char nhiều?

**Trả lời:**
- **exact**: đúng **toàn bộ chuỗi** (strict, phân biệt hoa/thường).
- **char accuracy** = `max(0, 1 − CER)`: đo ở mức ký tự, sai 1 ký tự chỉ trừ một phần.
- **1−NED**: mức chuỗi nhưng mềm hơn exact (khoảng cách sửa chuẩn hoá).
- **coverage**: tỉ lệ mẫu model **có thể** đúng (độ dài và charset), như câu 6.

Exact thấp hơn char nhiều là bình thường: một chuỗi dài 15 ký tự chỉ cần sai 1 ký tự là exact = 0, trong khi char vẫn ~93%. Vì vậy không nên chỉ nhìn một metric; báo cáo trình bày song song exact và char.

### Câu 14. Vì sao accuracy trên VN thấp (khoảng 20–27%)?

**Trả lời:** Đây là **nhiều nguyên nhân cộng gộp**, chưa tách riêng được: (1) **domain shift** US → VN (font, ngôn ngữ, cách trình bày); (2) **nhãn VN nhiễu**, chưa duyệt tay; (3) **coverage chỉ 77,8%** — nhiều nhãn quá dài hoặc chứa ký tự ngoài charset nên không thể đúng; (4) khác biệt dấu tiếng Việt. Vì vậy con số VN là **cận dưới**, và không nên so chênh lệch nhỏ giữa các mô hình trên VN để kết luận thắng/thua.

### Câu 15. Kết quả A/B/C trên cùng 500 mẫu VN nói lên điều gì?

**Trả lời:** (Dữ kiện, exact / char trên 500 mẫu)
- A/E1 (CRNN từ đầu, US-only, zero-shot): **19,40% / 24,27%**
- B/E2 (CRNN mix US+VN): **17,80% / 18,37%**
- Mốc `parseq_ft` gốc (chưa thấy VN): **26,60% / 34,85%**
- C best (epoch 9): **26,40% / 34,83%**; C last (epoch 29): **27,20% / 35,64%**

**Nhận định:** với 1.000 mẫu VN (788 hiệu dụng), cả **trộn (B)** lẫn **fine-tune 2 giai đoạn (C)** đều **chưa vượt mốc zero-shot cùng kiến trúc**, và cả hai đều **tụt US**. Kỳ vọng "học VN sẽ tăng mạnh accuracy VN" **chưa được xác nhận** ở quy mô/cấu hình hiện tại. Chênh lệch vài phần trăm nằm trong biên CI 95% (~±4,4 điểm với n=500), nên chưa kết luận được.

### Câu 16. Vì sao C (fine-tune VN) không cải thiện rõ so với baseline `parseq_ft`?

**Trả lời:** Trên cùng 500 mẫu, C best 26,40% so với baseline 26,60% (**−0,20 điểm exact**), char gần như ngang (34,83% vs 34,85%), nhưng US giảm 4,25 điểm. Có mấy dữ kiện liên quan: val VN **chỉ 394 mẫu dùng được** và gần như phẳng (36,04% → 37,56% → 36,55%), nên chọn checkpoint theo val kém tin cậy; `lr` 1,4e-4 là **giả định chưa dò**; số bước ít. Vì vậy **chưa thể kết luận fine-tune VN vô ích** — cần thêm dữ liệu/nhãn sạch và dò siêu tham số. Điều có thể nói chắc: ở cấu hình hiện tại, C **không tạo bước nhảy** và **quên miền US**.

### Câu 17. Vì sao E2 (trộn VN) lại kém hơn E1?

**Trả lời:** E2 thêm 1.000 mẫu VN (788 hiệu dụng) vào train, **đổi phân phối** và chia sẻ capacity; val của E2 trộn 2.846 US + 500 VN nên chủ yếu phản ánh US. Kết quả: US 74,53% so với E1 80,96% (**−6,43 điểm**), VN 500 17,80% so với E1 zero-shot 19,40% (**−1,60 điểm**). Tuy nhiên E2 chạy **30 epoch** còn E1 **50 epoch**, nên một phần chênh có thể do **ít epoch hơn**, không quy hết cho việc trộn VN. Muốn tách bạch phải chạy cùng ngân sách epoch.

## Phần D — Phản biện, hạn chế, mở rộng (câu 18–20)

### Câu 18. Kết quả có ý nghĩa thống kê không? Có tính khoảng tin cậy không?

**Trả lời:** Báo cáo **chưa tính CI cho mọi bảng**, nhưng có ghi ước lượng: test 500 mẫu có **CI 95% ~±4,4 điểm %** (ở tỉ lệ ~50%), test US 2.847 mẫu ~**±1,3 điểm %**. Hệ quả: chênh lệch **1–2 điểm trên 500 mẫu chưa kết luận được**; chênh US vài điểm (ví dụ C tụt 4,25 điểm) **vượt biên** nên đáng tin hơn. Nếu muốn chắc hơn, nên bổ sung **bootstrap CI** cho từng bảng.

### Câu 19. Hạn chế lớn nhất của đồ án là gì? Nếu làm lại sẽ ưu tiên gì?

**Trả lời:** Hạn chế: (1) nhãn VN **chưa duyệt tay**, nhiễu; (2) so fine-tune/from-scratch **chưa cùng ngân sách epoch**; (3) **coverage VN 77,8%**, charset chưa tối ưu cho tiếng Việt; (4) chưa có CI đầy đủ; (5) C chưa dò `lr`. Nếu làm lại, ưu tiên: duyệt/chuẩn hoá nhãn VN trước; xây `charset_test` và quy tắc dấu; chạy E2/C **cùng epoch** với E1; dò `lr` trên val VN; thêm baseline SVTR from-scratch cùng epoch; báo cáo CI.

### Câu 20. Đóng góp chính của đồ án là gì? Có vấn đề đạo đức/bản quyền dữ liệu không?

**Trả lời:** Đóng góp: (1) pipeline **tái lập được** từ dữ liệu → train → eval → báo cáo; (2) so sánh **nhiều kiến trúc trên cùng bộ dữ liệu**; (3) bộ test VN + **thiết kế 1b** tách in-domain; (4) phân tích val/train bằng `train_sample`; (5) báo cáo **trung thực về hạn chế**, không overclaim SOTA.

Về dữ liệu: USPTO Text Trademark là dữ liệu **công khai** dùng cho nghiên cứu; cần ghi nguồn và **không dùng thương mại** khi chưa rõ giấy phép. Ảnh logo có thể chứa nhãn hiệu đã đăng ký; chỉ dùng nội bộ phục vụ đồ án, không phát hành lại ảnh gốc.

---

## Phụ lục: ba câu "chốt" nếu bị hỏi nhanh

1. **"Vì sao VN thấp?"** → Khác miền + nhãn nhiễu + coverage 77,8% (một phần không thể đúng); đọc là cận dưới.
2. **"Vì sao val_loss < loss train?"** → Khác điều kiện đo (augment/BN/thời điểm), đã kiểm tra `train_sample`: train ≥ val.
3. **"Kết quả có tốt hơn baseline chưa?"** → Trên US, fine-tune pretrained thắng rõ; trên VN, ở cấu hình hiện tại **chưa** vượt mốc zero-shot, chênh lệch nằm trong CI.
