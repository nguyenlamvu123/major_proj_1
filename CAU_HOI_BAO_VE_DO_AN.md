# Bộ 29 câu hỏi – đáp án bảo vệ đồ án

> 20 câu đầu là bộ chung; **câu 21–28** bổ sung trả lời trực tiếp 7 góp ý trong `checkpoint1` (buổi checkpoint 1). Góp ý #4 được tách thành 2 câu (LMDB/số mẫu và thị trường/ngôn ngữ); góp ý #6 gộp val/train + SWA trong 1 câu. **Câu 29** (thêm 11/12/2026) giải thích việc lấy accuracy bỏ hoa/thường làm thước đo chính.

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

**Trả lời:** Train qua `third_party/parseq/train.py` + Hydra, cùng LMDB và charset; theo dõi `val_accuracy`/`val_loss` mỗi epoch. **Chọn checkpoint chỉ dựa trên val, không nhìn test.** Với Lightning 2.6, `last.ckpt` chỉ được ghi lại ở epoch **lọt top-3 theo `val_accuracy`**, nên "checkpoint đem chấm" có thể là "epoch gần nhất lọt top-3", không nhất thiết là epoch cuối hay epoch tốt nhất. Đây là lý do có chỗ "val tốt nhất" và "val của checkpoint chấm" lệch nhau vài phần trăm. Ví dụ: `last.ckpt` của C là epoch 23 chứ không phải epoch 29. Với PARSeq (không có BatchNorm), trọng số trung bình SWA chỉ được chép vào model lúc kết thúc train và không được ghi ra file, nên mọi model PARSeq trong báo cáo đều được chấm trên trọng số thường.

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

### Câu 14. Vì sao accuracy trên VN thấp (cao nhất 41,05% bỏ hoa/thường, 27,60% strict)?

**Trả lời:** Có ba tầng nguyên nhân, đã tách được bằng bảng accuracy theo loại nhãn (báo cáo mục 2.4, Bảng 5). Với `parseq_ft` trên VN 2.000 mẫu:
1. **Giới hạn của model:** 444 nhãn (22,2%) dài hơn 25 ký tự hoặc có ký tự ngoài bảng, luôn sai.
2. **Chữ có dấu:** 267 nhãn có dấu gần như luôn sai (0,7%), vì dữ liệu train US gần như không có dấu.
3. **Đọc ảnh:** hai nhóm nhãn không dấu còn lại (1.289 mẫu) đúng 63–65%. So với US: chữ đánh máy US đúng 98,3%, logo US chỉ 40,9%; ảnh VN phần lớn là logo. Một phần lỗi ở đây là nhãn không khớp chữ trên ảnh (nhãn VN chưa duyệt tay).

Vì vậy con số VN là **cận dưới**, và không nên so chênh lệch nhỏ giữa các mô hình trên VN để kết luận thắng/thua.

### Câu 15. Kết quả A/B/C trên cùng 500 mẫu VN nói lên điều gì?

**Trả lời:** (Dữ kiện trên 500 mẫu: bỏ hoa/thường (strict) / char)
- A/E1 (CRNN từ đầu, US-only, zero-shot): **28,60%** (19,40%) / 24,27%
- B/E2 (CRNN mix US+VN): **25,00%** (17,80%) / 18,37%
- Mốc `parseq_ft` gốc (chưa thấy VN): **40,80%** (26,60%) / 34,85%
- C best (epoch 9): **39,20%** (26,40%) / 34,83%; C last (epoch 23): **39,00%** (27,20%) / 35,64%
- C2a (như C, nhãn VN viết HOA): **40,60%** (26,80%) / 35,39%; C2b best (thêm 788 mẫu US, 60 epoch): **41,40%** (27,60%) / 35,22%

**Nhận định:** với 1.000 mẫu VN (788 hiệu dụng), cả **trộn (B)** lẫn **fine-tune 2 giai đoạn (C)** đều **chưa vượt mốc zero-shot cùng kiến trúc**, và cả hai đều **tụt US**. Kỳ vọng "học VN sẽ tăng mạnh accuracy VN" **chưa được xác nhận** ở quy mô/cấu hình hiện tại. Chênh C so với mốc nằm trong biên CI 95% (khoảng ±4,3 điểm với n=500), nên chưa kết luận được. Riêng E2 so với E1, bỏ hoa/thường, E2 đúng thêm 9 mẫu nhưng sai thêm 27 (kiểm định dấu p ≈ 0,004), nhưng hai run khác số epoch (30 so với 50).

### Câu 16. Vì sao C (fine-tune VN) không cải thiện rõ so với baseline `parseq_ft`?

**Trả lời:** Trên cùng 500 mẫu, C best 39,20% so với baseline 40,80% (**−1,60 điểm bỏ hoa/thường**; strict 26,40% so với 26,60%), char gần như ngang (34,83% vs 34,85%), nhưng US giảm 4,25 điểm. Có mấy dữ kiện liên quan: val VN **chỉ 394 mẫu dùng được** và gần như phẳng (36,04% → 37,56% → 36,55%), nên chọn checkpoint theo val kém tin cậy; `lr` 1,4e-4 là **giả định chưa dò**; số bước ít (chỉ 390 bước cập nhật: khoảng 13 bước mỗi epoch × 30 epoch). Ngoài ra nhãn VN giữ hoa/thường trong khi model đã học viết HOA từ nhãn USPTO, nên C phải học ngược quy ước cũ; sau fine-tune C vẫn không sinh ra chữ thường nào trên 500 mẫu test. Vì vậy **chưa thể kết luận fine-tune VN vô ích** — cần thêm dữ liệu/nhãn sạch và dò siêu tham số. Điều có thể nói chắc: ở cấu hình hiện tại, C **không tạo bước nhảy** và **quên miền US**.

**Bổ sung 11/12/2026 (C2):** chạy lại C với nhãn VN viết HOA (giữ dấu). US giữ nguyên: C2a 88,72%, C2b 88,90% (thêm 788 mẫu US, 60 epoch), so với 84,44% của C. Vì C2 chỉ khác C ở cách viết nhãn, mức tụt US của C nhiều khả năng do mâu thuẫn quy ước nhãn. VN thì chỉ về ngang mốc: C2b 41,40% so với 40,80%, đúng thêm 7, sai thêm 4 (p ≈ 0,55). Val đứng ở 51–53% suốt 60 epoch và nhãn có dấu vẫn đúng 0/67, nên thêm bước không giúp; điểm nghẽn là dấu và nhãn dài.

### Câu 17. Vì sao E2 (trộn VN) lại kém hơn E1?

**Trả lời:** E2 thêm 1.000 mẫu VN (788 hiệu dụng) vào train, **đổi phân phối** và chia sẻ capacity; val của E2 trộn 2.846 US + 500 VN nên chủ yếu phản ánh US. Kết quả: US 74,53% so với E1 80,96% (**−6,43 điểm**), VN 500 25,00% so với E1 zero-shot 28,60% (**−3,60 điểm** bỏ hoa/thường; strict 17,80% so với 19,40%). Tuy nhiên E2 chạy **30 epoch** còn E1 **50 epoch**, nên một phần chênh có thể do **ít epoch hơn**, không quy hết cho việc trộn VN. Muốn tách bạch phải chạy cùng ngân sách epoch.

## Phần D — Phản biện, hạn chế, mở rộng (câu 18–20)

### Câu 18. Kết quả có ý nghĩa thống kê không? Có tính khoảng tin cậy không?

**Trả lời:** Báo cáo **chưa tính CI cho mọi bảng**, nhưng có ghi ước lượng: test 500 mẫu có **CI 95% ~±4,4 điểm %** (ở tỉ lệ ~50%), test US 2.847 mẫu ~**±1,3 điểm %**. Hệ quả: chênh lệch **1–2 điểm trên 500 mẫu chưa kết luận được**; chênh US vài điểm (ví dụ C tụt 4,25 điểm) **vượt biên** nên đáng tin hơn. Nếu muốn chắc hơn, nên bổ sung **bootstrap CI** cho từng bảng.

### Câu 19. Hạn chế lớn nhất của đồ án là gì? Nếu làm lại sẽ ưu tiên gì?

**Trả lời:** Hạn chế: (1) nhãn VN **chưa duyệt tay**, nhiễu; (2) so fine-tune/from-scratch **chưa cùng ngân sách epoch**; (3) **coverage VN 77,8%**, charset chưa tối ưu cho tiếng Việt; (4) chưa có CI đầy đủ; (5) C chưa dò `lr`. Nếu làm lại, ưu tiên: duyệt/chuẩn hoá nhãn VN trước; xây `charset_test` và quy tắc dấu; chạy E2/C **cùng epoch** với E1; dò `lr` trên val VN; thêm baseline SVTR from-scratch cùng epoch; báo cáo CI.

### Câu 20. Đóng góp chính của đồ án là gì? Có vấn đề đạo đức/bản quyền dữ liệu không?

**Trả lời:** Đóng góp: (1) pipeline **tái lập được** từ dữ liệu → train → eval → báo cáo; (2) so sánh **nhiều kiến trúc trên cùng bộ dữ liệu**; (3) bộ test VN + **thiết kế 1b** tách in-domain; (4) phân tích val/train bằng `train_sample`; (5) báo cáo **trung thực về hạn chế**, không overclaim SOTA.

Về dữ liệu: USPTO Text Trademark là dữ liệu **công khai** dùng cho nghiên cứu; cần ghi nguồn và **không dùng thương mại** khi chưa rõ giấy phép. Ảnh logo có thể chứa nhãn hiệu đã đăng ký; chỉ dùng nội bộ phục vụ đồ án, không phát hành lại ảnh gốc.

## Phần E — 8 câu về góp ý buổi checkpoint 1 (câu 21–28)

> Nguồn góp ý: file `checkpoint1` (7 ý). Mỗi đáp án nêu việc đã làm, số liệu và chỗ xem trong báo cáo.

### Câu 21 (góp ý #1). Vì sao nên trộn US+VN hoặc fine-tune trên VN? Đồ án đã làm gì, kết quả?

**Trả lời:** Vì tập train US gần như **không có chữ thường và chữ có dấu**: 99,99% nhãn train không có chữ thường, chỉ 0,49% có dấu. Trong khi test VN có **38,60%** nhãn có chữ thường và **27,90%** có dấu (24,55% chắc chắn là tiếng Việt). Học thêm VN là cách bổ sung đúng phần thiếu này.

Đồ án đã làm **cả hai hướng** trong thiết kế 1b (tách `test_vn` 2.000 thành 1.000 train / 500 val / 500 test, không crawl):
- **B/E2 — trộn:** CRNN from-scratch train 51.230 US + 1.000 VN (VN×2), 30 epoch.
- **C — fine-tune 2 giai đoạn:** PARSeq pretrained (`parseq_ft`) → fine-tune 1.000 VN, 30 epoch.

Kết quả (US: exact / char; VN 500: bỏ hoa/thường (strict) / char):
- E2: US **74,53% / 85,64%**; VN 500 **25,00%** (17,80%) / 18,37%. E1 zero-shot cùng 500 mẫu: US 80,96% / 89,16%; VN **28,60%** (19,40%) / 24,27%.
- C best: US **84,44% / 93,27%**; VN 500 **39,20%** (26,40%) / 34,83%. Mốc `parseq_ft` gốc: US 88,69% / 94,18%; VN **40,80%** (26,60%) / 34,85%.

**Nhận định:** ở quy mô hiện tại, cả trộn lẫn fine-tune **chưa cải thiện accuracy trên VN** và đều **tụt US**. Giả thuyết: 1.000 VN quá ít (~2% tập train), nhãn VN chưa duyệt, coverage test chỉ 77,8%, `lr` của C chưa dò. **Không** kết luận "trộn VN vô ích"; cần thêm dữ liệu/nhãn sạch trước khi kết luận.

### Câu 22 (góp ý #2). EDA đã làm gì, phát hiện gì? Phân tích lỗi chỉ ra điều gì?

**Trả lời:** Đã chạy `label_stats` (mục 1.0) và `error_analysis --no-plot` (mục 2.4), gồm **thành phần nhãn** và **nguyên nhân sai + recall theo loại ký tự**.

Dữ kiện chính:
- **Thành phần nhãn:** train US 99,99% không chữ thường, 0,49% có dấu, 99,39% ASCII; test VN 38,60% có chữ thường, 27,90% có dấu, 71,90% ASCII.
- **Nguyên nhân sai trên VN:** 21,2% nhãn quá dài (>25 ký tự) + 0,9% ngoài bảng ký tự = **22,1% không thể đúng** ở mọi model; phần còn lại mới phản ánh chất lượng nhận dạng.
- **Recall trên VN gần bằng 0 với chữ thường (0,0%) và chữ có dấu (0–0,1%)** ở cả 4 model. Chữ thường: nhãn USPTO luôn viết HOA kể cả khi ảnh có chữ thường, nên model học viết HOA cho mọi chữ. Chữ có dấu: train gần như không có dấu.
- **Accuracy theo loại hình trên US** (`parseq_ft`): chữ đánh máy 98,3% (80,4% test US), chữ cách điệu 67,9%, logo 40,9%. Con số 88,7% trên US chủ yếu đến từ chữ đánh máy.
- **Recall chữ HOA trên VN vẫn giảm mạnh** so với US (ví dụ `parseq_ft`: 56,7% vs 95,7%), cho thấy còn phần sụt do **khác miền ảnh** (font, bố cục, chất lượng ảnh).

**Nhận định:** EDA + phân tích lỗi giúp tách "lỗi do giới hạn model/quy ước nhãn" khỏi "lỗi nhận dạng thật", tránh quy mọi chênh lệch US–VN cho overfit.

### Câu 23 (góp ý #3). Vì sao cần một kiến trúc train từ đầu làm baseline? E1 cho thấy gì?

**Trả lời:** Trước đây kết luận "fine-tune thắng train từ đầu" dựa vào so `svtrctc` (10 epoch) với `crnn_ft` (20 epoch) — khác cả **kiến trúc** lẫn **số epoch**, chưa đủ căn cứ. Cần một baseline **cùng kiến trúc, cùng cấu hình**, chỉ khác khởi tạo.

E1 là **CRNN from-scratch**, 50 epoch, batch 64, CPU (run `2026-12-02_01-41-04`, có resume sau mất điện): val **82,33%** (SWA epoch 50; đỉnh trước SWA 82,26%), test US **80,96% / 89,16%**, test VN 2.000 zero-shot **29,25%** bỏ hoa/thường (20,00% strict) / 24,42% char (coverage 77,8%).

**Nhận định:** from-scratch đạt ~81% US, không cách quá xa fine-tune pretrained; thậm chí cao hơn `crnn_ft` 20 epoch (74,89%) trên US — nhưng **khác số epoch** nên không quy cho kiến trúc. Muốn kết luận công bằng phải chạy cùng ngân sách epoch.

### Câu 24 (góp ý #4a). Các LMDB trong bảng có phải "bản đầy đủ 56.923 US + 2.000 VN" không?

**Trả lời:** **Không phải một LMDB gộp "56.923 US + 2.000 VN".** Con số **56.923** là tổng **ba tập US**: train 51.230 + val 2.846 + test_us 2.847. LMDB train chỉ có **51.230 mẫu US**; val/test là LMDB riêng. Bộ VN 2.000 là **tập test riêng**, không nằm trong 56.923; sau thiết kế 1b được tách 1.000 train / 500 val / 500 test.

Các run gốc (`parseq_ft`, `trba_ft`, `crnn_ft`, `svtrctc`) train trên **51.230 mẫu US**. Một số lần chạy ngày 16/10 chỉ là **bản thử 500 mẫu**, checkpoint không còn trong repo — cần phân biệt "bản thử" với "bản đầy đủ". E2 dùng 51.230 US + 1.000 VN; C dùng 51.230 US rồi fine-tune 1.000 VN.

### Câu 25 (góp ý #4b). "Thị trường đăng ký" là gì? "Ngôn ngữ nhãn" trả lời thế nào?

**Trả lời:** **"Thị trường đăng ký"** là **nơi nhãn hiệu được bảo hộ**, không phải quốc tịch chủ sở hữu: tập chính là USPTO (Hoa Kỳ); bộ VN là nhãn nộp đơn/đăng ký tại Việt Nam (Cục SHTT, WIPO Publish). Một nhãn USPTO vẫn có thể thuộc doanh nghiệp nước ngoài và ngược lại.

**Ngôn ngữ nhãn:** dữ liệu **không có cột ngôn ngữ**. Dấu là chỉ báo tự động duy nhất: 27,90% nhãn VN có ít nhất một ký tự có dấu, trong đó **24,55% (491/2.000) chắc chắn là tiếng Việt** (có ký tự riêng như ă, đ, ơ, ư hoặc dấu thanh); **72,1% còn lại** lẫn tên riêng, tiếng Anh, viết tắt và tiếng Việt không dấu nên **chưa tách được**. Muốn có tỉ lệ ngôn ngữ thật phải **gán nhãn tay ~200 mẫu** — đây là việc của nhóm (góp ý #4), chưa làm; không tự suy đoán.

### Câu 26 (góp ý #5). Vì sao phải báo accuracy theo nhãn **và** theo chữ?

**Trả lời:** Hai thước đo trả lời hai câu hỏi khác nhau:
- **exact (cấp nhãn):** đúng **toàn bộ chuỗi**, sai 1 ký tự là 0 — khắt khe, phù hợp để so "đọc đúng cả nhãn".
- **char accuracy = 1−CER (cấp ký tự):** phản ánh mức gần đúng; một chuỗi dài sai 1 ký tự vẫn ~93%.
- **1−NED** là thước mềm ở cấp chuỗi, nằm giữa hai cách trên.

Ví dụ E1 trên VN: **29,25% exact bỏ hoa/thường** (20,00% strict) nhưng **24,42% char**; C best: **39,20% exact bỏ hoa/thường** (26,40% strict) / **34,83% char**. Char-accuracy vẫn tính phân biệt hoa/thường nên có thể thấp hơn exact bỏ hoa/thường. Báo cả hai để không đánh giá sai: chỉ nhìn exact dễ bỏ qua model đọc gần đúng; chỉ nhìn char dễ che việc đọc sai cả nhãn. Báo cáo còn thêm **recall theo loại ký tự** (HOA/thường/dấu/số/khoảng trắng) để biết yếu ở đâu (mục 2.4).

### Câu 27 (góp ý #6). "CRNN: val tốt hơn train?" và SWA — trả lời thế nào?

**Trả lời:** **(a) "Val tốt hơn train" là hiểu nhầm từ đường loss.** `loss train` đo trên ảnh **augment**, ở **train mode** (BatchNorm batch, dropout), trung bình cả epoch; `val_loss` đo ảnh **gốc**, **eval mode**, sau epoch. Hai số không so trị tuyệt đối. Trước đây **chưa từng đo accuracy trên tập train**; nay đã đo trên 2.846 mẫu `train_sample` (seed 1111): **6/6 checkpoint cho train_sample ≥ val**, E1 **90,06%** vs val 82,33%. Vậy train không "kém" val.

**(b) SWA** (Stochastic Weight Averaging) lấy trung bình trọng số các epoch cuối rồi cập nhật BatchNorm. Nó **không luôn tốt hơn**: `svtrctc` 70,52% so với 71,82% (−1,30 điểm); `crnn_ft` bản 8 epoch 72,59% so với 74,07% (−1,48 điểm). Với E1, sau SWA 82,33% cao hơn đỉnh trước SWA 82,26%. Vì vậy phải chấm **cả** epoch thường và model SWA, ghi rõ đang chấm model nào.

### Câu 28 (góp ý #7). Góp ý #7 ghi "cần bổ sung" và bị cắt — xử lý thế nào?

**Trả lời:** Nội dung góp ý #7 trong `checkpoint1` chỉ còn **"cần bổ sung"** và đã bị cắt, nên **chưa biết người góp ý muốn bổ sung gì**. Cách xử lý đúng là **ghi nhận là việc mở**, hỏi lại người góp ý trước checkpoint 2, **không tự suy đoán** rồi "trả lời khống". Việc này đã được đưa vào bảng "Bước tiếp theo" mục 4 của báo cáo. Nếu bị hỏi trong buổi bảo vệ, có thể nói thẳng: đây là điểm chưa có đủ thông tin, nhóm sẽ làm rõ với người góp ý.

### Câu 29. Vì sao lấy accuracy bỏ hoa/thường làm thước đo chính? Có phải đổi luật cho đẹp số?

**Trả lời:** Không phải đổi luật cho đẹp số; lý do nằm ở nhãn train.
- **Dữ kiện:** nhãn USPTO luôn viết HOA, kể cả khi ảnh có chữ thường. Trong 16 ảnh chữ đánh máy test US chọn ngẫu nhiên, 7 ảnh có chữ thường nhưng nhãn vẫn HOA (`docs/hinh_phan_tich_vn/us_chu_danh_may.png`). Model được dạy viết HOA cho mọi chữ, và thực tế không sinh ra chữ thường nào trên VN.
- **Hệ quả:** chấm phân biệt hoa/thường trên VN chỉ đo độ lệch giữa hai cách ghi nhãn (US luôn HOA, VN giữ hoa/thường), không đo khả năng đọc ảnh.
- **Cách làm minh bạch:** báo cả hai số, strict làm số phụ; bỏ hoa/thường không bỏ dấu; char-accuracy vẫn phân biệt hoa/thường. Đổi thước đo không làm model tốt lên: `parseq_ft` VN từ 27,60% thành 41,05% chỉ do cách chấm.
- Chấm không phân biệt hoa/thường cũng là mặc định của parseq (`charset_test` 36 ký tự chữ thường và số trong `configs/main.yaml`); mặc định đó còn nới hơn vì bỏ luôn dấu và ký hiệu.

---

## Phụ lục: ba câu "chốt" nếu bị hỏi nhanh

1. **"Vì sao VN thấp?"** → 22,2% nhãn model không thể đọc (quá dài/ký tự lạ), chữ có dấu chưa học, ảnh VN phần lớn là logo (logo US cũng chỉ 40,9%); nhãn chưa duyệt. Đọc là cận dưới.
2. **"Vì sao val_loss < loss train?"** → Khác điều kiện đo (augment/BN/thời điểm), đã kiểm tra `train_sample`: train ≥ val.
3. **"Kết quả có tốt hơn baseline chưa?"** → Trên US, fine-tune pretrained thắng rõ; trên VN, ở cấu hình hiện tại **chưa** vượt mốc zero-shot, chênh lệch nằm trong CI.
