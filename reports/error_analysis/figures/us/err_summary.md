# Phân tích lỗi theo model

## Accuracy

| model | tập | n | bỏ hoa/thường (chính) | strict | bỏ dấu + hoa/thường |
|---|---|---|---|---|---|
| parseq_ft | US | 2847 | 2525 (88,69%) | 2525 (88,69%) | 2531 (88,90%) |

_Thước đo chính là "bỏ hoa/thường": nhãn USPTO luôn viết HOA, kể cả khi ảnh có chữ thường, nên model train trên US không học được hoa/thường. "strict" so khớp cả hoa/thường lẫn dấu; "bỏ dấu + hoa/thường" bỏ thêm mọi dấu (đ→d)._

## Nguyên nhân sai

| model | tập | n | đúng | quá dài (> 25 ký tự) | ngoài bảng ký tự | chỉ sai hoa/thường | sai dấu (có thể kèm hoa/thường) | sai khác |
|---|---|---|---|---|---|---|---|---|
| parseq_ft | US | 2847 | 2525 (88,7%) | 0 (0,0%) | 0 (0,0%) | 0 (0,0%) | 6 (0,2%) | 316 (11,1%) |

_Mỗi mẫu thuộc đúng một nhóm, xét lần lượt từ trái sang phải. "quá dài" và "ngoài bảng ký tự" là mẫu model không thể đọc đúng. "chỉ sai hoa/thường" đúng khi bỏ hoa/thường. "sai dấu (có thể kèm hoa/thường)" đúng khi bỏ cả dấu lẫn hoa/thường. "sai khác" là phần còn lại: đọc sai hình ảnh, hoặc nhãn không khớp chữ trên ảnh._

## Accuracy theo loại nhãn

| model | tập | không chữ thường, không dấu | có chữ thường, không dấu | có dấu | có dấu, chấm bỏ dấu | quá dài (> 25 ký tự) | ngoài bảng ký tự |
|---|---|---|---|---|---|---|---|
| parseq_ft | US | 88,9% (2.837) | – | 20,0% (10) | 80,0% (10) | – | – |

_Nhóm theo nhãn thật; mỗi mẫu thuộc đúng một nhóm, xét lần lượt: quá dài → ngoài bảng ký tự → có dấu → có chữ thường → còn lại. Ô = accuracy bỏ hoa/thường (số mẫu). Cột "có dấu, chấm bỏ dấu" chấm cùng nhóm "có dấu" nhưng bỏ thêm dấu. Model không thể đọc đúng hai nhóm "quá dài" và "ngoài bảng ký tự"._

## Accuracy theo loại hình (drawing_kind)

| model | tập | standard_character | design_with_words | stylized_words | typeset_old |
|---|---|---|---|---|---|
| parseq_ft | US | 98,3% (2.288) | 40,9% (418) | 67,9% (112) | 96,6% (29) |

_Loại hình USPTO ghi kèm mỗi nhãn (cột `drawing_kind`): standard_character là chữ đánh máy, stylized_words là chữ cách điệu, design_with_words là chữ kèm hình (logo). Ô = accuracy bỏ hoa/thường (số mẫu); "–" là báo cáo không có loại đó. Chỉ liệt kê báo cáo có giá trị `drawing_kind`._

## Recall theo loại ký tự

| model | tập | HOA | thường | có dấu | số | khoảng trắng | khác |
|---|---|---|---|---|---|---|---|
| parseq_ft | US | 95,7% (28.105) | – | 20,0% (10) | 78,7% (141) | 91,2% (1.963) | 77,5% (289) |

_Recall = tỉ lệ ký tự của nhãn thật được đọc ra đúng y hệt (phân biệt hoa/thường và dấu), sau khi căn nhãn thật với dự đoán bằng difflib; số trong ngoặc là số ký tự của loại đó. "có dấu" gồm mọi chữ mang dấu, kể cả đ/Đ._
