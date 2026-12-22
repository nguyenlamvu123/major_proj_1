"""Nhánh 29 — mô hình trong ví dụ Keras "OCR model for reading Captchas", viết lại bằng PyTorch.

Nguồn: https://keras.io/examples/vision/captcha_ocr/ (A_K_Nain, sửa lần cuối 13/03/2024),
hàm ``build_model()``. Bản gốc: ảnh xám 200×50 (W×H, chuyển vị để chiều rộng là trục thời gian)
→ Conv(32) + MaxPool → Conv(64) + MaxPool → Reshape (W/4, H/4·64) → Dense(64, relu) →
Dropout(0,2) → BiLSTM(128, dropout 0,25) → BiLSTM(64, dropout 0,25) → Dense(số lớp, softmax) →
CTC. 432.725 tham số với 21 lớp.

Cài như một ``strhub.models.base.CTCSystem`` (giống ``svtr_ctc.SVTRCTC``) để dùng nguyên vòng
train/eval/metric của parseq, nên thí nghiệm so được với các model khác của đồ án. Những chỗ
khác bản Keras, có chủ ý:

* Giữ bố cục (B, C, H, W) của PyTorch thay vì chuyển vị ảnh: conv 3×3 và pool 2×2 đối xứng nên
  kết quả tương đương; trục thời gian vẫn là chiều rộng (xem :class:`ColumnsToSequence`).
* Lớp ra trả logits; ``CTCSystem`` lấy ``log_softmax`` — tương đương ``log(softmax + 1e-7)``
  của Keras nhưng ổn định số hơn. Blank ở chỉ số 0 (Keras: lớp cuối) — chỉ là quy ước.
* ``nn.LSTM`` có hai vector bias mỗi chiều (Keras một) → thêm 1.536 tham số; bias thứ hai
  khởi tạo 0 nên lúc đầu tương đương.
* Vòng train là của parseq (AdamW wd 0 + OneCycle + SWA, augment), không phải Adam hằng số +
  EarlyStopping của Keras; lr trong config chọn để lr đỉnh bằng 1e-3 của Keras.
"""

from __future__ import annotations

import math
from typing import Any, Optional, Sequence

import torch
import torch.nn as nn
from torch import Tensor

from strhub.models.base import CTCSystem

#: hệ số của ``tf.image.rgb_to_grayscale`` (Keras đọc PNG 1 kênh; data module của parseq cho RGB)
_GRAY = (0.2989, 0.5870, 0.1140)


def to_gray(images: Tensor) -> Tensor:
    """RGB đã chuẩn hoá về [−1, 1] → 1 kênh, cùng hệ số tf.

    Phép chuẩn hoá ``(x − 0,5)/0,5`` của parseq là affine và tổng hệ số ≈ 1, nên đổi xám sau khi
    chuẩn hoá cho cùng kết quả với đổi xám trước rồi chuẩn hoá (sai khác < 1e-4).

    Before:
    - (1, −1, 0,5) mỗi kênh R, G, B
    After:
    - −0,2311
    """
    w = images.new_tensor(_GRAY).view(1, 3, 1, 1)
    return (images * w).sum(dim=1, keepdim=True)


class ColumnsToSequence(nn.Module):
    """(B, C, H', W') → (B, W', H'·C): mỗi CỘT feature map là một bước thời gian CTC.

    Đặc trưng của một bước xếp theo (hàng, kênh), chỉ số ``f·C + c`` — đúng thứ tự Reshape của
    Keras trên tensor (B, W', H', C). Không trải phẳng theo hàng: làm vậy chuỗi không còn đi
    trái → phải (lỗi bản đầu của SVTR, REVIEW.md §4.4).
    """

    def forward(self, x: Tensor) -> Tensor:
        b, c, h, w = x.shape
        return x.permute(0, 3, 2, 1).reshape(b, w, h * c)


class TimeSharedDropout(nn.Module):
    """Dropout trên đầu vào (B, T, F) với CÙNG một mặt nạ cho mọi bước thời gian.

    Đây là ngữ nghĩa ``LSTM(dropout=…)`` của Keras. ``nn.LSTM(dropout=…)`` của PyTorch chỉ áp
    giữa các lớp xếp chồng, nên với LSTM một lớp nó không làm gì.
    """

    def __init__(self, p: float) -> None:
        super().__init__()
        self.p = p

    def forward(self, x: Tensor) -> Tensor:
        if not self.training or self.p == 0:
            return x
        keep = 1.0 - self.p
        mask = x.new_empty(x.shape[0], 1, x.shape[2]).bernoulli_(keep) / keep
        return x * mask


class KerasBiLSTM(nn.Module):
    """``Bidirectional(LSTM(hidden, return_sequences=True, dropout=p))``, ghép hai chiều."""

    def __init__(self, input_size: int, hidden_size: int, dropout: float) -> None:
        super().__init__()
        self.drop = TimeSharedDropout(dropout)
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True, bidirectional=True)
        hs = hidden_size
        for name, p in self.lstm.named_parameters():
            if name.startswith("weight_ih"):
                nn.init.xavier_uniform_(p)                       # Keras: glorot_uniform
            elif name.startswith("weight_hh"):
                for g in range(4):                               # Keras: orthogonal, theo từng cổng
                    nn.init.orthogonal_(p.data[g * hs:(g + 1) * hs])
            else:
                nn.init.zeros_(p)
                if name.startswith("bias_ih"):
                    p.data[hs:2 * hs] = 1.0                      # unit_forget_bias; cổng i, f, g, o

    def forward(self, x: Tensor) -> Tensor:
        return self.lstm(self.drop(x))[0]


def _he_normal_(weight: Tensor) -> None:
    # Keras he_normal: normal cắt ở ±2 độ lệch chuẩn, std = sqrt(2 / fan_in).
    fan_in = weight[0].numel()
    std = math.sqrt(2.0 / fan_in)
    nn.init.trunc_normal_(weight, std=std, a=-2 * std, b=2 * std)


class CaptchaNet(nn.Module):
    """Mạng của ``build_model()`` trong ví dụ Keras; ``forward`` trả logits (N, W/4, num_classes)."""

    def __init__(self, img_size: Sequence[int], num_classes: int, grayscale: bool = True) -> None:
        super().__init__()
        img_h, _ = img_size
        self.grayscale = grayscale
        self.conv1 = nn.Conv2d(1 if grayscale else 3, 32, 3, padding=1)   # padding="same"
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.pool2 = nn.MaxPool2d(2)
        self.reshape = ColumnsToSequence()
        # Keras viết cứng (img_height // 4) * 64; ở đây tính theo img_size để đổi cỡ ảnh được.
        self.dense1 = nn.Linear((img_h // 4) * 64, 64)
        self.dropout = nn.Dropout(0.2)
        self.rnn1 = KerasBiLSTM(64, 128, dropout=0.25)
        self.rnn2 = KerasBiLSTM(256, 64, dropout=0.25)
        self.head = nn.Linear(128, num_classes)
        for conv in (self.conv1, self.conv2):
            _he_normal_(conv.weight)
            nn.init.zeros_(conv.bias)
        for lin in (self.dense1, self.head):
            nn.init.xavier_uniform_(lin.weight)
            nn.init.zeros_(lin.bias)

    def forward(self, x: Tensor) -> Tensor:
        if self.grayscale:
            x = to_gray(x)
        x = self.pool1(torch.relu(self.conv1(x)))
        x = self.pool2(torch.relu(self.conv2(x)))
        x = self.reshape(x)
        x = self.dropout(torch.relu(self.dense1(x)))
        x = self.rnn2(self.rnn1(x))
        return self.head(x)


class CaptchaCTC(CTCSystem):
    """``CTCSystem`` bọc :class:`CaptchaNet` (``_target_`` của ``configs/hydra/tm_captcha_ctc.yaml``)."""

    def __init__(
        self,
        charset_train: str,
        charset_test: str,
        max_label_length: int,
        batch_size: int,
        lr: float,
        warmup_pct: float,
        weight_decay: float,
        img_size: Sequence[int],
        grayscale: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(charset_train, charset_test, batch_size, lr, warmup_pct, weight_decay)
        self.save_hyperparameters()
        self.max_label_length = max_label_length
        img_h, img_w = img_size
        self.model = CaptchaNet((img_h, img_w), len(self.tokenizer), grayscale=grayscale)
        # Invariant CTC: số bước thời gian (= W/4 sau hai lần pool) phải đủ cho nhãn dài nhất.
        with torch.no_grad():
            self.eval()
            L = self.model(torch.zeros(1, 3, img_h, img_w)).shape[1]
            self.train()
        assert L >= max_label_length, (
            f"CaptchaCTC: số bước thời gian L={L} < max_label_length={max_label_length}; "
            "tăng chiều rộng img_size hoặc giảm max_label_length.")
        self.seq_len = L

    def forward(self, images: Tensor, max_length: Optional[int] = None) -> Tensor:
        return self.model(images)

    def training_step(self, batch, batch_idx) -> Tensor:
        # CTCSystem không định nghĩa training_step (như CRNN, SVTRCTC).
        images, labels = batch
        loss = self.forward_logits_loss(images, labels)[1]
        self.log("loss", loss)
        return loss
