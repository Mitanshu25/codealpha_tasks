"""Models: a compact CNN for single characters and a CRNN for word/image lines.

* :class:`HCRNet`   - convolutional classifier for one character per image
                      (MNIST digits or EMNIST letters).
* :class:`CRNN`     - CNN feature extractor + bidirectional LSTM + CTC head,
                      the standard architecture for reading a whole word /
                      text line in one pass (Shi et al., 2017).
"""

from __future__ import annotations

import torch
import torch.nn as nn


def conv_block(c_in: int, c_out: int, pool: tuple[int, int] = (2, 2)) -> nn.Sequential:
    layers = [
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    ]
    if pool != (1, 1):
        layers.append(nn.MaxPool2d(pool))
    return nn.Sequential(*layers)


class HCRNet(nn.Module):
    """Two-stage VGG-style CNN. ~0.9M parameters, trains in seconds on CPU.

    28x28 input -> 14x14 -> 7x7 -> classifier.
    """

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(1, 32),                 # 28 -> 14
            conv_block(32, 32, pool=(1, 1)),
            conv_block(32, 64),                # 14 -> 7
            conv_block(64, 64, pool=(1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(64 * 7 * 7, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class CRNN(nn.Module):
    """CNN + BiLSTM + CTC for variable-width text-line recognition.

    Input:  ``(N, 1, 32, W)`` grayscale line images.
    Output: ``(T, N, C + 1)`` log-probabilities over the alphabet, with index 0
            reserved for the CTC blank symbol.
    """

    def __init__(self, num_classes: int, hidden: int = 256):
        super().__init__()
        self.cnn = nn.Sequential(
            conv_block(1, 64),                    # 32 -> 16, W -> W/2
            conv_block(64, 128),                  # 16 -> 8,  W -> W/4
            conv_block(128, 256, pool=(2, 1)),    # 8  -> 4
            conv_block(256, 256, pool=(2, 1)),    # 4  -> 2
        )
        self.rnn = nn.LSTM(
            input_size=256 * 2, hidden_size=hidden, num_layers=2,
            bidirectional=True, batch_first=True, dropout=0.1,
        )
        self.head = nn.Linear(hidden * 2, num_classes + 1)  # +1 = CTC blank

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.cnn(x)                      # (N, 256, 2, W')
        n, c, h, w = feats.shape
        seq = feats.permute(0, 3, 1, 2).reshape(n, w, c * h)  # (N, W', 512)
        out, _ = self.rnn(seq)
        logits = self.head(out)                  # (N, T, C+1)
        return logits.permute(1, 0, 2).log_softmax(2)  # (T, N, C+1)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    cnn = HCRNet(10)
    print("HCRNet params:", f"{count_parameters(cnn):,}")
    print("HCRNet out:", tuple(cnn(torch.randn(2, 1, 28, 28)).shape))

    crnn = CRNN(num_classes=26)
    print("CRNN params:", f"{count_parameters(crnn):,}")
    print("CRNN out:", tuple(crnn(torch.randn(2, 1, 32, 160)).shape))
