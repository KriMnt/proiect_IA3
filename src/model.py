"""Small CNN classifier and the wrappers used by the defenses / adaptive attacks."""
import torch
import torch.nn as nn

# PneumoniaMNIST statistics (64x64 train split). Normalisation lives inside the
# model so that every attack sees and perturbs raw pixels in [0, 1].
MEAN, STD = 0.57, 0.17


def _block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SmallCNN(nn.Module):
    """3 conv blocks (32-64-128 channels) + global average pooling + linear layer.

    Outputs raw logits for 2 classes (about 290k parameters).
    """

    def __init__(self, n_classes: int = 2):
        super().__init__()
        self.features = nn.Sequential(_block(1, 32), _block(32, 64), _block(64, 128))
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, n_classes)
        )

    def forward(self, x):
        x = (x - MEAN) / STD
        return self.head(self.features(x))


class QuantizedInput(nn.Module):
    """Defense 2 - input quantization (bit-depth reduction, Xu et al. 2018).

    Every pixel is rounded to one of `levels` gray levels before the classifier.
    torch.round has zero gradient, so a naive white-box attack sees no gradient.

    bpda=True switches on the adaptive attacker's trick (BPDA / straight-through,
    Athalye et al. 2018): the forward pass is still quantized, but the backward
    pass treats the quantizer as the identity.
    """

    def __init__(self, model: nn.Module, levels: int = 8, bpda: bool = False):
        super().__init__()
        self.model, self.levels, self.bpda = model, levels, bpda

    def quantize(self, x):
        return torch.round(x * (self.levels - 1)) / (self.levels - 1)

    def forward(self, x):
        xq = self.quantize(x)
        if self.bpda:
            xq = x + (xq - x).detach()  # value of xq, gradient of x
        return self.model(xq)


class ScaledLogits(nn.Module):
    """Divides the logits by T. Used by the adaptive attack on defensive
    distillation: the distilled network's logits are ~T times larger, which
    saturates the softmax; dividing them back gives usable gradients again.
    The predicted class does not change."""

    def __init__(self, model: nn.Module, T: float):
        super().__init__()
        self.model, self.T = model, T

    def forward(self, x):
        return self.model(x) / self.T
