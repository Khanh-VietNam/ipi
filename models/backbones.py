"""TinyML backbones for Google Speech Commands.

Reference: Research Roadmap, Sections 8.1 and 16.
Sprint 2: final-exit classification only.
"""

import torch
from torch import nn


class DepthwiseSeparableBlock(nn.Module):
    """Depthwise convolution followed by pointwise convolution."""

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.depthwise = nn.Sequential(
            nn.Conv2d(
                in_channels,
                in_channels,
                kernel_size=3,
                padding=1,
                groups=in_channels,
                bias=False,
            ),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
        )

        self.pointwise = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        x = self.depthwise(x)
        return self.pointwise(x)


class DSCNN(nn.Module):
    """Configurable DS-CNN-style backbone with a final classifier.

    Inspired by Zhang et al., Hello Edge: Keyword Spotting on
    Microcontrollers (2017), Appendix A, Table 7.
    Reference: https://arxiv.org/abs/1711.07128

    This is not an exact reproduction of Hello Edge DS-CNN.
    The stem uses a 3x3 kernel instead of the original 10x4.
    The default configuration has 64 channels, four depthwise
    separable blocks, and 21,196 trainable parameters when
    num_classes=12.

    Sprint 2 uses final-exit classification only.
    """

    def __init__(
        self,
        num_classes,
        channels=64,
        num_blocks=4,
    ):
        super().__init__()

        for name, value in (
            ("num_classes", num_classes),
            ("channels", channels),
            ("num_blocks", num_blocks),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value <= 0
            ):
                raise ValueError(
                    f"{name} must be a positive integer"
                )

        self.num_classes = num_classes

        self.stem = nn.Sequential(
            nn.Conv2d(
                1,
                channels,
                kernel_size=(3, 3),
                stride=(2, 2),
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

        self.blocks = nn.ModuleList(
            [
                DepthwiseSeparableBlock(
                    channels, channels
                )
                for _ in range(num_blocks)
            ]
        )

        self.pool = nn.AdaptiveAvgPool2d(1)

        self.classifier = nn.Linear(
            channels, num_classes
        )

    def forward_features(self, x):
        """Extract features from batched MFCC inputs."""

        if x.ndim == 3:
            x = x.unsqueeze(1)

        if (
            x.ndim != 4
            or x.shape[1] != 1
            or tuple(x.shape[2:]) != (49, 10)
        ):
            raise ValueError(
                "Expected input shape "
                "(B, 49, 10) or (B, 1, 49, 10)"
            )

        x = self.stem(x)

        for block in self.blocks:
            x = block(x)

        return x

    def forward(self, x):
        """Return final-exit classification logits."""

        x = self.forward_features(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)

        return self.classifier(x)
