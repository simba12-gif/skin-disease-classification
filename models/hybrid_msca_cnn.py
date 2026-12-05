"""Notebook cell 5 reconstruction; the deleted original is unavailable."""

import torch
from torch import nn

from models.attention import ChannelAttention
from models.efficientnet_backbone import create_backbone


class MultiScaleBlock(nn.Module):
    def __init__(self, in_channels, out_channels=256):
        super().__init__()
        branch_channels = out_channels // 3
        remaining = out_channels - (2 * branch_channels)

        self.branch1 = nn.Sequential(
            nn.Conv2d(in_channels, branch_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(branch_channels),
            nn.ReLU(inplace=True)
        )
        self.branch3 = nn.Sequential(
            nn.Conv2d(in_channels, branch_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(branch_channels),
            nn.ReLU(inplace=True)
        )
        self.branch5 = nn.Sequential(
            nn.Conv2d(in_channels, remaining, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm2d(remaining),
            nn.ReLU(inplace=True)
        )

        self.fusion = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        self.attention = ChannelAttention(out_channels)

    def forward(self, x):
        x = torch.cat(
            [self.branch1(x), self.branch3(x), self.branch5(x)],
            dim=1
        )
        x = self.fusion(x)
        return self.attention(x)


class RefinementBlock(nn.Module):
    def __init__(self, channels=256):
        super().__init__()
        self.refine = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels)
        )
        self.attention = ChannelAttention(channels)
        self.activation = nn.ReLU(inplace=True)

    def forward(self, x):
        refined = self.refine(x)
        refined = self.attention(refined)
        return self.activation(x + refined)


class HybridMSCAEfficientNet(nn.Module):
    def __init__(self, num_classes=22, pretrained=True, frozen_backbone=True):
        super().__init__()

        # EfficientNet-B0 feature extractor; classifier is not used.
        self.backbone = create_backbone(pretrained, frozen_backbone)

        self.multi_scale = MultiScaleBlock(
            in_channels=1280,
            out_channels=256
        )
        self.refinement = RefinementBlock(channels=256)
        self.global_pool = nn.AdaptiveAvgPool2d(1)

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.backbone(x)
        x = self.multi_scale(x)
        x = self.refinement(x)
        x = self.global_pool(x)
        x = self.classifier(x)
        return x


