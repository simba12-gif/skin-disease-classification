"""CBAM-style spatial attention module."""

import torch
from torch import nn


class SpatialAttention(nn.Module):
    """Spatial attention using channel average and max pooling."""

    def __init__(self, kernel_size=7):
        super().__init__()

        if kernel_size not in (3, 7):
            raise ValueError("kernel_size must be 3 or 7")

        padding = kernel_size // 2

        self.conv = nn.Conv2d(
            2, 1,
            kernel_size=kernel_size,
            padding=padding,
            bias=False
        )

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_map = torch.mean(x, dim=1, keepdim=True)
        max_map = torch.max(x, dim=1, keepdim=True)[0]

        attention = torch.cat([avg_map, max_map], dim=1)
        attention = self.sigmoid(self.conv(attention))

        return x * attention
