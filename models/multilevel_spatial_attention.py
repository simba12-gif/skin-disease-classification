"""Multi-level EfficientNet-B0 with spatial attention."""

from contextlib import nullcontext

import torch
from torch import nn

from models.efficientnet_backbone import create_backbone
from models.spatial_attention import SpatialAttention


class MultiLevelSpatialAttentionEfficientNetB0(nn.Module):
    """Multi-level feature extraction with spatial attention."""

    def __init__(self, num_classes=22, pretrained=True, frozen_backbone=True):
        super().__init__()

        self.frozen_backbone = frozen_backbone
        self.stage_indices = (3, 5, 8)

        self.backbone = create_backbone(pretrained, frozen_backbone)

        if self.frozen_backbone:
            self.backbone.eval()

        self.projections = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_channels, 128, kernel_size=1, bias=True),
                nn.ReLU(inplace=True)
            )
            for in_channels in (40, 112, 1280)
        ])

        self.spatial_attentions = nn.ModuleList([
            SpatialAttention(kernel_size=7)
            for _ in range(3)
        ])

        self.pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten()
        )

        self.classifier = nn.Sequential(
            nn.Linear(384, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(128, num_classes)
        )

    def train(self, mode=True):
        super().train(mode)

        if self.frozen_backbone:
            self.backbone.eval()

        return self

    def forward(self, x):
        features = []
        context = torch.no_grad() if self.frozen_backbone else nullcontext()

        with context:
            for stage_index, stage in enumerate(self.backbone):
                x = stage(x)

                if stage_index in self.stage_indices:
                    features.append(x)

        vectors = []

        for feature, projection, attention in zip(
            features, self.projections, self.spatial_attentions
        ):
            projected = projection(feature)
            attended = attention(projected)
            vectors.append(self.pool(attended))

        fused = torch.cat(vectors, dim=1)

        return self.classifier(fused)
