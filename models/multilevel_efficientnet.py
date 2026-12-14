"""EfficientNet-B0 classification using pooled features from three stages."""

from contextlib import nullcontext

import torch
from torch import nn

from models.efficientnet_backbone import create_backbone


class MultiLevelEfficientNetB0(nn.Module):
    """Fuse stages 3, 5 and 8 without spatial resizing or attention.

    The backbone is frozen and kept in evaluation mode by default. Setting
    frozen_backbone=False enables ordinary backbone training and gradients.
    """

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
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten()
            )
            for in_channels in (40, 112, 1280)
        ])

        self.classifier = nn.Sequential(
            nn.Linear(384, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(128, num_classes)
        )

    def train(self, mode=True):
        super().train(mode)
        if self.frozen_backbone:
            # Parameter freezing alone does not freeze BatchNorm or stochastic depth.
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

        # Keep the trainable head outside the frozen backbone's no-grad context.
        vectors = [
            projection(feature)
            for projection, feature in zip(self.projections, features)
        ]
        return self.classifier(torch.cat(vectors, dim=1))
