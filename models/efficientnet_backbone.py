"""EfficientNet-B0 feature extractor used by the supplied notebook."""

from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0


def create_backbone(pretrained=True, frozen=True):
    weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
    backbone = efficientnet_b0(weights=weights).features
    backbone.requires_grad_(not frozen)
    return backbone
