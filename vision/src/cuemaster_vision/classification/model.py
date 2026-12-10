"""MobileNetV3-small factory for eleven CueMaster ball classes."""

from __future__ import annotations

from torch import nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small


def build_classifier(num_classes: int = 11, pretrained: bool = False) -> nn.Module:
    if num_classes < 2:
        raise ValueError("num_classes must be at least two")
    weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    model = mobilenet_v3_small(weights=weights)
    final_layer = model.classifier[-1]
    if not isinstance(final_layer, nn.Linear):
        raise RuntimeError("unexpected MobileNetV3 classifier structure")
    model.classifier[-1] = nn.Linear(final_layer.in_features, num_classes)
    return model
