"""Model (Phase 2, T2): pretrained EfficientNet-B0 with a 4-class head.

Transfer learning in plain English: we reuse a network already trained on
millions of general images (its "vision"), freeze that backbone, and train
only a new head that outputs our 4 tumor classes. Later (Phase 3, GPU only)
we gently fine-tune the last block.

Contract: output is always NUM_CLASSES=4 scores ("logits") in CLASS_NAMES
order — ["glioma", "meningioma", "pituitary", "notumor"].

Test command:  python -m src.model
"""

from __future__ import annotations

import torch
from torch import nn

from src.config import NUM_CLASSES

__all__ = [
    "build_model",
    "freeze_backbone",
    "unfreeze_last_block",
    "trainable_parameter_count",
    "total_parameter_count",
]


def build_model(num_classes: int = NUM_CLASSES, pretrained: bool = True) -> nn.Module:
    """EfficientNet-B0 with the classifier head replaced by ``num_classes``.

    ``pretrained=True`` downloads ImageNet weights once (then cached by
    torchvision). Use ``pretrained=False`` for offline smoke tests.
    """
    from torchvision import models

    weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = models.efficientnet_b0(weights=weights)

    # EfficientNet classifier is Sequential(Dropout, Linear(1280 -> 1000)).
    # Keep the dropout, replace only the final Linear with our 4 classes.
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model


def freeze_backbone(model: nn.Module) -> None:
    """Stage A: freeze every backbone (features) parameter, train head only.

    Note: freezing parameters does not stop BatchNorm running-stat updates
    while the model is in train() mode. src/train.py keeps ``features`` in
    eval() during the frozen stage so the pretrained backbone stays frozen.
    """
    for param in model.features.parameters():
        param.requires_grad_(False)
    for param in model.classifier.parameters():
        param.requires_grad_(True)


def unfreeze_last_block(model: nn.Module) -> None:
    """Stage B (fine-tune): unfreeze the last conv block + the head.

    Stage B is run at a much lower learning rate (config: 1e-4) so the
    pretrained vision is nudged, not wiped out.
    """
    for param in model.features[-1].parameters():
        param.requires_grad_(True)
    for param in model.classifier.parameters():
        param.requires_grad_(True)


def trainable_parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def total_parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def main() -> int:
    """Forward-pass shape check on a dummy tensor. `python -m src.model`"""
    model = build_model(pretrained=False)  # no download needed for a shape test
    model.eval()
    dummy = torch.zeros(2, 3, 64, 64)
    with torch.no_grad():
        out = model(dummy)
    print(f"input {tuple(dummy.shape)} -> logits {tuple(out.shape)}")
    assert out.shape == (2, NUM_CLASSES), out.shape
    print("PASS: model head outputs 4 class scores.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
