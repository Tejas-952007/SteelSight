"""PyTorch ResNet18 transfer learning model for SteelSight."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models

from src.config import DEFAULT_MODEL_VERSION, DEFECT_CLASSES, IMAGE_SIZE


def build_resnet18_classifier(
    num_classes: int = len(DEFECT_CLASSES),
    pretrained: bool = True,
    dropout: float = 0.3,
) -> nn.Module:
    """Build a ResNet18 classifier with a regularized final linear head."""
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)

    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes),
    )
    return model


def save_classifier_checkpoint(
    model: nn.Module,
    output_path: str | Path,
    classes: tuple[str, ...] = DEFECT_CLASSES,
    model_version: str = DEFAULT_MODEL_VERSION,
    best_val_metric: float | None = None,
    epoch: int | None = None,
) -> Path:
    """Save model weights with metadata required for traceable inference."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_type": "resnet18",
        "model_version": model_version,
        "classes": list(classes),
        "image_size": list(IMAGE_SIZE),
        "best_val_metric": best_val_metric,
        "epoch": epoch,
        "state_dict": model.state_dict(),
    }
    torch.save(payload, out)
    return out


def load_classifier_checkpoint(
    checkpoint_path: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[nn.Module, dict[str, object]]:
    """Restore a saved ResNet18 classifier and return (model, metadata)."""
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    checkpoint = torch.load(path, map_location=device, weights_only=True)
    classes = tuple(checkpoint["classes"])
    model = build_resnet18_classifier(num_classes=len(classes), pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()

    meta = {k: v for k, v in checkpoint.items() if k != "state_dict"}
    return model, meta
