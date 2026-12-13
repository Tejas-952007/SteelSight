"""Pure-PyTorch PatchCore-style anomaly detector for SteelSight.

Extracts mid-level spatial patch embeddings from a frozen ImageNet-pretrained
ResNet18 backbone (layer2 + layer3), builds a memory bank of normal patch
vectors (with random/coreset subsampling), and scores new images via nearest-
neighbor L2 distance to produce both an image-level anomaly_score and a 2D
anomaly heatmap.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models

from src.config import (
    DEFAULT_MODEL_VERSION,
    IMAGE_SIZE,
    MODELS_DIR,
    REPORTS_DIR,
    SUPPORTED_EXTENSIONS,
)
from src.data.transforms import get_eval_transforms


class _FeatureExtractor(nn.Module):
    """Frozen ResNet18 returning layer2 and layer3 spatial feature maps."""

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.resnet18(weights=weights)
        self.stem = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
            backbone.layer1,
        )
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        for p in self.parameters():
            p.requires_grad = False
        self.eval()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            h = self.stem(x)
            f2 = self.layer2(h)
            f3 = self.layer3(f2)
            # Align layer3 to layer2 spatial grid and concatenate along channels
            f3_up = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
            feats = torch.cat([f2, f3_up], dim=1)
        return feats


def _feats_to_patches(feats: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
    """Flatten (B, C, H, W) feature map to (B*H*W, C) and return spatial (H, W)."""
    _, c, h, w = feats.shape
    patches = feats.permute(0, 2, 3, 1).reshape(-1, c)
    return patches, (h, w)


class PatchCoreAnomalyDetector:
    """Memory-bank anomaly detector with spatial heatmap output."""

    def __init__(
        self,
        device: str | torch.device | None = None,
        pretrained: bool = True,
        image_size: tuple[int, int] = IMAGE_SIZE,
    ) -> None:
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.image_size = image_size
        self.transform = get_eval_transforms(image_size=image_size)
        self.extractor = _FeatureExtractor(pretrained=pretrained).to(self.device)
        self.memory_bank: torch.Tensor | None = None
        self.threshold: float = 1.0
        self.score_min: float = 0.0
        self.score_max: float = 1.0
        self.model_version: str = DEFAULT_MODEL_VERSION
        self.normal_count: int = 0

    def fit(
        self,
        normal_images_dir: str | Path,
        max_patches: int = 2000,
        seed: int = 42,
        model_version: str = DEFAULT_MODEL_VERSION,
    ) -> dict[str, object]:
        """Build memory bank from normal/OK steel surface images."""
        normal_dir = Path(normal_images_dir)
        if not normal_dir.exists():
            raise FileNotFoundError(f"Normal images directory not found: {normal_dir}")

        paths = sorted(
            p for p in normal_dir.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        )
        if not paths:
            raise ValueError(f"No supported images found in {normal_dir}")

        all_patches: list[torch.Tensor] = []
        self.extractor.eval()
        for p in paths:
            with Image.open(p) as img:
                tensor = self.transform(img.convert("L")).unsqueeze(0).to(self.device)
            feats = self.extractor(tensor)
            patches, _ = _feats_to_patches(feats)
            all_patches.append(patches.cpu())

        bank = torch.cat(all_patches, dim=0)
        if bank.size(0) > max_patches:
            gen = torch.Generator().manual_seed(seed)
            idx = torch.randperm(bank.size(0), generator=gen)[:max_patches]
            bank = bank[idx]

        self.memory_bank = bank.to(self.device)
        self.normal_count = len(paths)
        self.model_version = model_version

        # Calibrate threshold on the normal reference set (p99 distance + small margin)
        normal_scores = []
        for p in paths:
            with Image.open(p) as img:
                score, _ = self.score_pil(img)
            normal_scores.append(score)

        arr = np.array(normal_scores, dtype=np.float32)
        self.score_min = float(arr.min())
        self.score_max = float(max(arr.max(), self.score_min + 1e-4))
        self.threshold = float(np.mean(arr) + 3.0 * np.std(arr))

        return {
            "model_type": "patchcore_lite",
            "model_version": model_version,
            "normal_images": len(paths),
            "memory_bank_patches": int(self.memory_bank.size(0)),
            "embedding_dim": int(self.memory_bank.size(1)),
            "threshold": round(self.threshold, 4),
            "normal_score_mean": round(float(np.mean(arr)), 4),
            "normal_score_max": round(float(np.max(arr)), 4),
        }

    def score_pil(self, image: Image.Image) -> tuple[float, np.ndarray]:
        """Return (raw_anomaly_score, anomaly_map_float32_in_0_1) for a PIL image."""
        if self.memory_bank is None:
            raise RuntimeError("PatchCore memory bank is not fitted or loaded.")

        tensor = self.transform(image.convert("L")).unsqueeze(0).to(self.device)
        feats = self.extractor(tensor)
        patches, (h, w) = _feats_to_patches(feats)

        # Pairwise L2 distance to memory bank -> nearest neighbor distance per patch
        dists = torch.cdist(patches, self.memory_bank, p=2.0)
        min_dists, _ = torch.min(dists, dim=1)
        patch_map = min_dists.reshape(h, w).cpu().numpy().astype(np.float32)

        raw_score = float(np.max(patch_map))
        amap = cv2.resize(
            patch_map,
            (self.image_size[1], self.image_size[0]),
            interpolation=cv2.INTER_CUBIC,
        )
        amap = cv2.GaussianBlur(amap, (7, 7), 0)

        lo, hi = float(amap.min()), float(amap.max())
        if hi - lo > 1e-8:
            amap = (amap - lo) / (hi - lo)
        else:
            amap = np.zeros_like(amap, dtype=np.float32)

        return raw_score, np.clip(amap, 0.0, 1.0).astype(np.float32)

    def save(self, output_path: str | Path) -> Path:
        """Persist memory bank and calibration metadata."""
        if self.memory_bank is None:
            raise RuntimeError("Cannot save unfitted PatchCore detector.")
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_type": "patchcore_lite",
                "model_version": self.model_version,
                "image_size": list(self.image_size),
                "threshold": self.threshold,
                "score_min": self.score_min,
                "score_max": self.score_max,
                "normal_count": self.normal_count,
                "memory_bank": self.memory_bank.cpu(),
            },
            out,
        )
        return out

    @classmethod
    def load(
        cls,
        path: str | Path,
        device: str | torch.device | None = None,
        pretrained: bool = True,
    ) -> "PatchCoreAnomalyDetector":
        """Load a saved PatchCore memory bank artifact."""
        artifact = Path(path)
        if not artifact.exists():
            raise FileNotFoundError(f"Anomaly artifact not found: {artifact}")
        payload = torch.load(artifact, map_location="cpu", weights_only=True)
        detector = cls(
            device=device,
            pretrained=pretrained,
            image_size=tuple(payload["image_size"]),
        )
        detector.memory_bank = payload["memory_bank"].to(detector.device)
        detector.threshold = float(payload["threshold"])
        detector.score_min = float(payload["score_min"])
        detector.score_max = float(payload["score_max"])
        detector.normal_count = int(payload.get("normal_count", 0))
        detector.model_version = str(payload.get("model_version", DEFAULT_MODEL_VERSION))
        return detector


def generate_synthetic_normal_reference(output_dir: str | Path, count: int = 40) -> Path:
    """Create a synthetic clean brushed-steel reference folder ONLY for demo/calibration.

    In production, replace this folder with real defect-free hot-rolled steel images.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    h, w = IMAGE_SIZE
    for i in range(count):
        base = rng.normal(loc=128.0, scale=8.0, size=(h, w))
        # Add subtle horizontal rolling texture
        row_streaks = rng.normal(loc=0.0, scale=4.0, size=(h, 1))
        img = np.clip(base + row_streaks, 0, 255).astype(np.uint8)
        cv2.imwrite(str(out / f"normal_ref_{i:03d}.png"), img)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit PatchCore anomaly detector.")
    parser.add_argument(
        "--normal-dir",
        type=Path,
        default=None,
        help="Folder containing normal/OK steel images.",
    )
    parser.add_argument(
        "--generate-demo-normal",
        action="store_true",
        help="Generate synthetic clean brushed-steel reference images when no OK folder is provided.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=MODELS_DIR / "patchcore_bank.pt",
    )
    parser.add_argument("--model-version", default=DEFAULT_MODEL_VERSION)
    parser.add_argument("--max-patches", type=int, default=2000)
    args = parser.parse_args()

    normal_dir = args.normal_dir
    if args.generate_demo_normal or normal_dir is None:
        normal_dir = generate_synthetic_normal_reference("data/raw/normal_reference", count=40)

    detector = PatchCoreAnomalyDetector(pretrained=True)
    summary = detector.fit(
        normal_images_dir=normal_dir,
        max_patches=args.max_patches,
        model_version=args.model_version,
    )
    detector.save(args.output_path)
    summary["artifact_path"] = str(args.output_path)
    summary["is_synthetic_reference"] = bool(args.generate_demo_normal or args.normal_dir is None)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "train_patchcore_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
