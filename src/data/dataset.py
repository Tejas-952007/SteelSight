"""PyTorch Dataset and manifest helpers for SteelSight."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset

from src.config import DEFECT_CLASSES


def class_to_index_map(classes: tuple[str, ...] = DEFECT_CLASSES) -> dict[str, int]:
    """Return deterministic mapping from canonical class name to integer index."""
    return {name: idx for idx, name in enumerate(classes)}


class SteelDefectDataset(Dataset):
    """Dataset backed by a CSV manifest with columns: image_path, label."""

    def __init__(
        self,
        manifest_path: str | Path,
        transform: Callable | None = None,
        classes: tuple[str, ...] = DEFECT_CLASSES,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        if not self.manifest_path.exists():
            raise FileNotFoundError(f"Manifest not found: {self.manifest_path}")

        self.df = pd.read_csv(self.manifest_path)
        required_cols = {"image_path", "label"}
        missing = required_cols - set(self.df.columns)
        if missing:
            raise ValueError(f"Manifest missing required columns: {sorted(missing)}")

        self.classes = classes
        self.class_to_idx = class_to_index_map(classes)
        self.transform = transform

        unknown = sorted(set(self.df["label"].unique()) - set(self.class_to_idx))
        if unknown:
            raise ValueError(f"Unknown labels in manifest: {unknown}")

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        image_path = Path(row["image_path"])
        label_name = row["label"]
        label_idx = self.class_to_idx[label_name]

        with Image.open(image_path) as img:
            image = img.convert("L")

        if self.transform is not None:
            image = self.transform(image)

        return image, label_idx
