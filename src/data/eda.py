"""Exploratory Data Analysis (EDA) script for prepared SteelSight manifests.

Checks class balance, image dimensions, grayscale intensity stats, corrupt files,
and exact file-byte duplicates across splits (leakage audit).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import DATA_PROCESSED_DIR, REPORTS_DIR

matplotlib.use("Agg")


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_eda(
    manifests_dir: str | Path = DATA_PROCESSED_DIR,
    reports_dir: str | Path = REPORTS_DIR,
) -> dict[str, object]:
    """Audit train/val/test manifests and write eda_report.json + class_distribution.png."""
    m_dir = Path(manifests_dir)
    r_dir = Path(reports_dir)
    r_dir.mkdir(parents=True, exist_ok=True)

    frames = []
    for split in ("train", "val", "test"):
        csv_path = m_dir / f"{split}.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing manifest: {csv_path}")
        part = pd.read_csv(csv_path)
        part["split"] = split
        frames.append(part)

    df = pd.concat(frames, ignore_index=True)

    corrupt_files: list[str] = []
    shapes: set[str] = set()
    pixel_means: list[float] = []
    pixel_stds: list[float] = []
    hashes_by_split: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}

    for row in df.itertuples(index=False):
        p = Path(row.image_path)
        img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if img is None:
            corrupt_files.append(str(p))
            continue

        shapes.add(str(img.shape))
        pixel_means.append(float(np.mean(img)))
        pixel_stds.append(float(np.std(img)))
        hashes_by_split[row.split].add(_file_sha256(p))

    overlap = {
        "train_val": len(hashes_by_split["train"] & hashes_by_split["val"]),
        "train_test": len(hashes_by_split["train"] & hashes_by_split["test"]),
        "val_test": len(hashes_by_split["val"] & hashes_by_split["test"]),
    }

    counts = df.groupby(["label", "split"]).size().unstack(fill_value=0)

    # Save class distribution chart
    ax = counts.plot(kind="bar", figsize=(9, 4.5), color=["#1f3a5f", "#4f7cac", "#9db4c0"])
    ax.set_title("SteelSight Class Distribution Across Stratified Splits")
    ax.set_xlabel("Defect Class")
    ax.set_ylabel("Image Count")
    ax.tick_params(axis="x", rotation=25)
    plt.tight_layout()
    plt.savefig(r_dir / "class_distribution.png", dpi=150)
    plt.close()

    report = {
        "total_images": int(len(df)),
        "corrupt_files": corrupt_files,
        "unique_shapes": sorted(shapes),
        "pixel_intensity_mean": round(float(np.mean(pixel_means)), 2) if pixel_means else None,
        "pixel_intensity_std": round(float(np.mean(pixel_stds)), 2) if pixel_stds else None,
        "cross_split_duplicate_hashes": overlap,
        "split_counts": {k: int(v) for k, v in df["split"].value_counts().items()},
        "class_counts": {k: int(v) for k, v in df["label"].value_counts().sort_index().items()},
    }

    (r_dir / "eda_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run EDA on prepared SteelSight splits.")
    parser.add_argument("--manifests-dir", default=str(DATA_PROCESSED_DIR))
    parser.add_argument("--reports-dir", default=str(REPORTS_DIR))
    args = parser.parse_args()

    report = run_eda(manifests_dir=args.manifests_dir, reports_dir=args.reports_dir)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
