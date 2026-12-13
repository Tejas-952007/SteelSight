"""Prepare the NEU Surface Defect Database from a local folder into stratified splits.

Supports two common NEU directory layouts:
1. Subfolders per class:
   <source_dir>/crazing/*.bmp, <source_dir>/inclusion/*.bmp, ...
   (also handles nested train/validation/images folders and capitalized names)
2. Flat folder with class prefixes in filenames:
   <source_dir>/Cr_1.bmp, In_1.bmp, Pa_1.bmp, PS_1.bmp, RS_1.bmp, Sc_1.bmp

Writes train.csv, val.csv, test.csv manifests into output_dir (default: data/processed/)
without mutating the raw dataset.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    DATA_PROCESSED_DIR,
    DEFECT_CLASSES,
    RANDOM_SEED,
    SUPPORTED_EXTENSIONS,
    TEST_RATIO,
    TRAIN_RATIO,
    VAL_RATIO,
)

# Normalized alias lookup for folder names and filename prefixes
_CLASS_ALIASES = {
    "crazing": "crazing",
    "cr": "crazing",
    "inclusion": "inclusion",
    "in": "inclusion",
    "patches": "patches",
    "pa": "patches",
    "pittedsurface": "pitted_surface",
    "pitted_surface": "pitted_surface",
    "ps": "pitted_surface",
    "rolledinscale": "rolled-in_scale",
    "rolled_in_scale": "rolled-in_scale",
    "rolled-in_scale": "rolled-in_scale",
    "rs": "rolled-in_scale",
    "scratches": "scratches",
    "sc": "scratches",
}


def _normalize_token(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def infer_class_from_path(path: Path) -> str | None:
    """Infer canonical NEU defect class from parent folder name or filename prefix."""
    for parent in path.parents:
        norm = _normalize_token(parent.name)
        if norm in _CLASS_ALIASES:
            return _CLASS_ALIASES[norm]
        # Exact canonical match fallback
        if parent.name.lower() in DEFECT_CLASSES:
            return parent.name.lower()

    stem_prefix = re.split(r"[_\-\s\d]", path.stem, maxsplit=1)[0].lower()
    if stem_prefix in _CLASS_ALIASES:
        return _CLASS_ALIASES[stem_prefix]

    return None


def discover_images(source_dir: Path) -> pd.DataFrame:
    """Recursively scan source_dir for supported images and infer class labels."""
    if not source_dir.exists():
        raise FileNotFoundError(f"Source directory does not exist: {source_dir}")

    records: list[dict[str, str]] = []
    skipped = 0

    for file_path in sorted(source_dir.rglob("*")):
        if not file_path.is_file() or file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        label = infer_class_from_path(file_path)
        if label is None:
            skipped += 1
            continue

        records.append(
            {
                "image_path": str(file_path.resolve()),
                "label": label,
                "filename": file_path.name,
            }
        )

    if not records:
        raise ValueError(
            f"No labeled NEU defect images found under {source_dir}. "
            f"Expected subfolders or filename prefixes for {list(DEFECT_CLASSES)}."
        )

    df = pd.DataFrame(records).drop_duplicates(subset=["image_path"]).reset_index(drop=True)
    # Remove exact byte-duplicates across the dataset before splitting to prevent any cross-split leakage
    def _sha256(p: str) -> str:
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()

    df["sha256"] = df["image_path"].map(_sha256)
    before = len(df)
    df = df.drop_duplicates(subset=["sha256"]).drop(columns=["sha256"]).reset_index(drop=True)
    dedup_removed = before - len(df)
    if dedup_removed:
        print(f"[prepare] Removed {dedup_removed} exact byte-duplicate image(s) prior to splitting.")
    if skipped:
        print(f"[prepare] Skipped {skipped} image(s) with unrecognized class names.")
    return df


def create_stratified_splits(
    df: pd.DataFrame,
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
    test_ratio: float = TEST_RATIO,
    seed: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a labeled DataFrame into stratified train/val/test sets."""
    total = train_ratio + val_ratio + test_ratio
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {total:.4f}")

    train_df, temp_df = train_test_split(
        df,
        test_size=(val_ratio + test_ratio),
        stratify=df["label"],
        random_state=seed,
    )

    relative_test_ratio = test_ratio / (val_ratio + test_ratio)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test_ratio,
        stratify=temp_df["label"],
        random_state=seed,
    )

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def prepare_dataset(
    source_dir: str | Path,
    output_dir: str | Path = DATA_PROCESSED_DIR,
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
    test_ratio: float = TEST_RATIO,
    seed: int = RANDOM_SEED,
) -> dict[str, object]:
    """Discover images, create stratified splits, and write CSV manifests + summary JSON."""
    source_path = Path(source_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    df = discover_images(source_path)
    train_df, val_df, test_df = create_stratified_splits(
        df,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )

    train_df.to_csv(out_path / "train.csv", index=False)
    val_df.to_csv(out_path / "val.csv", index=False)
    test_df.to_csv(out_path / "test.csv", index=False)

    summary = {
        "source_dir": str(source_path.resolve()),
        "total_images": int(len(df)),
        "splits": {
            "train": int(len(train_df)),
            "val": int(len(val_df)),
            "test": int(len(test_df)),
        },
        "class_counts": {k: int(v) for k, v in df["label"].value_counts().sort_index().items()},
        "train_class_counts": {k: int(v) for k, v in train_df["label"].value_counts().sort_index().items()},
        "val_class_counts": {k: int(v) for k, v in val_df["label"].value_counts().sort_index().items()},
        "test_class_counts": {k: int(v) for k, v in test_df["label"].value_counts().sort_index().items()},
        "seed": seed,
    }

    (out_path / "split_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare NEU Surface Defect Database splits from a local directory."
    )
    parser.add_argument(
        "--source-dir",
        required=True,
        help="Path to the local NEU Surface Defect Database folder.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DATA_PROCESSED_DIR),
        help="Directory where train.csv, val.csv, test.csv will be written.",
    )
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()

    summary = prepare_dataset(
        source_dir=args.source_dir,
        output_dir=args.output_dir,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
