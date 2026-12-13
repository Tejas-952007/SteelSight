"""Baseline classifier: OpenCV preprocessing + HOG features + SVM."""

from __future__ import annotations

from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
from skimage.feature import hog
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.config import DEFAULT_MODEL_VERSION, DEFECT_CLASSES, IMAGE_SIZE, RANDOM_SEED
from src.data.transforms import load_grayscale_image, preprocess_grayscale


def extract_hog_features(
    gray_image: np.ndarray,
    image_size: tuple[int, int] = IMAGE_SIZE,
) -> np.ndarray:
    """Apply light OpenCV denoising/contrast enhancement and extract HOG descriptor."""
    img = preprocess_grayscale(gray_image, image_size=image_size)
    # Mild Gaussian blur + CLAHE to stabilize illumination noise on hot-rolled steel
    img = cv2.GaussianBlur(img, (3, 3), 0)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    img = clahe.apply(img)

    features = hog(
        img,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    )
    return features.astype(np.float32)


def build_features_from_manifest(
    manifest_path: str | Path,
    image_size: tuple[int, int] = IMAGE_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """Load all images listed in a CSV manifest and compute HOG feature matrix."""
    df = pd.read_csv(manifest_path)
    X_list = [
        extract_hog_features(load_grayscale_image(p, image_size=image_size), image_size=image_size)
        for p in df["image_path"]
    ]
    X = np.vstack(X_list)
    y = df["label"].to_numpy()
    return X, y


def build_hog_svm_pipeline(c: float = 10.0, seed: int = RANDOM_SEED) -> Pipeline:
    """Construct a leak-free StandardScaler + calibrated RBF-SVM pipeline."""
    svm = SVC(C=c, kernel="rbf", random_state=seed)
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("svm", CalibratedClassifierCV(svm, cv=3)),
        ]
    )


def save_baseline_model(
    pipeline: Pipeline,
    output_path: str | Path,
    classes: tuple[str, ...] = DEFECT_CLASSES,
    model_version: str = DEFAULT_MODEL_VERSION,
) -> Path:
    """Persist fitted HOG+SVM pipeline alongside class and version metadata."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model_type": "hog_svm",
        "model_version": model_version,
        "classes": list(classes),
        "image_size": list(IMAGE_SIZE),
        "pipeline": pipeline,
    }
    joblib.dump(bundle, out)
    return out


def load_baseline_model(model_path: str | Path) -> dict[str, object]:
    """Load saved HOG+SVM bundle."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Baseline model not found: {path}")
    return joblib.load(path)
