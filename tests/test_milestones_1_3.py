"""Tests verifying Milestones 1-3 using a small temporary synthetic dataset.

NOTE: These tests validate code correctness, shapes, stratification, and leakage
prevention only — they are NOT benchmark results on NEU Surface Defect Database.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from src.config import DEFECT_CLASSES, IMAGE_SIZE
from src.data.eda import run_eda
from src.data.prepare import infer_class_from_path, prepare_dataset
from src.data.transforms import get_eval_transforms, get_train_transforms, preprocess_grayscale
from src.evaluate import evaluate_hog_svm, evaluate_resnet18
from src.models.baseline import extract_hog_features
from src.models.gradcam import GradCAM, overlay_heatmap
from src.models.classifier import build_resnet18_classifier
from src.train import train_hog_svm, train_resnet18


def _create_synthetic_neu_dir(root: Path, per_class: int = 20) -> Path:
    """Create a tiny folder-per-class grayscale dataset for pipeline testing."""
    rng = np.random.default_rng(42)
    for cls_idx, cls_name in enumerate(DEFECT_CLASSES):
        cls_dir = root / cls_name
        cls_dir.mkdir(parents=True, exist_ok=True)
        for i in range(per_class):
            base = rng.integers(80, 120, size=IMAGE_SIZE, dtype=np.uint8)
            # Draw distinct simple geometric marker per class so classifiers can learn
            x = 20 + (cls_idx * 25) % 150
            y = 20 + (i * 5) % 120
            cv2.rectangle(base, (x, y), (x + 24, y + 24), color=220, thickness=-1)
            cv2.imwrite(str(cls_dir / f"{cls_name}_{i:03d}.bmp"), base)
    return root


def test_infer_class_from_path():
    assert infer_class_from_path(Path("/data/crazing/Cr_1.bmp")) == "crazing"
    assert infer_class_from_path(Path("/data/flat/PS_123.bmp")) == "pitted_surface"
    assert infer_class_from_path(Path("/data/Rolled-in_scale/x.jpg")) == "rolled-in_scale"
    assert infer_class_from_path(Path("/data/unknown/img.png")) is None


def test_preprocess_grayscale_handles_bgr_and_resize():
    bgr = np.zeros((100, 120, 3), dtype=np.uint8)
    out = preprocess_grayscale(bgr, image_size=IMAGE_SIZE)
    assert out.shape == IMAGE_SIZE
    assert out.dtype == np.uint8


def test_prepare_eda_and_no_split_leakage(tmp_path: Path):
    raw_dir = _create_synthetic_neu_dir(tmp_path / "raw", per_class=20)
    processed_dir = tmp_path / "processed"
    reports_dir = tmp_path / "reports"

    summary = prepare_dataset(raw_dir, output_dir=processed_dir, seed=42)
    assert summary["total_images"] == 120
    assert summary["splits"] == {"train": 84, "val": 18, "test": 18}

    # Verify each class is balanced across splits (14 / 3 / 3)
    assert all(v == 14 for v in summary["train_class_counts"].values())
    assert all(v == 3 for v in summary["val_class_counts"].values())
    assert all(v == 3 for v in summary["test_class_counts"].values())

    train_paths = set(pd.read_csv(processed_dir / "train.csv")["image_path"])
    val_paths = set(pd.read_csv(processed_dir / "val.csv")["image_path"])
    test_paths = set(pd.read_csv(processed_dir / "test.csv")["image_path"])
    assert train_paths.isdisjoint(val_paths)
    assert train_paths.isdisjoint(test_paths)
    assert val_paths.isdisjoint(test_paths)

    eda = run_eda(manifests_dir=processed_dir, reports_dir=reports_dir)
    assert eda["corrupt_files"] == []
    assert eda["unique_shapes"] == ["(200, 200)"]
    assert eda["cross_split_duplicate_hashes"] == {"train_val": 0, "train_test": 0, "val_test": 0}
    assert (reports_dir / "class_distribution.png").exists()
    assert (reports_dir / "eda_report.json").exists()


def test_hog_svm_train_and_evaluate(tmp_path: Path):
    raw_dir = _create_synthetic_neu_dir(tmp_path / "raw", per_class=20)
    processed_dir = tmp_path / "processed"
    models_dir = tmp_path / "models"
    reports_dir = tmp_path / "reports"
    prepare_dataset(raw_dir, output_dir=processed_dir, seed=42)

    img = np.zeros(IMAGE_SIZE, dtype=np.uint8)
    feats = extract_hog_features(img)
    assert feats.ndim == 1 and feats.size > 0

    train_summary = train_hog_svm(
        manifests_dir=processed_dir,
        models_dir=models_dir,
        reports_dir=reports_dir,
        model_version="test-v1",
        seed=42,
    )
    assert Path(train_summary["model_path"]).exists()

    eval_result = evaluate_hog_svm(
        model_path=models_dir / "hog_svm.joblib",
        manifest_path=processed_dir / "test.csv",
        reports_dir=reports_dir,
    )
    assert set(eval_result["per_class"].keys()) == set(DEFECT_CLASSES)
    assert (reports_dir / "confusion_matrix_hog_svm.png").exists()
    assert (reports_dir / "eval_hog_svm.json").exists()


def test_resnet18_train_evaluate_and_gradcam(tmp_path: Path):
    raw_dir = _create_synthetic_neu_dir(tmp_path / "raw", per_class=20)
    processed_dir = tmp_path / "processed"
    models_dir = tmp_path / "models"
    reports_dir = tmp_path / "reports"
    prepare_dataset(raw_dir, output_dir=processed_dir, seed=42)

    train_summary = train_resnet18(
        manifests_dir=processed_dir,
        models_dir=models_dir,
        reports_dir=reports_dir,
        model_version="test-v1",
        epochs=1,
        batch_size=16,
        pretrained=False,
        seed=42,
        device_name="cpu",
    )
    ckpt = Path(train_summary["checkpoint_path"])
    assert ckpt.exists()

    eval_result = evaluate_resnet18(
        checkpoint_path=ckpt,
        manifest_path=processed_dir / "test.csv",
        reports_dir=reports_dir,
        gradcam_samples=3,
        device_name="cpu",
    )
    assert eval_result["num_samples"] == 18
    assert len(eval_result["gradcam_samples"]) == 3
    assert (reports_dir / "confusion_matrix_resnet18.png").exists()
    saved_json = json.loads((reports_dir / "eval_resnet18.json").read_text(encoding="utf-8"))
    assert saved_json["model_version"] == "test-v1"

    # Quick direct Grad-CAM output bounds check
    model = build_resnet18_classifier(pretrained=False)
    sample = get_eval_transforms()(
        __import__("PIL").Image.fromarray(np.zeros(IMAGE_SIZE, dtype=np.uint8))
    ).unsqueeze(0)
    with GradCAM(model, model.layer4[-1]) as gc:
        cam, pred_idx, conf = gc.generate(sample)
    assert cam.shape == IMAGE_SIZE
    assert 0 <= pred_idx < len(DEFECT_CLASSES)
    assert 0.0 <= conf <= 1.0
    overlay = overlay_heatmap(np.zeros(IMAGE_SIZE, dtype=np.uint8), cam)
    assert overlay.shape == (*IMAGE_SIZE, 3)


def test_train_and_eval_transforms_return_3ch_tensors():
    from PIL import Image

    img = Image.fromarray(np.full(IMAGE_SIZE, 128, dtype=np.uint8), mode="L")
    t_train = get_train_transforms()(img)
    t_eval = get_eval_transforms()(img)
    assert tuple(t_train.shape) == (3, *IMAGE_SIZE)
    assert tuple(t_eval.shape) == (3, *IMAGE_SIZE)
