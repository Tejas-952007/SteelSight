"""Evaluation script for SteelSight (metrics, confusion matrix, latency, Grad-CAM)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from src.config import DATA_PROCESSED_DIR, MODELS_DIR, REPORTS_DIR
from src.data.transforms import get_eval_transforms, load_grayscale_image
from src.models.baseline import extract_hog_features, load_baseline_model
from src.models.classifier import load_classifier_checkpoint
from src.models.gradcam import GradCAM, overlay_heatmap

matplotlib.use("Agg")


def _plot_confusion_matrix(
    cm: np.ndarray,
    classes: list[str],
    title: str,
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set(
        xticks=np.arange(len(classes)),
        yticks=np.arange(len(classes)),
        xticklabels=classes,
        yticklabels=classes,
        title=title,
        ylabel="True Label",
        xlabel="Predicted Label",
    )
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(int(cm[i, j]), "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def evaluate_hog_svm(
    model_path: Path,
    manifest_path: Path,
    reports_dir: Path,
) -> dict[str, object]:
    """Evaluate saved HOG+SVM baseline on a manifest CSV."""
    bundle = load_baseline_model(model_path)
    pipeline = bundle["pipeline"]
    classes: list[str] = list(bundle["classes"])
    image_size = tuple(bundle["image_size"])

    df = pd.read_csv(manifest_path)
    y_true = df["label"].to_numpy()
    y_pred: list[str] = []
    latencies_ms: list[float] = []

    for p in df["image_path"]:
        t0 = time.perf_counter()
        gray = load_grayscale_image(p, image_size=image_size)
        feats = extract_hog_features(gray, image_size=image_size).reshape(1, -1)
        pred = pipeline.predict(feats)[0]
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        y_pred.append(pred)

    return _finalize_metrics(
        model_name="hog_svm",
        model_version=str(bundle.get("model_version", "unknown")),
        manifest_path=manifest_path,
        classes=classes,
        y_true=y_true,
        y_pred=np.array(y_pred),
        latencies_ms=latencies_ms,
        reports_dir=reports_dir,
    )


def evaluate_resnet18(
    checkpoint_path: Path,
    manifest_path: Path,
    reports_dir: Path,
    gradcam_samples: int = 6,
    device_name: str | None = None,
) -> dict[str, object]:
    """Evaluate saved ResNet18 checkpoint and optionally save Grad-CAM overlays."""
    device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, meta = load_classifier_checkpoint(checkpoint_path, device=device)
    classes: list[str] = list(meta["classes"])
    image_size = tuple(meta["image_size"])
    transform = get_eval_transforms(image_size=image_size)

    df = pd.read_csv(manifest_path)
    y_true = df["label"].to_numpy()
    y_pred: list[str] = []
    latencies_ms: list[float] = []

    for p in df["image_path"]:
        t0 = time.perf_counter()
        with Image.open(p) as img:
            tensor = transform(img.convert("L")).unsqueeze(0).to(device)
        with torch.no_grad():
            logits = model(tensor)
            pred_idx = int(torch.argmax(logits, dim=1).item())
        if device.type == "cuda":
            torch.cuda.synchronize()
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        y_pred.append(classes[pred_idx])

    gradcam_files: list[str] = []
    if gradcam_samples > 0:
        gc_dir = reports_dir / "gradcam"
        gc_dir.mkdir(parents=True, exist_ok=True)
        # Pick up to 1 sample per class first, then fill if requested
        chosen_rows = df.groupby("label", group_keys=False).head(1).head(gradcam_samples)
        with GradCAM(model, model.layer4[-1]) as cam_gen:
            for idx, row in enumerate(chosen_rows.itertuples(index=False)):
                img_path = Path(row.image_path)
                gray = load_grayscale_image(str(img_path), image_size=image_size)
                with Image.open(img_path) as img:
                    tensor = transform(img.convert("L")).unsqueeze(0).to(device)
                cam, pred_idx, conf = cam_gen.generate(tensor)
                overlay = overlay_heatmap(gray, cam)
                out_file = gc_dir / f"{idx:02d}_true-{row.label}_pred-{classes[pred_idx]}_{conf:.2f}.png"
                cv2.imwrite(str(out_file), overlay)
                gradcam_files.append(str(out_file))

    result = _finalize_metrics(
        model_name="resnet18",
        model_version=str(meta.get("model_version", "unknown")),
        manifest_path=manifest_path,
        classes=classes,
        y_true=y_true,
        y_pred=np.array(y_pred),
        latencies_ms=latencies_ms,
        reports_dir=reports_dir,
    )
    result["device"] = str(device)
    result["gradcam_samples"] = gradcam_files

    (reports_dir / "eval_resnet18.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def _finalize_metrics(
    model_name: str,
    model_version: str,
    manifest_path: Path,
    classes: list[str],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    latencies_ms: list[float],
    reports_dir: Path,
) -> dict[str, object]:
    reports_dir.mkdir(parents=True, exist_ok=True)
    acc = float(accuracy_score(y_true, y_pred))
    report = classification_report(
        y_true,
        y_pred,
        labels=classes,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=classes)

    cm_path = reports_dir / f"confusion_matrix_{model_name}.png"
    _plot_confusion_matrix(
        cm=cm,
        classes=classes,
        title=f"SteelSight Confusion Matrix ({model_name}, {model_version})",
        output_path=cm_path,
    )

    result = {
        "model_type": model_name,
        "model_version": model_version,
        "manifest": str(manifest_path),
        "num_samples": int(len(y_true)),
        "accuracy": round(acc, 4),
        "macro_precision": round(float(report["macro avg"]["precision"]), 4),
        "macro_recall": round(float(report["macro avg"]["recall"]), 4),
        "macro_f1": round(float(report["macro avg"]["f1-score"]), 4),
        "per_class": {
            cls: {
                "precision": round(float(report[cls]["precision"]), 4),
                "recall": round(float(report[cls]["recall"]), 4),
                "f1": round(float(report[cls]["f1-score"]), 4),
                "support": int(report[cls]["support"]),
            }
            for cls in classes
        },
        "latency_ms": {
            "mean": round(float(np.mean(latencies_ms)), 2),
            "p95": round(float(np.percentile(latencies_ms, 95)), 2),
        },
        "confusion_matrix_path": str(cm_path),
    }

    (reports_dir / f"eval_{model_name}.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate SteelSight defect classifiers.")
    parser.add_argument("--model", choices=["hog_svm", "resnet18"], required=True)
    parser.add_argument("--model-path", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=DATA_PROCESSED_DIR / "test.csv")
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    parser.add_argument("--gradcam-samples", type=int, default=6)
    args = parser.parse_args()

    if args.model == "hog_svm":
        path = args.model_path or (MODELS_DIR / "hog_svm.joblib")
        result = evaluate_hog_svm(path, args.manifest, args.reports_dir)
    else:
        path = args.model_path or (MODELS_DIR / "resnet18_best.pt")
        result = evaluate_resnet18(
            path,
            args.manifest,
            args.reports_dir,
            gradcam_samples=args.gradcam_samples,
        )

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
