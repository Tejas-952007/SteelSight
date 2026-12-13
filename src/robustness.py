"""Mill-condition robustness stress-test for SteelSight ResNet18.

Evaluates the trained classifier under realistic hot-rolled line disturbances:
motion blur, sensor noise, low illumination, glare, and low contrast.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, recall_score

from src.config import DATA_PROCESSED_DIR, MODELS_DIR, REPORTS_DIR
from src.data.transforms import get_eval_transforms
from src.models.classifier import load_classifier_checkpoint

matplotlib.use("Agg")


def _apply_perturbation(gray: np.ndarray, kind: str, rng: np.random.Generator) -> np.ndarray:
    img = gray.astype(np.float32)
    if kind == "clean":
        return gray
    if kind == "motion_blur":
        k = np.zeros((9, 9), dtype=np.float32)
        k[4, :] = 1.0 / 9.0
        return cv2.filter2D(gray, -1, k)
    if kind == "gaussian_noise":
        noise = rng.normal(0.0, 18.0, size=img.shape)
        return np.clip(img + noise, 0, 255).astype(np.uint8)
    if kind == "low_light":
        return np.clip(img * 0.55, 0, 255).astype(np.uint8)
    if kind == "glare_high_exposure":
        return np.clip(img * 1.40 + 20.0, 0, 255).astype(np.uint8)
    if kind == "low_contrast":
        mean = float(img.mean())
        return np.clip(mean + 0.45 * (img - mean), 0, 255).astype(np.uint8)
    raise ValueError(f"Unknown perturbation: {kind}")


def run_stress_test(
    checkpoint_path: Path = MODELS_DIR / "resnet18_best.pt",
    manifest_path: Path = DATA_PROCESSED_DIR / "test.csv",
    reports_dir: Path = REPORTS_DIR,
) -> dict[str, object]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, meta = load_classifier_checkpoint(checkpoint_path, device=device)
    classes: list[str] = list(meta["classes"])
    transform = get_eval_transforms(image_size=tuple(meta["image_size"]))
    df = pd.read_csv(manifest_path)

    scenarios = [
        "clean",
        "motion_blur",
        "gaussian_noise",
        "low_light",
        "glare_high_exposure",
        "low_contrast",
    ]
    results: dict[str, dict[str, float]] = {}

    for kind in scenarios:
        rng = np.random.default_rng(42)
        y_true: list[str] = []
        y_pred: list[str] = []
        for row in df.itertuples(index=False):
            gray = cv2.imread(str(row.image_path), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                continue
            perturbed = _apply_perturbation(gray, kind, rng)
            tensor = transform(Image.fromarray(perturbed, mode="L")).unsqueeze(0).to(device)
            with torch.no_grad():
                pred_idx = int(torch.argmax(model(tensor), dim=1).item())
            y_true.append(row.label)
            y_pred.append(classes[pred_idx])

        acc = float(accuracy_score(y_true, y_pred))
        rec = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
        results[kind] = {
            "accuracy": round(acc, 4),
            "macro_recall": round(rec, 4),
        }
        print(f"[stress-test] {kind:20s} -> acc={acc*100:.2f}%  macro_recall={rec*100:.2f}%")

    reports_dir.mkdir(parents=True, exist_ok=True)
    # Save dark-industrial chart
    labels = [s.replace("_", "\n") for s in scenarios]
    accs = [results[s]["accuracy"] * 100.0 for s in scenarios]

    fig, ax = plt.subplots(figsize=(8.0, 3.8), dpi=160)
    fig.patch.set_facecolor("#12171F")
    ax.set_facecolor("#12171F")
    bar_colors = ["#30A46C" if s == "clean" else ("#E07A22" if a >= 85 else "#E5484D") for s, a in zip(scenarios, accs)]
    bars = ax.bar(labels, accs, color=bar_colors, width=0.58)
    for b, a in zip(bars, accs):
        ax.text(b.get_x() + b.get_width() / 2, a + 1.8, f"{a:.1f}%", ha="center", va="bottom", color="#F0F4F8", fontsize=8.5, fontweight="bold")
    ax.set_ylim(0, 112)
    ax.set_ylabel("Test Accuracy (%)", color="#94A3B8", fontsize=9)
    ax.set_title("SteelSight ResNet18 — Mill Disturbance Robustness Stress-Test (n=270)", color="#F0F4F8", fontsize=10.5, fontweight="bold", pad=10)
    ax.tick_params(colors="#CBD5E1", labelsize=8.5)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#252F3D")
    fig.tight_layout()
    chart_path = reports_dir / "robustness_stress_test.png"
    fig.savefig(chart_path, facecolor=fig.get_facecolor())
    plt.close(fig)

    payload = {
        "model_version": meta.get("model_version", "v0.1.0"),
        "device": str(device),
        "num_samples": int(len(df)),
        "scenarios": results,
        "chart_path": str(chart_path),
    }
    (reports_dir / "robustness_report.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    run_stress_test()
