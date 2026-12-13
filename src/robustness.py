"""Mill-condition robustness stress-test for SteelSight ResNet18 (v0.1.0 vs v0.2.0)."""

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

SCENARIOS = [
    "clean",
    "motion_blur",
    "gaussian_noise",
    "low_light",
    "glare_high_exposure",
    "low_contrast",
]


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


def eval_checkpoint_scenarios(
    checkpoint_path: Path,
    df: pd.DataFrame,
    device: torch.device,
) -> tuple[str, dict[str, dict[str, float]]]:
    model, meta = load_classifier_checkpoint(checkpoint_path, device=device)
    classes: list[str] = list(meta["classes"])
    transform = get_eval_transforms(image_size=tuple(meta["image_size"]))
    version = str(meta.get("model_version", checkpoint_path.stem))

    results: dict[str, dict[str, float]] = {}
    for kind in SCENARIOS:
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
        results[kind] = {"accuracy": round(acc, 4), "macro_recall": round(rec, 4)}
        print(f"[{version}] {kind:20s} -> acc={acc*100:.2f}%  macro_recall={rec*100:.2f}%")
    return version, results


def run_stress_comparison(
    v1_path: Path = MODELS_DIR / "resnet18_v0.1.0.pt",
    v2_path: Path = MODELS_DIR / "resnet18_best.pt",
    manifest_path: Path = DATA_PROCESSED_DIR / "test.csv",
    reports_dir: Path = REPORTS_DIR,
) -> dict[str, object]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(manifest_path)

    v1_ver, v1_res = eval_checkpoint_scenarios(v1_path, df, device)
    v2_ver, v2_res = eval_checkpoint_scenarios(v2_path, df, device)

    reports_dir.mkdir(parents=True, exist_ok=True)
    x = np.arange(len(SCENARIOS))
    w = 0.36
    v1_accs = [v1_res[s]["accuracy"] * 100.0 for s in SCENARIOS]
    v2_accs = [v2_res[s]["accuracy"] * 100.0 for s in SCENARIOS]

    fig, ax = plt.subplots(figsize=(8.6, 4.0), dpi=170)
    fig.patch.set_facecolor("#12171F")
    ax.set_facecolor("#12171F")

    b1 = ax.bar(x - w / 2, v1_accs, width=w, label=f"{v1_ver} (clean aug)", color="#4E6B8A")
    b2 = ax.bar(x + w / 2, v2_accs, width=w, label=f"{v2_ver} (mill-hardened)", color="#E07A22")

    for bar, val in zip(b1, v1_accs):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 1.5, f"{val:.1f}%", ha="center", va="bottom", color="#CBD5E1", fontsize=7.5)
    for bar, val in zip(b2, v2_accs):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 1.5, f"{val:.1f}%", ha="center", va="bottom", color="#F0F4F8", fontsize=7.8, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([s.replace("_", "\n") for s in SCENARIOS], color="#CBD5E1", fontsize=8.5)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Test Accuracy (%)", color="#94A3B8", fontsize=9)
    ax.set_title("SteelSight ResNet18 Robustness: v0.1.0 vs. v0.2.0 Mill-Hardened (n=270)", color="#F0F4F8", fontsize=10.5, fontweight="bold", pad=10)
    ax.legend(frameon=False, labelcolor="#F0F4F8", fontsize=8.5, loc="lower left")
    ax.tick_params(axis="y", colors="#94A3B8", labelsize=8.5)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#252F3D")

    fig.tight_layout()
    chart_path = reports_dir / "robustness_stress_test.png"
    fig.savefig(chart_path, facecolor=fig.get_facecolor())
    plt.close(fig)

    payload = {
        "device": str(device),
        "num_samples": int(len(df)),
        "versions": {
            v1_ver: v1_res,
            v2_ver: v2_res,
        },
        "chart_path": str(chart_path),
    }
    (reports_dir / "robustness_report.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    run_stress_comparison()
