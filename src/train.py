"""Training entrypoint for SteelSight (HOG+SVM baseline and ResNet18)."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, recall_score
from torch.utils.data import DataLoader

from src.config import (
    DATA_PROCESSED_DIR,
    DEFAULT_MODEL_VERSION,
    DEFECT_CLASSES,
    MODELS_DIR,
    RANDOM_SEED,
    REPORTS_DIR,
)
from src.data.dataset import SteelDefectDataset
from src.data.transforms import get_eval_transforms, get_train_transforms
from src.models.baseline import (
    build_features_from_manifest,
    build_hog_svm_pipeline,
    save_baseline_model,
)
from src.models.classifier import build_resnet18_classifier, save_classifier_checkpoint


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_hog_svm(
    manifests_dir: Path,
    models_dir: Path,
    reports_dir: Path,
    model_version: str,
    seed: int,
) -> dict[str, object]:
    """Fit HOG+SVM baseline strictly on train split and report val metrics."""
    set_seed(seed)
    t0 = time.perf_counter()

    X_train, y_train = build_features_from_manifest(manifests_dir / "train.csv")
    X_val, y_val = build_features_from_manifest(manifests_dir / "val.csv")

    pipeline = build_hog_svm_pipeline(seed=seed)
    pipeline.fit(X_train, y_train)

    val_preds = pipeline.predict(X_val)
    val_acc = float(accuracy_score(y_val, val_preds))
    val_macro_recall = float(recall_score(y_val, val_preds, average="macro", zero_division=0))

    model_path = save_baseline_model(
        pipeline,
        output_path=models_dir / "hog_svm.joblib",
        classes=DEFECT_CLASSES,
        model_version=model_version,
    )

    summary = {
        "model_type": "hog_svm",
        "model_version": model_version,
        "model_path": str(model_path),
        "train_samples": int(len(y_train)),
        "val_samples": int(len(y_val)),
        "val_accuracy": round(val_acc, 4),
        "val_macro_recall": round(val_macro_recall, 4),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }

    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "train_hog_svm_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def train_resnet18(
    manifests_dir: Path,
    models_dir: Path,
    reports_dir: Path,
    model_version: str,
    epochs: int = 25,
    batch_size: int = 32,
    lr: float = 3e-4,
    weight_decay: float = 1e-4,
    label_smoothing: float = 0.1,
    patience: int = 6,
    pretrained: bool = True,
    hardened: bool = False,
    seed: int = RANDOM_SEED,
    device_name: str | None = None,
) -> dict[str, object]:
    """Fine-tune ResNet18 with train-only augmentation, label smoothing, LR scheduler, early stopping."""
    set_seed(seed)
    device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu"))

    train_ds = SteelDefectDataset(
        manifests_dir / "train.csv",
        transform=get_train_transforms(hardened=hardened),
    )
    val_ds = SteelDefectDataset(manifests_dir / "val.csv", transform=get_eval_transforms())

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = build_resnet18_classifier(
        num_classes=len(DEFECT_CLASSES),
        pretrained=pretrained,
    ).to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    best_val_recall = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    history: list[dict[str, float]] = []
    checkpoint_path = models_dir / "resnet18_best.pt"

    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for images, targets in train_loader:
            images = images.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item()) * images.size(0)

        train_loss = running_loss / max(len(train_ds), 1)
        scheduler.step()

        model.eval()
        val_loss_total = 0.0
        all_preds: list[int] = []
        all_targets: list[int] = []
        with torch.no_grad():
            for images, targets in val_loader:
                images = images.to(device)
                targets = targets.to(device)
                logits = model(images)
                loss = criterion(logits, targets)
                val_loss_total += float(loss.item()) * images.size(0)

                preds = torch.argmax(logits, dim=1)
                all_preds.extend(preds.cpu().tolist())
                all_targets.extend(targets.cpu().tolist())

        val_loss = val_loss_total / max(len(val_ds), 1)
        val_acc = float(accuracy_score(all_targets, all_preds))
        # Prioritize recall to minimize missed defective steel strips
        val_recall = float(recall_score(all_targets, all_preds, average="macro", zero_division=0))

        epoch_record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_loss": round(val_loss, 4),
            "val_accuracy": round(val_acc, 4),
            "val_macro_recall": round(val_recall, 4),
            "lr": round(optimizer.param_groups[0]["lr"], 6),
        }
        history.append(epoch_record)
        print(f"[epoch {epoch:02d}/{epochs}] {epoch_record}")

        if val_recall > best_val_recall:
            best_val_recall = val_recall
            best_epoch = epoch
            epochs_without_improvement = 0
            save_classifier_checkpoint(
                model,
                output_path=checkpoint_path,
                classes=DEFECT_CLASSES,
                model_version=model_version,
                best_val_metric=best_val_recall,
                epoch=epoch,
            )
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(f"[early-stop] No validation macro-recall improvement for {patience} epochs.")
                break

    summary = {
        "model_type": "resnet18",
        "model_version": model_version,
        "checkpoint_path": str(checkpoint_path),
        "device": str(device),
        "pretrained": pretrained,
        "best_epoch": best_epoch,
        "best_val_macro_recall": round(best_val_recall, 4),
        "epochs_run": len(history),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "history": history,
    }

    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "train_resnet18_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SteelSight defect classifiers.")
    parser.add_argument("--model", choices=["hog_svm", "resnet18"], required=True)
    parser.add_argument("--manifests-dir", type=Path, default=DATA_PROCESSED_DIR)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    parser.add_argument("--model-version", default=DEFAULT_MODEL_VERSION)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--hardened", action="store_true")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()

    if args.model == "hog_svm":
        summary = train_hog_svm(
            manifests_dir=args.manifests_dir,
            models_dir=args.models_dir,
            reports_dir=args.reports_dir,
            model_version=args.model_version,
            seed=args.seed,
        )
    else:
        summary = train_resnet18(
            manifests_dir=args.manifests_dir,
            models_dir=args.models_dir,
            reports_dir=args.reports_dir,
            model_version=args.model_version,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            label_smoothing=args.label_smoothing,
            patience=args.patience,
            pretrained=not args.no_pretrained,
            hardened=args.hardened,
            seed=args.seed,
        )

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
