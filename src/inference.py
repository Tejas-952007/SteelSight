"""Unified inference service loading ResNet18 + PatchCore once for fast serving."""

from __future__ import annotations

import base64
import time
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from src.config import DEFAULT_CONFIDENCE_THRESHOLD, DEFAULT_MODEL_VERSION, MODELS_DIR
from src.data.transforms import get_eval_transforms
from src.models.anomaly import PatchCoreAnomalyDetector
from src.models.classifier import load_classifier_checkpoint
from src.models.gradcam import GradCAM, overlay_heatmap


@dataclass
class PredictionResult:
    predicted_class: str
    confidence: float
    anomaly_score: float | None
    anomaly_threshold: float | None
    status: str  # OK | DEFECTIVE | MANUAL_REVIEW
    model_version: str
    latency_ms: float
    heatmap_b64: str | None = None


def decide_status(
    confidence: float,
    anomaly_score: float | None,
    anomaly_threshold: float | None,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
) -> str:
    """Apply SteelSight decision rule: low confidence OR high anomaly => MANUAL_REVIEW."""
    low_conf = confidence < confidence_threshold
    high_anomaly = (
        anomaly_score is not None
        and anomaly_threshold is not None
        and anomaly_score > anomaly_threshold
    )
    if low_conf or high_anomaly:
        return "MANUAL_REVIEW"
    return "DEFECTIVE"


def _encode_png_b64(bgr_image: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", bgr_image)
    if not ok:
        raise RuntimeError("Failed to encode heatmap image to PNG.")
    return base64.b64encode(buf.tobytes()).decode("ascii")


class SteelSightPredictor:
    """Holds loaded classifier and optional PatchCore anomaly model in memory."""

    def __init__(
        self,
        classifier_path: str | Path = MODELS_DIR / "resnet18_best.pt",
        anomaly_path: str | Path | None = MODELS_DIR / "patchcore_bank.pt",
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        device: str | None = None,
    ) -> None:
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.confidence_threshold = confidence_threshold

        self.classifier, meta = load_classifier_checkpoint(classifier_path, device=self.device)
        self.classes: list[str] = list(meta["classes"])
        self.image_size = tuple(meta["image_size"])
        self.model_version = str(meta.get("model_version", DEFAULT_MODEL_VERSION))
        self.transform = get_eval_transforms(image_size=self.image_size)

        self.anomaly_detector: PatchCoreAnomalyDetector | None = None
        if anomaly_path is not None and Path(anomaly_path).exists():
            self.anomaly_detector = PatchCoreAnomalyDetector.load(
                anomaly_path,
                device=self.device,
                pretrained=True,
            )

    def predict_bytes(
        self,
        image_bytes: bytes,
        include_heatmap: bool = True,
    ) -> PredictionResult:
        """Run classification, Grad-CAM, and optional PatchCore anomaly scoring."""
        t0 = time.perf_counter()
        with Image.open(BytesIO(image_bytes)) as img:
            pil_gray = img.convert("L")
            gray_np = np.array(
                pil_gray.resize((self.image_size[1], self.image_size[0])),
                dtype=np.uint8,
            )
            tensor = self.transform(pil_gray).unsqueeze(0).to(self.device)

        heatmap_b64: str | None = None
        if include_heatmap:
            with GradCAM(self.classifier, self.classifier.layer4[-1]) as gc:
                cam, pred_idx, confidence = gc.generate(tensor)
            overlay = overlay_heatmap(gray_np, cam)
            heatmap_b64 = _encode_png_b64(overlay)
        else:
            with torch.no_grad():
                logits = self.classifier(tensor)
                probs = F.softmax(logits, dim=1)
                pred_idx = int(torch.argmax(probs, dim=1).item())
                confidence = float(probs[0, pred_idx].item())

        anomaly_score: float | None = None
        anomaly_threshold: float | None = None
        if self.anomaly_detector is not None:
            anomaly_score, _ = self.anomaly_detector.score_pil(pil_gray)
            anomaly_threshold = self.anomaly_detector.threshold

        status = decide_status(
            confidence=confidence,
            anomaly_score=anomaly_score,
            anomaly_threshold=anomaly_threshold,
            confidence_threshold=self.confidence_threshold,
        )

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return PredictionResult(
            predicted_class=self.classes[pred_idx],
            confidence=round(confidence, 4),
            anomaly_score=round(anomaly_score, 4) if anomaly_score is not None else None,
            anomaly_threshold=round(anomaly_threshold, 4) if anomaly_threshold is not None else None,
            status=status,
            model_version=self.model_version,
            latency_ms=round(latency_ms, 2),
            heatmap_b64=heatmap_b64,
        )
