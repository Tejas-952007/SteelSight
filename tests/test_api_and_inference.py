"""Tests for Milestones 4-6: PatchCore anomaly detection, decision rule, and FastAPI."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy.orm import sessionmaker

from api import db as api_db
from api import main as api_main
from src.config import DEFECT_CLASSES, IMAGE_SIZE
from src.inference import PredictionResult, decide_status
from src.models.anomaly import PatchCoreAnomalyDetector, generate_synthetic_normal_reference


def _png_bytes(val: int = 120) -> bytes:
    buf = BytesIO()
    img = Image.fromarray(np.full(IMAGE_SIZE, val, dtype=np.uint8), mode="L")
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_decide_status_manual_review_rule():
    assert decide_status(confidence=0.92, anomaly_score=0.4, anomaly_threshold=0.8) == "DEFECTIVE"
    assert decide_status(confidence=0.55, anomaly_score=0.4, anomaly_threshold=0.8) == "MANUAL_REVIEW"
    assert decide_status(confidence=0.95, anomaly_score=1.2, anomaly_threshold=0.8) == "MANUAL_REVIEW"


def test_patchcore_fit_score_and_roundtrip(tmp_path: Path):
    normal_dir = generate_synthetic_normal_reference(tmp_path / "normal", count=6)
    detector = PatchCoreAnomalyDetector(device="cpu", pretrained=False)
    summary = detector.fit(normal_dir, max_patches=300, model_version="test-pc")
    assert summary["memory_bank_patches"] <= 300
    assert summary["normal_images"] == 6

    artifact = detector.save(tmp_path / "bank.pt")
    loaded = PatchCoreAnomalyDetector.load(artifact, device="cpu", pretrained=False)
    normal_img = Image.open(next(normal_dir.glob("*.png"))).convert("L")
    score, amap = loaded.score_pil(normal_img)
    assert score >= 0.0
    assert amap.shape == IMAGE_SIZE
    assert 0.0 <= float(amap.min()) <= float(amap.max()) <= 1.0


class _DummyPredictor:
    device = "cpu"
    model_version = "test-v1"
    anomaly_detector = object()

    def predict_bytes(self, _raw: bytes, include_heatmap: bool = True) -> PredictionResult:
        return PredictionResult(
            predicted_class=DEFECT_CLASSES[0],
            confidence=0.91,
            anomaly_score=0.42,
            anomaly_threshold=0.90,
            status="DEFECTIVE",
            model_version="test-v1",
            latency_ms=12.5,
            heatmap_b64="ZmFrZQ==" if include_heatmap else None,
        )


def test_api_endpoints_end_to_end(tmp_path: Path, monkeypatch):
    test_engine = api_db.create_db_engine(f"sqlite:///{tmp_path / 'test.db'}")
    api_db.init_db(test_engine)
    TestSession = sessionmaker(bind=test_engine, autoflush=False, autocommit=False, future=True)

    def override_get_db():
        s = TestSession()
        try:
            yield s
        finally:
            s.close()

    monkeypatch.setattr(api_main, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(api_main, "_predictor", _DummyPredictor())
    api_main.app.dependency_overrides[api_db.get_db] = override_get_db
    api_main.app.dependency_overrides[api_main.get_predictor] = lambda: _DummyPredictor()

    try:
        client = TestClient(api_main.app)
        assert client.get("/health").json()["status"] == "ok"

        r1 = client.post(
            "/predict",
            files={"file": ("strip_1.png", _png_bytes(110), "image/png")},
            data={"shift": "B", "include_heatmap": "true"},
        )
        assert r1.status_code == 200
        body = r1.json()
        assert body["predicted_class"] == "crazing"
        assert body["shift"] == "B"
        assert body["heatmap_b64"] == "ZmFrZQ=="

        rb = client.post(
            "/predict/batch",
            files=[
                ("files", ("s2.png", _png_bytes(100), "image/png")),
                ("files", ("s3.png", _png_bytes(140), "image/png")),
            ],
            data={"shift": "A"},
        )
        assert rb.status_code == 200
        assert rb.json()["total"] == 2

        hist = client.get("/history?limit=10").json()
        assert len(hist) == 3

        stats = client.get("/stats").json()
        assert stats["total_inspections"] == 3
        assert stats["defective_count"] == 3

        rev = client.post(
            f"/inspections/{body['id']}/review",
            json={"reviewer": "QA Lead", "corrected_class": "inclusion", "note": "Rechecked"},
        )
        assert rev.status_code == 200
        assert rev.json()["corrected_class"] == "inclusion"

        csv_resp = client.get("/export/csv")
        assert csv_resp.status_code == 200
        assert "predicted_class" in csv_resp.text
    finally:
        api_main.app.dependency_overrides.clear()
