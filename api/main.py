"""FastAPI backend for SteelSight — Automated Steel Surface Defect Inspection."""

from __future__ import annotations

import csv
import io
import json
import os
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from api.db import Inspection, Review, get_db, init_db
from api.schemas import (
    BatchPredictionResponse,
    ClassStat,
    DailyStat,
    HealthResponse,
    InspectionOut,
    ReviewCreate,
    ReviewOut,
    StatsResponse,
)
from src.config import (
    DEFAULT_CONFIDENCE_THRESHOLD,
    MODELS_DIR,
    PROJECT_ROOT,
    SUPPORTED_EXTENSIONS,
)
from src.inference import SteelSightPredictor
from src.reporting.pdf_report import (
    generate_batch_lot_report_pdf,
    generate_single_certificate_pdf,
)

UPLOAD_DIR = Path(os.getenv("STEELSIGHT_UPLOAD_DIR", PROJECT_ROOT / "data" / "uploads"))
CLASSIFIER_PATH = Path(os.getenv("STEELSIGHT_CLASSIFIER_PATH", MODELS_DIR / "resnet18_best.pt"))
ANOMALY_PATH = Path(os.getenv("STEELSIGHT_ANOMALY_PATH", MODELS_DIR / "patchcore_bank.pt"))
CONF_THRESHOLD = float(os.getenv("STEELSIGHT_CONF_THRESHOLD", str(DEFAULT_CONFIDENCE_THRESHOLD)))

_predictor: SteelSightPredictor | None = None


def get_predictor() -> SteelSightPredictor:
    if _predictor is None:
        raise HTTPException(status_code=503, detail="ML model is not loaded.")
    return _predictor


def _save_upload(raw: bytes, original_name: str) -> Path:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    ext = Path(original_name).suffix.lower() or ".png"
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file extension '{ext}'. Allowed: {sorted(SUPPORTED_EXTENSIONS)}",
        )
    dest = UPLOAD_DIR / f"{uuid.uuid4().hex}{ext}"
    dest.write_bytes(raw)
    return dest


def _record_and_serialize(
    db: Session,
    predictor: SteelSightPredictor,
    raw: bytes,
    filename: str,
    shift: str,
    include_heatmap: bool,
) -> InspectionOut:
    saved_path = _save_upload(raw, filename)
    try:
        pred = predictor.predict_bytes(raw, include_heatmap=include_heatmap)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to process image '{filename}': {exc}")

    row = Inspection(
        image_path=str(saved_path),
        filename=filename,
        predicted_class=pred.predicted_class,
        confidence=pred.confidence,
        anomaly_score=pred.anomaly_score,
        status=pred.status,
        model_version=pred.model_version,
        shift=shift.upper(),
        latency_ms=pred.latency_ms,
        created_at=datetime.now(timezone.utc),
    )
    db.add(row)
    db.commit()
    db.refresh(row)

    return InspectionOut(
        id=row.id,
        image_path=row.image_path,
        filename=row.filename,
        predicted_class=row.predicted_class,
        confidence=row.confidence,
        anomaly_score=row.anomaly_score,
        anomaly_threshold=pred.anomaly_threshold,
        status=row.status,
        model_version=row.model_version,
        shift=row.shift,
        latency_ms=row.latency_ms,
        created_at=row.created_at,
        heatmap_b64=pred.heatmap_b64,
    )


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _predictor
    init_db()
    if CLASSIFIER_PATH.exists():
        _predictor = SteelSightPredictor(
            classifier_path=CLASSIFIER_PATH,
            anomaly_path=ANOMALY_PATH if ANOMALY_PATH.exists() else None,
            confidence_threshold=CONF_THRESHOLD,
        )
    yield
    _predictor = None


app = FastAPI(
    title="SteelSight API",
    description="Automated Steel Surface Defect Inspection System — Bharat Steel Rolling Mills, Pune",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    if _predictor is None:
        return HealthResponse(
            status="degraded",
            model_loaded=False,
            anomaly_loaded=False,
            model_version="unavailable",
            device="none",
        )
    return HealthResponse(
        status="ok",
        model_loaded=True,
        anomaly_loaded=_predictor.anomaly_detector is not None,
        model_version=_predictor.model_version,
        device=str(_predictor.device),
    )


@app.post("/predict", response_model=InspectionOut)
async def predict_single(
    file: UploadFile = File(...),
    shift: str = Form(default="A"),
    include_heatmap: bool = Form(default=True),
    db: Session = Depends(get_db),
    predictor: SteelSightPredictor = Depends(get_predictor),
) -> InspectionOut:
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    return _record_and_serialize(
        db=db,
        predictor=predictor,
        raw=raw,
        filename=file.filename or "upload.png",
        shift=shift,
        include_heatmap=include_heatmap,
    )


@app.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(
    files: list[UploadFile] = File(...),
    shift: str = Form(default="A"),
    include_heatmap: bool = Form(default=False),
    db: Session = Depends(get_db),
    predictor: SteelSightPredictor = Depends(get_predictor),
) -> BatchPredictionResponse:
    if not files:
        raise HTTPException(status_code=400, detail="At least one image file is required.")

    results: list[InspectionOut] = []
    for f in files:
        raw = await f.read()
        if not raw:
            continue
        results.append(
            _record_and_serialize(
                db=db,
                predictor=predictor,
                raw=raw,
                filename=f.filename or "upload.png",
                shift=shift,
                include_heatmap=include_heatmap,
            )
        )

    defective_count = sum(1 for r in results if r.status == "DEFECTIVE")
    manual_review_count = sum(1 for r in results if r.status == "MANUAL_REVIEW")
    return BatchPredictionResponse(
        total=len(results),
        defective_count=defective_count,
        manual_review_count=manual_review_count,
        results=results,
    )


@app.get("/history", response_model=list[InspectionOut])
def history(
    limit: int = Query(default=100, ge=1, le=1000),
    shift: str | None = Query(default=None),
    status: str | None = Query(default=None),
    db: Session = Depends(get_db),
) -> list[InspectionOut]:
    stmt = select(Inspection).order_by(Inspection.created_at.desc()).limit(limit)
    if shift:
        stmt = stmt.where(Inspection.shift == shift.upper())
    if status:
        stmt = stmt.where(Inspection.status == status.upper())
    rows = db.scalars(stmt).all()
    return [InspectionOut.model_validate(r) for r in rows]


@app.get("/stats", response_model=StatsResponse)
def stats(db: Session = Depends(get_db)) -> StatsResponse:
    rows = db.scalars(select(Inspection).order_by(Inspection.created_at.asc())).all()
    total = len(rows)
    if total == 0:
        return StatsResponse(
            total_inspections=0,
            defective_count=0,
            manual_review_count=0,
            manual_review_rate_pct=0.0,
            avg_latency_ms=0.0,
            daily=[],
            by_class=[],
        )

    defective_count = sum(1 for r in rows if r.status == "DEFECTIVE")
    manual_review_count = sum(1 for r in rows if r.status == "MANUAL_REVIEW")
    avg_latency = sum(r.latency_ms for r in rows) / total

    daily_map: dict[str, dict[str, int]] = {}
    class_map: dict[str, int] = {}
    for r in rows:
        day = r.created_at.strftime("%Y-%m-%d")
        bucket = daily_map.setdefault(day, {"total": 0, "defective": 0, "manual_review": 0})
        bucket["total"] += 1
        if r.status == "DEFECTIVE":
            bucket["defective"] += 1
        elif r.status == "MANUAL_REVIEW":
            bucket["manual_review"] += 1

        class_map[r.predicted_class] = class_map.get(r.predicted_class, 0) + 1

    daily = [
        DailyStat(
            date=day,
            total=b["total"],
            defective=b["defective"],
            manual_review=b["manual_review"],
            defect_rate_pct=round((b["defective"] / b["total"]) * 100.0, 2),
        )
        for day, b in sorted(daily_map.items())
    ]
    by_class = [
        ClassStat(defect_class=cls, count=cnt)
        for cls, cnt in sorted(class_map.items(), key=lambda x: x[1], reverse=True)
    ]

    return StatsResponse(
        total_inspections=total,
        defective_count=defective_count,
        manual_review_count=manual_review_count,
        manual_review_rate_pct=round((manual_review_count / total) * 100.0, 2),
        avg_latency_ms=round(avg_latency, 2),
        daily=daily,
        by_class=by_class,
    )


@app.post("/inspections/{inspection_id}/review", response_model=ReviewOut)
def add_review(
    inspection_id: int,
    payload: ReviewCreate,
    db: Session = Depends(get_db),
) -> ReviewOut:
    inspection = db.get(Inspection, inspection_id)
    if inspection is None:
        raise HTTPException(status_code=404, detail=f"Inspection {inspection_id} not found.")

    review = Review(
        inspection_id=inspection_id,
        reviewer=payload.reviewer,
        corrected_class=payload.corrected_class,
        note=payload.note,
    )
    db.add(review)
    db.commit()
    db.refresh(review)
    return ReviewOut.model_validate(review)


@app.get("/export/csv")
def export_csv(db: Session = Depends(get_db)):
    rows = db.scalars(select(Inspection).order_by(Inspection.created_at.desc())).all()
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "id",
            "filename",
            "predicted_class",
            "confidence",
            "anomaly_score",
            "status",
            "model_version",
            "shift",
            "latency_ms",
            "created_at",
        ]
    )
    for r in rows:
        writer.writerow(
            [
                r.id,
                r.filename,
                r.predicted_class,
                r.confidence,
                r.anomaly_score,
                r.status,
                r.model_version,
                r.shift,
                r.latency_ms,
                r.created_at.isoformat(),
            ]
        )
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=steelsight_inspections.csv"},
    )


@app.get("/export/pdf")
def export_pdf(
    shift: str | None = Query(default=None),
    status: str | None = Query(default=None),
    lot_id: str | None = Query(default=None),
    db: Session = Depends(get_db),
):
    stmt = select(Inspection).order_by(Inspection.created_at.desc()).limit(500)
    if shift:
        stmt = stmt.where(Inspection.shift == shift.upper())
    if status:
        stmt = stmt.where(Inspection.status == status.upper())
    rows = db.scalars(stmt).all()

    records = [
        {
            "id": r.id,
            "shift": r.shift,
            "filename": r.filename,
            "predicted_class": r.predicted_class,
            "confidence": r.confidence,
            "anomaly_score": r.anomaly_score,
            "status": r.status,
            "latency_ms": r.latency_ms,
            "model_version": r.model_version,
        }
        for r in rows
    ]
    model_version = rows[0].model_version if rows else (_predictor.model_version if _predictor else "v0.1.0")
    shift_label = f"Shift {shift.upper()}" if shift else "All shifts"
    pdf_bytes = generate_batch_lot_report_pdf(
        records=records,
        lot_id=lot_id,
        shift_label=shift_label,
        reports_dir=PROJECT_ROOT / "reports",
        model_version=model_version,
    )
    return StreamingResponse(
        io.BytesIO(pdf_bytes),
        media_type="application/pdf",
        headers={"Content-Disposition": "attachment; filename=steelsight_batch_lot_report.pdf"},
    )


@app.get("/export/pdf/single/{inspection_id}")
def export_single_pdf(
    inspection_id: int,
    db: Session = Depends(get_db),
):
    row = db.get(Inspection, inspection_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"Inspection {inspection_id} not found.")

    heatmap_b64: str | None = None
    anomaly_thr: float | None = 2.8921
    img_path = Path(row.image_path)
    if _predictor is not None and img_path.exists():
        try:
            pred = _predictor.predict_bytes(img_path.read_bytes(), include_heatmap=True)
            heatmap_b64 = pred.heatmap_b64
            anomaly_thr = pred.anomaly_threshold
        except Exception:
            pass

    reviews = [
        {
            "reviewer": rv.reviewer,
            "corrected_class": rv.corrected_class,
            "note": rv.note,
            "created_at": rv.created_at.isoformat(),
        }
        for rv in row.reviews
    ]

    pdf_bytes = generate_single_certificate_pdf(
        record={
            "id": row.id,
            "shift": row.shift,
            "filename": row.filename,
            "predicted_class": row.predicted_class,
            "confidence": row.confidence,
            "anomaly_score": row.anomaly_score,
            "status": row.status,
            "latency_ms": row.latency_ms,
            "model_version": row.model_version,
            "created_at": row.created_at.isoformat(),
        },
        original_image_path=img_path if img_path.exists() else None,
        heatmap_b64=heatmap_b64,
        anomaly_threshold=anomaly_thr,
        reviews=reviews,
    )
    return StreamingResponse(
        io.BytesIO(pdf_bytes),
        media_type="application/pdf",
        headers={
            "Content-Disposition": f"attachment; filename=steelsight_certificate_{inspection_id}.pdf"
        },
    )


@app.get("/export/active-learning")
def export_active_learning_csv(db: Session = Depends(get_db)):
    """Export supervisor-corrected reviews as a ready-to-retrain manifest CSV."""
    rows = db.scalars(select(Review).order_by(Review.created_at.desc())).all()
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["image_path", "label", "reviewer", "note", "reviewed_at"])
    for rv in rows:
        insp = db.get(Inspection, rv.inspection_id)
        if insp is None:
            continue
        writer.writerow([insp.image_path, rv.corrected_class, rv.reviewer, rv.note, rv.created_at.isoformat()])
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=steelsight_active_learning.csv"},
    )


@app.get("/samples")
def list_samples() -> list[dict[str, str]]:
    """Return 1 held-out NEU-DET test strip per defect class for 1-click UI testing."""
    manifest = PROJECT_ROOT / "data" / "processed" / "test.csv"
    if not manifest.exists():
        return []
    seen: dict[str, dict[str, str]] = {}
    with manifest.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            label = row["label"]
            if label in seen:
                continue
            p = Path(row["image_path"])
            if p.exists():
                seen[label] = {
                    "defect_class": label,
                    "filename": p.name,
                    "url": f"/samples/{label}",
                }
    return [seen[k] for k in sorted(seen.keys())]


@app.get("/samples/{defect_class}")
def get_sample_image(defect_class: str):
    manifest = PROJECT_ROOT / "data" / "processed" / "test.csv"
    if not manifest.exists():
        raise HTTPException(status_code=404, detail="Test manifest not found.")
    with manifest.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["label"] == defect_class:
                p = Path(row["image_path"])
                if p.exists():
                    return FileResponse(p)
    raise HTTPException(status_code=404, detail=f"No sample found for class '{defect_class}'.")


@app.get("/benchmarks")
def get_benchmarks() -> dict[str, object]:
    """Expose verified evaluation JSON reports for the React dashboard."""
    reports_dir = PROJECT_ROOT / "reports"
    data: dict[str, object] = {}
    for key, fname in (
        ("hog_svm", "eval_hog_svm.json"),
        ("resnet18", "eval_resnet18.json"),
        ("patchcore", "train_patchcore_summary.json"),
        ("eda", "eda_report.json"),
    ):
        fp = reports_dir / fname
        if fp.exists():
            data[key] = json.loads(fp.read_text(encoding="utf-8"))
    return data
