"""Pydantic request/response schemas for SteelSight API."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    anomaly_loaded: bool
    model_version: str
    device: str


class InspectionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    image_path: str
    filename: str
    predicted_class: str
    confidence: float
    anomaly_score: float | None = None
    anomaly_threshold: float | None = None
    status: str
    model_version: str
    shift: str
    latency_ms: float
    created_at: datetime
    heatmap_b64: str | None = None


class BatchPredictionResponse(BaseModel):
    total: int
    defective_count: int
    manual_review_count: int
    results: list[InspectionOut]


class ReviewCreate(BaseModel):
    reviewer: str = Field(..., min_length=1, max_length=128)
    corrected_class: str = Field(..., min_length=1, max_length=64)
    note: str = Field(default="", max_length=1000)


class ReviewOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    inspection_id: int
    reviewer: str
    corrected_class: str
    note: str
    created_at: datetime


class DailyStat(BaseModel):
    date: str
    total: int
    defective: int
    manual_review: int
    defect_rate_pct: float


class ClassStat(BaseModel):
    defect_class: str
    count: int


class StatsResponse(BaseModel):
    total_inspections: int
    defective_count: int
    manual_review_count: int
    manual_review_rate_pct: float
    avg_latency_ms: float
    daily: list[DailyStat]
    by_class: list[ClassStat]
