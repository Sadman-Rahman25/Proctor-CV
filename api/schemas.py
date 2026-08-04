"""Pydantic schemas for FastAPI request/response bodies."""
from __future__ import annotations

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field, ConfigDict


class EventOut(BaseModel):
    """Response body: one Event with fields consumers care about."""
    model_config = ConfigDict(from_attributes=True)

    id: int
    session_id: int
    start_sec: float
    end_sec: float
    duration_sec: float
    peak_score: float
    mean_score: float
    detection_path: str = "window"
    contributing_signals: list[str]
    reviewed: bool
    reviewer_verdict: Optional[str] = None
    reviewer_notes: str = ""
    created_at: datetime


class SessionOut(BaseModel):
    """Response body: one Session with optional embedded events."""
    model_config = ConfigDict(from_attributes=True)

    id: int
    clip_id: str
    student_id: Optional[str]
    started_at: datetime
    ended_at: Optional[datetime]
    source: str
    fps: float
    frame_width: int
    frame_height: int
    scenario_notes: str
    events: list[EventOut] = Field(default_factory=list)


class SessionSummary(BaseModel):
    """Compact session listing (no embedded events)."""
    model_config = ConfigDict(from_attributes=True)

    id: int
    clip_id: str
    started_at: datetime
    ended_at: Optional[datetime]
    source: str
    num_events: int = 0
    num_reviewed: int = 0


class ReviewIn(BaseModel):
    """Request body for marking an event reviewed."""
    verdict: str = Field(..., description="e.g. confirmed | dismissed | ambiguous")
    notes: str = ""


class IngestParquetIn(BaseModel):
    """Request body for the batch parquet ingestion endpoint."""
    clip_id: str = Field(..., description="Matches evals/clips/<clip_id>.json + .parquet cache")
    student_id: Optional[str] = None
    force_reextract: bool = Field(default=False, description="If True, delete existing session for this clip and re-run event extraction.")


class IngestParquetOut(BaseModel):
    session_id: int
    num_events_extracted: int
    clip_id: str
