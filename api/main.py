"""Proctor-CV FastAPI service.

Endpoints:
  GET  /health                           liveness check
  GET  /sessions                         list sessions with summary
  GET  /sessions/{id}                    one session with events
  POST /sessions/ingest_parquet          batch ingest from evals/cache parquet
  DELETE /sessions/{id}                  remove a session and its events
  GET  /events                           list events (filter: reviewed, session_id, min_score)
  GET  /events/{id}                      one event
  POST /events/{id}/review               mark reviewed with verdict + notes
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Query
from sqlalchemy import func, select
from sqlalchemy.orm import Session as OrmSession

from api.db import get_db, init_db
from api.event_extraction import extract_events
from api.models import Event, Session as SessionModel
from api.schemas import (
    EventOut,
    IngestParquetIn,
    IngestParquetOut,
    ReviewIn,
    SessionOut,
    SessionSummary,
)
from evals.schema import Clip


CACHE_ROOT = Path("evals/cache")
CLIPS_ROOT = Path("evals/clips")


app = FastAPI(
    title="Proctor-CV API",
    description="Review queue for exam proctoring events extracted from the CV pipeline.",
    version="0.8.0",
)


@app.on_event("startup")
def on_startup() -> None:
    init_db()


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "time": datetime.utcnow().isoformat()}


# ------------- Sessions -------------

@app.get("/sessions", response_model=list[SessionSummary])
def list_sessions(
    limit: int = Query(default=50, ge=1, le=500),
    db: OrmSession = Depends(get_db),
) -> list[SessionSummary]:
    stmt = select(SessionModel).order_by(SessionModel.started_at.desc()).limit(limit)
    sessions = list(db.execute(stmt).scalars())

    result = []
    for s in sessions:
        num_events = db.execute(
            select(func.count(Event.id)).where(Event.session_id == s.id)
        ).scalar_one()
        num_reviewed = db.execute(
            select(func.count(Event.id)).where(
                Event.session_id == s.id, Event.reviewed == True  # noqa: E712
            )
        ).scalar_one()
        result.append(SessionSummary(
            id=s.id,
            clip_id=s.clip_id,
            started_at=s.started_at,
            ended_at=s.ended_at,
            source=s.source,
            num_events=num_events,
            num_reviewed=num_reviewed,
        ))
    return result


@app.get("/sessions/{session_id}", response_model=SessionOut)
def get_session(session_id: int, db: OrmSession = Depends(get_db)) -> SessionOut:
    session = db.get(SessionModel, session_id)
    if session is None:
        raise HTTPException(404, f"Session {session_id} not found")
    return SessionOut.model_validate(session)


@app.delete("/sessions/{session_id}")
def delete_session(session_id: int, db: OrmSession = Depends(get_db)) -> dict:
    session = db.get(SessionModel, session_id)
    if session is None:
        raise HTTPException(404, f"Session {session_id} not found")
    db.delete(session)
    db.commit()
    return {"deleted": session_id}


@app.post("/sessions/ingest_parquet", response_model=IngestParquetOut)
def ingest_parquet(payload: IngestParquetIn, db: OrmSession = Depends(get_db)) -> IngestParquetOut:
    """Ingest events from a cached per-frame parquet.

    Looks up evals/cache/<clip_id>_*.parquet (any config hash),
    reads evals/clips/<clip_id>.json for session metadata,
    extracts events, persists.
    """
    meta_path = CLIPS_ROOT / f"{payload.clip_id}.json"
    if not meta_path.exists():
        raise HTTPException(404, f"Clip metadata not found: {meta_path}")
    parquets = sorted(CACHE_ROOT.glob(f"{payload.clip_id}_*.parquet"))
    if not parquets:
        raise HTTPException(404, f"No cached parquet for clip {payload.clip_id}. Run scripts/run_evals first.")
    parquet_path = parquets[-1]

    clip = Clip.load(meta_path)

    existing = db.execute(
        select(SessionModel).where(SessionModel.clip_id == payload.clip_id)
    ).scalar_one_or_none()
    if existing is not None:
        if payload.force_reextract:
            db.delete(existing)
            db.commit()
        else:
            raise HTTPException(
                409,
                f"Session already exists for clip {payload.clip_id} (id={existing.id}). "
                "Set force_reextract=true to replace."
            )

    df = pd.read_parquet(parquet_path)
    extracted = extract_events(df)

    session = SessionModel(
        clip_id=payload.clip_id,
        student_id=payload.student_id,
        started_at=datetime.utcnow(),
        ended_at=datetime.utcnow(),
        source="batch",
        fps=clip.fps,
        frame_width=clip.frame_width,
        frame_height=clip.frame_height,
        scenario_notes=clip.scenario_notes,
    )
    db.add(session)
    db.flush()  # populates session.id

    for e in extracted:
        db.add(Event(
            session_id=session.id,
            start_sec=e.start_sec,
            end_sec=e.end_sec,
            duration_sec=e.duration_sec,
            peak_score=e.peak_score,
            mean_score=e.mean_score,
            contributing_signals=e.contributing_signals,
            detection_path=e.detection_path,
        ))
    db.commit()

    return IngestParquetOut(
        session_id=session.id,
        num_events_extracted=len(extracted),
        clip_id=payload.clip_id,
    )


# ------------- Events -------------

@app.get("/events", response_model=list[EventOut])
def list_events(
    reviewed: Optional[bool] = None,
    session_id: Optional[int] = None,
    min_score: Optional[float] = Query(default=None, ge=0.0, le=1.0),
    limit: int = Query(default=100, ge=1, le=1000),
    db: OrmSession = Depends(get_db),
) -> list[EventOut]:
    stmt = select(Event).order_by(Event.peak_score.desc())
    if reviewed is not None:
        stmt = stmt.where(Event.reviewed == reviewed)
    if session_id is not None:
        stmt = stmt.where(Event.session_id == session_id)
    if min_score is not None:
        stmt = stmt.where(Event.peak_score >= min_score)
    stmt = stmt.limit(limit)
    events = list(db.execute(stmt).scalars())
    return [EventOut.model_validate(e) for e in events]


@app.get("/events/{event_id}", response_model=EventOut)
def get_event(event_id: int, db: OrmSession = Depends(get_db)) -> EventOut:
    evt = db.get(Event, event_id)
    if evt is None:
        raise HTTPException(404, f"Event {event_id} not found")
    return EventOut.model_validate(evt)


@app.post("/events/{event_id}/review", response_model=EventOut)
def review_event(
    event_id: int,
    payload: ReviewIn,
    db: OrmSession = Depends(get_db),
) -> EventOut:
    evt = db.get(Event, event_id)
    if evt is None:
        raise HTTPException(404, f"Event {event_id} not found")
    evt.reviewed = True
    evt.reviewed_at = datetime.utcnow()
    evt.reviewer_verdict = payload.verdict
    evt.reviewer_notes = payload.notes
    db.commit()
    db.refresh(evt)
    return EventOut.model_validate(evt)
