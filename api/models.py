"""SQLAlchemy ORM models: Session and Event."""
from __future__ import annotations

from datetime import datetime
from typing import Optional

from sqlalchemy import ForeignKey, String, JSON, Float, Integer, Boolean, DateTime
from sqlalchemy.orm import Mapped, mapped_column, relationship

from api.db import Base


class Session(Base):
    """One exam session. May contain many events."""
    __tablename__ = "sessions"

    id: Mapped[int] = mapped_column(primary_key=True)
    clip_id: Mapped[str] = mapped_column(String(64), index=True)
    student_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    started_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    ended_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    source: Mapped[str] = mapped_column(String(16), default="batch")  # batch | live
    fps: Mapped[float] = mapped_column(Float, default=15.0)
    frame_width: Mapped[int] = mapped_column(Integer, default=1280)
    frame_height: Mapped[int] = mapped_column(Integer, default=720)
    scenario_notes: Mapped[str] = mapped_column(String(500), default="")

    events: Mapped[list["Event"]] = relationship(
        "Event", back_populates="session",
        cascade="all, delete-orphan",
        order_by="Event.start_sec",
    )


class Event(Base):
    """One suspicious event extracted from a session's frame stream."""
    __tablename__ = "events"

    id: Mapped[int] = mapped_column(primary_key=True)
    session_id: Mapped[int] = mapped_column(ForeignKey("sessions.id"), index=True)

    start_sec: Mapped[float] = mapped_column(Float)
    end_sec: Mapped[float] = mapped_column(Float)
    duration_sec: Mapped[float] = mapped_column(Float)

    peak_score: Mapped[float] = mapped_column(Float)
    mean_score: Mapped[float] = mapped_column(Float)
    detection_path: Mapped[str] = mapped_column(String(16), default="window")

    # JSON list of signals that fired during this event (attention, phone, book, etc.)
    contributing_signals: Mapped[list] = mapped_column(JSON, default=list)

    # Review workflow state
    reviewed: Mapped[bool] = mapped_column(Boolean, default=False)
    reviewed_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    reviewer_verdict: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    reviewer_notes: Mapped[str] = mapped_column(String(1000), default="")

    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    session: Mapped[Session] = relationship("Session", back_populates="events")
