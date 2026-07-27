"""Dataclasses shared across the evaluation harness.

An Event is a labeled moment in a clip. A Clip is a video file with metadata + events.
A ClipResult holds pipeline outputs + comparisons for one clip. An EvalReport aggregates
across all clips.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from enum import Enum
from pathlib import Path
from typing import Optional
import json


class EventType(str, Enum):
    """Labels a human reviewer would give to a moment in a clip."""
    LOOKING_AWAY = "looking_away"
    PHONE_VISIBLE = "phone_visible"
    BOOK_VISIBLE = "book_visible"
    SECOND_PERSON = "second_person"
    NO_FACE = "no_face"
    OBSCURED_FACE = "obscured_face"
    NORMAL = "normal"                    # counterexample: nothing suspicious


@dataclass
class Event:
    """A labeled moment in a clip.

    start_sec/end_sec bracket the event within the clip. type is what a human would call it.
    """
    start_sec: float
    end_sec: float
    type: EventType
    notes: str = ""

    def contains(self, timestamp_sec: float) -> bool:
        return self.start_sec <= timestamp_sec < self.end_sec

    def to_dict(self) -> dict:
        return {
            "start_sec": self.start_sec,
            "end_sec": self.end_sec,
            "type": self.type.value,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Event":
        return cls(
            start_sec=float(d["start_sec"]),
            end_sec=float(d["end_sec"]),
            type=EventType(d["type"]),
            notes=d.get("notes", ""),
        )


@dataclass
class Clip:
    """One recorded test clip with human-labeled events."""
    clip_id: str
    video_path: Path
    duration_sec: float
    fps: float
    frame_width: int
    frame_height: int
    events: list[Event] = field(default_factory=list)
    scenario_notes: str = ""             # e.g. "student glances at phone under desk 3x"

    def to_dict(self) -> dict:
        return {
            "clip_id": self.clip_id,
            "video_path": str(self.video_path),
            "duration_sec": self.duration_sec,
            "fps": self.fps,
            "frame_width": self.frame_width,
            "frame_height": self.frame_height,
            "events": [e.to_dict() for e in self.events],
            "scenario_notes": self.scenario_notes,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Clip":
        return cls(
            clip_id=d["clip_id"],
            video_path=Path(d["video_path"]),
            duration_sec=float(d["duration_sec"]),
            fps=float(d["fps"]),
            frame_width=int(d["frame_width"]),
            frame_height=int(d["frame_height"]),
            events=[Event.from_dict(e) for e in d.get("events", [])],
            scenario_notes=d.get("scenario_notes", ""),
        )

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "Clip":
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))


@dataclass
class ClipResult:
    """Pipeline output for one clip + per-event comparison."""
    clip_id: str
    num_frames_processed: int
    num_frames_flagged: int              # any per-frame flag from any detector
    per_frame_features_path: Optional[Path] = None   # Parquet path for regressible analysis

    # Per-event evaluation. For each labeled event we record:
    #   detected: did ANY frame in the event window fire the corresponding signal
    #   coverage: fraction of frames within the event window where the signal fired
    # If no matching detector for an event type, detected=None (skip).
    per_event: list[dict] = field(default_factory=list)

    # Aggregate signal counts across the whole clip
    n_gaze_off: int = 0
    n_head_off: int = 0
    n_multi_face: int = 0
    n_no_face: int = 0
    n_phone_detected: int = 0
    n_book_detected: int = 0
    n_smartwatch_or_earbud: int = 0

    def to_dict(self) -> dict:
        d = asdict(self)
        if self.per_frame_features_path:
            d["per_frame_features_path"] = str(self.per_frame_features_path)
        return d


@dataclass
class EvalReport:
    """Aggregate report across N clips."""
    n_clips: int
    n_events_total: int
    per_event_type_precision: dict[str, float] = field(default_factory=dict)
    per_event_type_recall: dict[str, float] = field(default_factory=dict)
    per_event_type_support: dict[str, int] = field(default_factory=dict)
    overall_precision: float = 0.0
    overall_recall: float = 0.0
    overall_f1: float = 0.0
    per_clip: list[ClipResult] = field(default_factory=list)
    config_hash: str = ""                # SHA256 of the config used - lets us track versions

    def to_dict(self) -> dict:
        return {
            "n_clips": self.n_clips,
            "n_events_total": self.n_events_total,
            "per_event_type_precision": self.per_event_type_precision,
            "per_event_type_recall": self.per_event_type_recall,
            "per_event_type_support": self.per_event_type_support,
            "overall_precision": self.overall_precision,
            "overall_recall": self.overall_recall,
            "overall_f1": self.overall_f1,
            "config_hash": self.config_hash,
            "per_clip": [c.to_dict() for c in self.per_clip],
        }
