"""Thin client around the Proctor-CV FastAPI service.

All HTTP calls live here. The dashboard imports these functions rather than
making requests directly, so:
  - The API URL is configurable in one place
  - Errors are handled uniformly
  - Type hints stay clean at the UI layer
"""
from __future__ import annotations

import os
from typing import Optional

import requests


DEFAULT_API_BASE = os.environ.get("PROCTOR_API_BASE", "http://127.0.0.1:8000")


class ApiError(RuntimeError):
    """Raised when the API returns a non-2xx status."""
    pass


def _url(path: str, api_base: Optional[str] = None) -> str:
    base = (api_base or DEFAULT_API_BASE).rstrip("/")
    return f"{base}{path}"


def health(api_base: Optional[str] = None) -> dict:
    r = requests.get(_url("/health", api_base), timeout=5)
    r.raise_for_status()
    return r.json()


def list_sessions(limit: int = 50, api_base: Optional[str] = None) -> list[dict]:
    r = requests.get(_url("/sessions", api_base), params={"limit": limit}, timeout=10)
    r.raise_for_status()
    return r.json()


def get_session(session_id: int, api_base: Optional[str] = None) -> dict:
    r = requests.get(_url(f"/sessions/{session_id}", api_base), timeout=10)
    if r.status_code == 404:
        raise ApiError(f"session {session_id} not found")
    r.raise_for_status()
    return r.json()


def delete_session(session_id: int, api_base: Optional[str] = None) -> dict:
    r = requests.delete(_url(f"/sessions/{session_id}", api_base), timeout=10)
    r.raise_for_status()
    return r.json()


def ingest_parquet(clip_id: str, force: bool = False, student_id: Optional[str] = None,
                   api_base: Optional[str] = None) -> dict:
    payload = {"clip_id": clip_id, "force_reextract": force}
    if student_id:
        payload["student_id"] = student_id
    r = requests.post(_url("/sessions/ingest_parquet", api_base), json=payload, timeout=30)
    if r.status_code == 409:
        raise ApiError(f"session for {clip_id} already exists (use force=True)")
    r.raise_for_status()
    return r.json()


def list_events(
    reviewed: Optional[bool] = None,
    session_id: Optional[int] = None,
    min_score: Optional[float] = None,
    limit: int = 200,
    api_base: Optional[str] = None,
) -> list[dict]:
    params: dict = {"limit": limit}
    if reviewed is not None:
        params["reviewed"] = str(reviewed).lower()
    if session_id is not None:
        params["session_id"] = session_id
    if min_score is not None:
        params["min_score"] = min_score
    r = requests.get(_url("/events", api_base), params=params, timeout=15)
    r.raise_for_status()
    return r.json()


def get_event(event_id: int, api_base: Optional[str] = None) -> dict:
    r = requests.get(_url(f"/events/{event_id}", api_base), timeout=10)
    if r.status_code == 404:
        raise ApiError(f"event {event_id} not found")
    r.raise_for_status()
    return r.json()


def review_event(
    event_id: int,
    verdict: str,
    notes: str = "",
    api_base: Optional[str] = None,
) -> dict:
    payload = {"verdict": verdict, "notes": notes}
    r = requests.post(_url(f"/events/{event_id}/review", api_base), json=payload, timeout=10)
    r.raise_for_status()
    return r.json()
