"""Reusable Streamlit UI components for the Proctor-CV dashboard."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Optional

import streamlit as st

from dashboard.theme import (
    ACCENT, BORDER, MUTED, NEUTRAL, PRIMARY, SECONDARY, SUCCESS, TEXT, WARNING,
    contributing_signal_color, severity_color,
)


CLIPS_ROOT = Path("evals/clips")


def _fmt_ts(iso: Optional[str]) -> str:
    if not iso:
        return "-"
    try:
        return datetime.fromisoformat(iso).strftime("%Y-%m-%d %H:%M")
    except Exception:
        return iso


def _signal_badges_html(signals: list[str]) -> str:
    if not signals:
        return f"<span style='color:{MUTED};font-style:italic;'>no signals</span>"
    parts = []
    for s in signals:
        color = contributing_signal_color(s)
        parts.append(
            f"<span style='background:{color};color:white;padding:2px 8px;"
            f"border-radius:10px;font-size:11px;margin-right:4px;'>{s}</span>"
        )
    return "".join(parts)


def _detection_path_html(path: str) -> str:
    color = {"window": PRIMARY, "direct": WARNING, "mixed": SUCCESS}.get(path, MUTED)
    return (
        f"<span style='color:{color};border:1px solid {color};padding:1px 6px;"
        f"border-radius:4px;font-size:11px;'>{path}</span>"
    )


def event_card(event: dict, session_clip_id: str) -> None:
    """Render one event as a card. Includes video slice player and review controls."""
    severity = severity_color(event["peak_score"])
    reviewed = event["reviewed"]

    header_label = "REVIEWED" if reviewed else "PENDING"
    header_color = SUCCESS if reviewed else ACCENT

    with st.container(border=True):
        c1, c2, c3 = st.columns([3, 2, 1])
        with c1:
            st.markdown(
                f"<div style='font-size:18px;font-weight:600;color:{PRIMARY};'>"
                f"Event #{event['id']}</div>"
                f"<div style='color:{MUTED};font-size:12px;'>{session_clip_id}</div>",
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                f"<div style='font-size:13px;color:{MUTED};'>Peak score</div>"
                f"<div style='font-size:22px;font-weight:600;color:{severity};'>"
                f"{event['peak_score']:.2f}</div>",
                unsafe_allow_html=True,
            )
        with c3:
            st.markdown(
                f"<div style='color:{header_color};font-weight:600;font-size:13px;"
                f"text-align:right;margin-top:8px;'>{header_label}</div>",
                unsafe_allow_html=True,
            )

        st.markdown("<hr style='margin:8px 0;'>", unsafe_allow_html=True)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Start", f"{event['start_sec']:.1f}s")
        m2.metric("Duration", f"{event['duration_sec']:.2f}s")
        m3.metric("Mean score", f"{event['mean_score']:.2f}")
        m4.markdown(
            f"<div style='font-size:13px;color:{MUTED};'>Path</div>"
            f"<div style='margin-top:6px;'>{_detection_path_html(event['detection_path'])}</div>",
            unsafe_allow_html=True,
        )

        st.markdown(
            f"<div style='margin-top:12px;'><b>Signals:</b> "
            f"{_signal_badges_html(event.get('contributing_signals', []))}</div>",
            unsafe_allow_html=True,
        )

        video_path = CLIPS_ROOT / f"{session_clip_id}.mp4"
        if video_path.exists():
            with st.expander("View video slice", expanded=False):
                st.video(
                    str(video_path),
                    start_time=max(0, int(event["start_sec"]) - 1),
                )
                st.caption(
                    f"Playback starts ~1s before the event. Event window: "
                    f"{event['start_sec']:.1f}s - {event['end_sec']:.1f}s"
                )
        else:
            st.caption(f"Video not found at {video_path}")

        if reviewed:
            verdict = event.get("reviewer_verdict", "")
            notes = event.get("reviewer_notes", "")
            st.markdown(
                f"<div style='background:{NEUTRAL};padding:8px 12px;border-radius:6px;"
                f"margin-top:8px;'><b>Reviewed:</b> {verdict}"
                + (f" — {notes}" if notes else "")
                + "</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown("<div style='margin-top:8px;'></div>", unsafe_allow_html=True)
            v1, v2, v3, v4 = st.columns([2, 2, 2, 5])
            key_prefix = f"event_{event['id']}"
            with v1:
                confirmed = st.button(
                    "Confirmed cheating", key=f"{key_prefix}_conf",
                    width="stretch", type="primary",
                )
            with v2:
                dismissed = st.button(
                    "Dismiss (false positive)", key=f"{key_prefix}_dismiss",
                    width="stretch",
                )
            with v3:
                ambiguous = st.button(
                    "Ambiguous", key=f"{key_prefix}_amb",
                    width="stretch",
                )
            with v4:
                notes = st.text_input(
                    "Notes (optional)", key=f"{key_prefix}_notes",
                    placeholder="e.g., unclear from angle",
                    label_visibility="collapsed",
                )

            verdict = None
            if confirmed:
                verdict = "confirmed"
            elif dismissed:
                verdict = "dismissed"
            elif ambiguous:
                verdict = "ambiguous"

            if verdict:
                from dashboard import api_client
                api_base = st.session_state.get("api_base")
                try:
                    api_client.review_event(event["id"], verdict=verdict, notes=notes, api_base=api_base)
                    st.success(f"Marked {verdict}. Refreshing...")
                    st.rerun()
                except Exception as e:
                    st.error(f"Failed to save verdict: {e}")


def filter_sidebar() -> dict:
    """Render the reviewer filter controls in the sidebar. Returns filter dict."""
    st.sidebar.markdown("### Filters")

    reviewed_choice = st.sidebar.radio(
        "Review status",
        options=["Pending", "Reviewed", "All"],
        index=0,
        horizontal=True,
    )
    if reviewed_choice == "Pending":
        reviewed_filter = False
    elif reviewed_choice == "Reviewed":
        reviewed_filter = True
    else:
        reviewed_filter = None

    min_score = st.sidebar.slider(
        "Minimum peak score",
        min_value=0.0, max_value=1.0, value=0.0, step=0.05,
        help="Filter out low-severity events",
    )

    limit = st.sidebar.number_input(
        "Max events to load",
        min_value=10, max_value=1000, value=100, step=10,
    )

    return {
        "reviewed": reviewed_filter,
        "min_score": None if min_score == 0.0 else min_score,
        "limit": int(limit),
    }
