"""Proctor-CV reviewer + analyst dashboard.

Run:  streamlit run dashboard/streamlit_app.py
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import pandas as pd
import streamlit as st

from dashboard import api_client
from dashboard.components import event_card, filter_sidebar
from dashboard.theme import ACCENT, MUTED, PRIMARY, SECONDARY, SUCCESS, WARNING

st.set_page_config(
    page_title="Proctor-CV",
    page_icon="👁",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _sidebar_health() -> str:
    st.sidebar.markdown("### Proctor-CV")
    st.sidebar.caption("Exam proctoring review console")
    st.sidebar.divider()

    api_base = st.sidebar.text_input(
        "API base",
        value=api_client.DEFAULT_API_BASE,
        help="Where the FastAPI service is reachable",
    )
    st.session_state["api_base"] = api_base

    try:
        health = api_client.health(api_base)
        st.sidebar.success(f"API OK - {health.get('time', 'unknown time')[:19]}")
    except Exception as e:
        st.sidebar.error(f"API unreachable: {e}")
        st.sidebar.info("Start the API: `python -m scripts.serve_api`")

    st.sidebar.divider()
    return api_base


def _reviewer_tab(api_base: str) -> None:
    filters = filter_sidebar()

    try:
        sessions = api_client.list_sessions(limit=200, api_base=api_base)
    except Exception as e:
        st.error(f"Could not load sessions: {e}")
        return
    session_map = {s["id"]: s for s in sessions}

    top_c1, top_c2 = st.columns([3, 1])
    with top_c1:
        session_options = ["All sessions"] + [
            f"[{s['id']}] {s['clip_id']}" for s in sessions
        ]
        selected = st.selectbox("Session", options=session_options, index=0)
    with top_c2:
        st.markdown("&nbsp;", unsafe_allow_html=True)
        refresh = st.button("Refresh", width="stretch")
        if refresh:
            st.rerun()

    session_id_filter = None
    if selected != "All sessions":
        session_id_filter = int(selected.split("]")[0][1:])

    try:
        events = api_client.list_events(
            reviewed=filters["reviewed"],
            session_id=session_id_filter,
            min_score=filters["min_score"],
            limit=filters["limit"],
            api_base=api_base,
        )
    except Exception as e:
        st.error(f"Could not load events: {e}")
        return

    if not events:
        st.info("No events match the current filters.")
        return

    st.markdown(f"**{len(events)} event(s)** matching current filters, sorted by peak score.")

    for event in events:
        clip_id = session_map.get(event["session_id"], {}).get("clip_id", "?")
        event_card(event, clip_id)


def _analyst_tab(api_base: str) -> None:
    try:
        sessions = api_client.list_sessions(limit=500, api_base=api_base)
        events = api_client.list_events(limit=1000, api_base=api_base)
    except Exception as e:
        st.error(f"Could not load data: {e}")
        return

    total_events = len(events)
    reviewed_count = sum(1 for e in events if e["reviewed"])
    total_sessions = len(sessions)
    total_flagged_sessions = sum(1 for s in sessions if s["num_events"] > 0)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Sessions", total_sessions)
    m2.metric("Sessions with events", total_flagged_sessions)
    m3.metric("Total events", total_events)
    m4.metric("Reviewed", f"{reviewed_count} / {total_events}")

    if not events:
        st.info("No events yet. Ingest clips via `python -m scripts.ingest_clips`.")
        return

    st.divider()

    st.markdown("#### Events per session")
    per_session = [
        {
            "clip_id": s["clip_id"],
            "num_events": s["num_events"],
            "reviewed": s["num_reviewed"],
        }
        for s in sessions if s["num_events"] > 0
    ]
    if per_session:
        df = pd.DataFrame(per_session).sort_values("num_events", ascending=False)
        st.bar_chart(df.set_index("clip_id")[["num_events", "reviewed"]])
    else:
        st.info("No sessions have events yet.")

    st.divider()

    st.markdown("#### Contributing signals across all events")
    all_signals = []
    for e in events:
        all_signals.extend(e.get("contributing_signals", []))
    if all_signals:
        signal_counts = Counter(all_signals)
        df_signals = pd.DataFrame(
            [{"signal": k, "count": v} for k, v in signal_counts.most_common()]
        )
        st.bar_chart(df_signals.set_index("signal"))
    else:
        st.info("No signal data yet.")

    st.divider()

    st.markdown("#### Detection path distribution")
    path_counts = Counter(e.get("detection_path", "?") for e in events)
    path_df = pd.DataFrame(
        [{"path": k, "count": v} for k, v in path_counts.items()]
    )
    c1, c2 = st.columns([1, 2])
    with c1:
        st.dataframe(path_df, width="stretch", hide_index=True)
    with c2:
        st.bar_chart(path_df.set_index("path"))

    st.divider()

    st.markdown("#### Reviewer verdicts (reviewed events only)")
    verdicts = Counter(
        e.get("reviewer_verdict") for e in events if e["reviewed"] and e.get("reviewer_verdict")
    )
    if verdicts:
        vdf = pd.DataFrame([{"verdict": k, "count": v} for k, v in verdicts.items()])
        st.dataframe(vdf, width="stretch", hide_index=True)
    else:
        st.info("No verdicts recorded yet - go to the Reviewer tab and mark some events.")


def main() -> None:
    api_base = _sidebar_health()

    st.markdown(
        f"<h1 style='color:{PRIMARY};margin-bottom:0;'>Proctor-CV</h1>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<p style='color:{MUTED};margin-top:0;'>Exam session review + analytics</p>",
        unsafe_allow_html=True,
    )
    st.divider()

    tab_reviewer, tab_analyst = st.tabs(["Reviewer", "Analyst"])
    with tab_reviewer:
        _reviewer_tab(api_base)
    with tab_analyst:
        _analyst_tab(api_base)


if __name__ == "__main__":
    main()
