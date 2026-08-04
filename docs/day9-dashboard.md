# Day 9 review + analytics dashboard

Streamlit dashboard on top of the Day 8 FastAPI service. Two tabs.

## Reviewer tab
Per-event triage. Sidebar filters: review status, min peak score, max results. Session picker. Each event card shows event id + clip name, peak/mean scores, metadata row, contributing signal badges, an inline video slice player (starts ~1s before the event using the source mp4 in evals/clips/), action buttons (Confirmed cheating / Dismiss / Ambiguous) + notes field, and auto-refresh after review submission.

## Analyst tab
Aggregate patterns. Four top-line metrics (sessions, sessions with events, total events, reviewed). Events per session bar chart. Contributing signals histogram. Detection path distribution (window vs direct vs mixed). Reviewer verdict breakdown.

## Design decisions

- Streamlit over React/Vue. Faster to build, deploys anywhere, matches existing portfolio project pattern.
- Dashboard reads from API, does not touch DB directly. Clean separation - dashboard could be replaced with any React SPA without changing backend.
- Neutral professional palette (navy #1E3A5F + amber + red + teal) rather than portfolio-signature coral-on-black. Distinguishes this as a product deliverable rather than a personal project artifact.
- Reusable component library in dashboard/components.py so future dashboards (e.g. Day 10 bias audit) can reuse event_card and filter_sidebar.

## Findings visible in the analytics

- normal_baseline_02 has more events (8) than any labeled cheating clip. This is direct-path attention noise from natural head micro-movements. In production these are exactly the events reviewers rapidly dismiss.
- Detection path breakdown is nearly 100 percent direct. The rolling-window fusion from Day 7 rarely crossed threshold on our 10 clips because attention weight is only 0.15 and object detectors did not fire under close-up webcam framing (Day 5 documented limitation).

Both are surfaced to the user rather than hidden.

## Deferred to v2

- Multi-user auth (currently single-user, no login)
- Per-clip evidence timeline visualization (per-frame plots of window_score)
- Bulk-review workflow (accept/dismiss N events at once)
- CSV export of reviewed events
- Real-time refresh when new events arrive (currently manual refresh)

## Reproducing

Terminal 1: python -m scripts.serve_api
Terminal 2: streamlit run dashboard/streamlit_app.py
Open http://localhost:8501
