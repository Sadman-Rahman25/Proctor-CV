"""Batch-ingest all recorded clips into the running Proctor-CV API.

Prereq: the API must already be running (python -m scripts.serve_api).
Usage:
  python -m scripts.ingest_clips
  python -m scripts.ingest_clips --clip look_away_01
  python -m scripts.ingest_clips --api http://127.0.0.1:8100 --force
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from urllib import request, error


CLIPS_ROOT = Path("evals/clips")


def ingest_one(api_base: str, clip_id: str, force: bool) -> dict | None:
    url = f"{api_base.rstrip('/')}/sessions/ingest_parquet"
    payload = {"clip_id": clip_id, "force_reextract": force}
    body = json.dumps(payload).encode()
    req = request.Request(url, data=body, method="POST")
    req.add_header("Content-Type", "application/json")
    try:
        with request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read())
    except error.HTTPError as e:
        text = e.read().decode(errors="replace")
        print(f"  ERROR {e.code} for {clip_id}: {text[:200]}", file=sys.stderr)
        return None
    except error.URLError as e:
        print(f"  ERROR reaching API for {clip_id}: {e.reason}", file=sys.stderr)
        return None


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--api", default="http://127.0.0.1:8000")
    p.add_argument("--clip", help="ingest only this clip id")
    p.add_argument("--force", action="store_true", help="replace existing session for the clip")
    args = p.parse_args()

    if args.clip:
        clip_ids = [args.clip]
    else:
        clip_ids = sorted(p.stem for p in CLIPS_ROOT.glob("*.json"))

    if not clip_ids:
        print("No clips found in evals/clips/. Nothing to ingest.")
        return

    print(f"Ingesting {len(clip_ids)} clip(s) into {args.api}")
    ok = 0
    for cid in clip_ids:
        result = ingest_one(args.api, cid, args.force)
        if result:
            print(f"  {cid}: session_id={result['session_id']}, events={result['num_events_extracted']}")
            ok += 1
    print(f"\nDone: {ok}/{len(clip_ids)} succeeded")


if __name__ == "__main__":
    main()
