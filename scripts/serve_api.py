"""Launch the Proctor-CV FastAPI service.

Usage:
  python -m scripts.serve_api                 # default: 127.0.0.1:8000
  python -m scripts.serve_api --port 8100
"""
from __future__ import annotations

import argparse

import uvicorn


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--reload", action="store_true", help="dev only: auto-reload on file change")
    args = p.parse_args()

    uvicorn.run(
        "api.main:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info",
    )


if __name__ == "__main__":
    main()
