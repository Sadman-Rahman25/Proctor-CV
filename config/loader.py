"""Central config loader. Import load_settings anywhere in the codebase."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SETTINGS_PATH = PROJECT_ROOT / "config" / "settings.yaml"


@lru_cache(maxsize=1)
def load_settings() -> dict[str, Any]:
    """Load settings.yaml + .env once, cache the result."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    with open(SETTINGS_PATH, "r", encoding="utf-8") as f:
        settings = yaml.safe_load(f)
    return settings


def get_env(key: str, default: str | None = None) -> str | None:
    return os.getenv(key, default)


def get_project_root() -> Path:
    return PROJECT_ROOT


if __name__ == "__main__":
    settings = load_settings()
    print(f"Project root: {get_project_root()}")
    print(f"Pipeline target FPS: {settings['pipeline']['target_fps']}")
    print(f"Fusion method: {settings['fusion']['method']}")
