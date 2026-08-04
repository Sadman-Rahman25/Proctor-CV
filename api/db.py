"""SQLite engine + session factory. Single sqlite file at data/proctor.db."""
from __future__ import annotations

from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker

DB_DIR = Path("data")
DB_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = DB_DIR / "proctor.db"
DB_URL = f"sqlite:///{DB_PATH.as_posix()}"

# check_same_thread=False needed because FastAPI dependency injection may pass
# session references across threads. SQLite itself handles concurrent readers fine.
engine = create_engine(
    DB_URL,
    connect_args={"check_same_thread": False},
    echo=False,
)

SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


class Base(DeclarativeBase):
    """SQLAlchemy 2.0 declarative base for all ORM models."""
    pass


def init_db() -> None:
    """Create all tables. Idempotent."""
    from api import models  # noqa: F401 -- ensures models are registered
    Base.metadata.create_all(engine)


def get_db():
    """FastAPI dependency: yields a session, closes on request end."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
