"""Shared test fixtures. Uses an in-memory SQLite DB and the real local
embedding model so the matching/guard behavior is exercised end-to-end."""
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.config import Settings
from app.db.database import Base
import app.db.models  # noqa: F401  (register tables)


@pytest.fixture
def engine():
    eng = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(eng)
    return eng


@pytest.fixture
def session(engine):
    SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)
    s = SessionLocal()
    try:
        yield s
    finally:
        s.rollback()
        s.close()


@pytest.fixture(scope="session")
def embedder():
    from app.providers.embeddings import LocalEmbeddingProvider

    return LocalEmbeddingProvider(Settings())


@pytest.fixture
def guard_settings():
    return Settings(
        guard_similarity_threshold=0.62,
        guard_low_confidence_threshold=0.55,
        guard_subject_threshold=0.60,
    )
