"""
db/session.py
─────────────
Async SQLAlchemy session factory.
Defaults to SQLite (zero-config dev). Switch to PostgreSQL by setting
DATABASE_URL=postgresql+asyncpg://user:pass@host/dbname in .env.
"""
from __future__ import annotations

from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from config import settings
from db.models import Base

engine = create_async_engine(
    settings.DATABASE_URL,
    echo=False,
    # SQLite needs check_same_thread disabled for async
    connect_args={"check_same_thread": False} if "sqlite" in settings.DATABASE_URL else {},
)

AsyncSessionFactory = async_sessionmaker(
    engine,
    class_=AsyncSession,
    expire_on_commit=False,
)


async def init_db() -> None:
    """Create all tables on startup (idempotent)."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
