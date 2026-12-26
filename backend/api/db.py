"""SQLAlchemy 2.0 job queue models with lease/heartbeat recovery."""

import os
from datetime import datetime, timedelta, timezone
from typing import Any, cast

from sqlalchemy import (
    DateTime,
    Float,
    ForeignKey,
    Integer,
    LargeBinary,
    String,
    Text,
    and_,
    create_engine,
    delete,
    or_,
    select,
    text,
    update,
)
from sqlalchemy.engine import CursorResult
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./apnea_jobs.db")

_connect_args = (
    {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
)
# pre_ping replaces connections that died, for example after a database restart.
engine = create_engine(DATABASE_URL, connect_args=_connect_args, future=True, pool_pre_ping=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)


class Base(DeclarativeBase):
    pass


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class AnalysisJob(Base):
    __tablename__ = "analysis_jobs"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, index=True)
    status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="queued", index=True
    )
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    sample_rate: Mapped[int] = mapped_column(Integer, nullable=False)
    locked_threshold: Mapped[float] = mapped_column(Float, nullable=False, default=0.5)
    model_version: Mapped[str] = mapped_column(String(128), nullable=False)
    worker_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    max_attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=3)
    lease_expires_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True, index=True
    )
    heartbeat_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    result_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow, onupdate=utcnow
    )


class JobPayload(Base):
    """Temporary raw float32 ECG signal bytes; deleted once a job completes or fails."""

    __tablename__ = "job_payloads"

    job_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("analysis_jobs.id", ondelete="CASCADE"),
        primary_key=True,
    )
    signal_bytes: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)


def init_db(target_engine=None) -> None:
    """Create database tables if they do not already exist."""
    eng = target_engine or engine
    if eng.dialect.name != "postgresql":
        Base.metadata.create_all(bind=eng)
        return
    # The API and worker start together; without a lock both may try to create the tables.
    with eng.begin() as conn:
        conn.execute(text("SELECT pg_advisory_xact_lock(727274)"))
        Base.metadata.create_all(bind=conn)


def fail_exhausted_jobs(session: Session, now: datetime | None = None) -> int:
    """Fail stale jobs with no retries left, and drop the raw ECG of all failed jobs."""
    ts = now or utcnow()
    result = cast(
        CursorResult[Any],
        session.execute(
            update(AnalysisJob)
            .where(
                AnalysisJob.status == "running",
                AnalysisJob.lease_expires_at < ts,
                AnalysisJob.attempts >= AnalysisJob.max_attempts,
            )
            .values(
                status="failed",
                error="worker lease expired and max attempts exceeded",
                updated_at=ts,
            )
        ),
    )
    session.execute(
        delete(JobPayload)
        .where(JobPayload.job_id.in_(select(AnalysisJob.id).where(AnalysisJob.status == "failed")))
        .execution_options(synchronize_session=False)
    )
    session.commit()
    return int(result.rowcount or 0)


def claim_next_job(
    session: Session,
    worker_id: str,
    lease_seconds: int = 120,
    now: datetime | None = None,
) -> AnalysisJob | None:
    """Claim a queued or lease-expired job using FOR UPDATE SKIP LOCKED on Postgres."""
    ts = now or utcnow()
    fail_exhausted_jobs(session, now=ts)

    claimable = and_(
        or_(
            AnalysisJob.status == "queued",
            and_(
                AnalysisJob.status == "running",
                AnalysisJob.lease_expires_at < ts,
            ),
        ),
        AnalysisJob.attempts < AnalysisJob.max_attempts,
    )
    stmt = (
        select(AnalysisJob)
        .where(claimable)
        .order_by(AnalysisJob.created_at.asc())
        .limit(1)
    )
    bind = session.get_bind()
    if bind is not None and bind.dialect.name == "postgresql":
        stmt = stmt.with_for_update(skip_locked=True)

    job = session.execute(stmt).scalars().first()
    if job is None:
        return None

    lease_until = ts + timedelta(seconds=lease_seconds)
    job.status = "running"
    job.worker_id = worker_id
    job.attempts = job.attempts + 1
    job.heartbeat_at = ts
    job.lease_expires_at = lease_until
    job.updated_at = ts
    session.commit()
    session.refresh(job)
    return job


def extend_job_lease(
    session: Session,
    job_id: str,
    worker_id: str,
    lease_seconds: int = 120,
) -> bool:
    """Refresh heartbeat_at and lease_expires_at; returns True if still owned."""
    ts = utcnow()
    result = cast(
        CursorResult[Any],
        session.execute(
            update(AnalysisJob)
            .where(
                AnalysisJob.id == job_id,
                AnalysisJob.worker_id == worker_id,
                AnalysisJob.status == "running",
            )
            .values(
                heartbeat_at=ts,
                lease_expires_at=ts + timedelta(seconds=lease_seconds),
                updated_at=ts,
            )
        ),
    )
    session.commit()
    return int(result.rowcount or 0) > 0
