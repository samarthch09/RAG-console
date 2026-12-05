from __future__ import annotations

import datetime as _dt
import uuid

from sqlalchemy import JSON, DateTime, Enum, Float, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base
from app.models.enums import EvalRunStatus
from app.models.mixins import TimestampMixin, UUIDMixin


class EvaluationDataset(UUIDMixin, TimestampMixin, Base):
    __tablename__ = "evaluation_datasets"
    __table_args__ = (UniqueConstraint("workspace_id", "name"),)

    workspace_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("workspaces.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    description: Mapped[str | None] = mapped_column(Text)
    created_by: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"))


class EvaluationItem(UUIDMixin, TimestampMixin, Base):
    __tablename__ = "evaluation_items"

    dataset_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("evaluation_datasets.id", ondelete="CASCADE"), index=True
    )
    external_id: Mapped[str | None] = mapped_column(String(128))
    question: Mapped[str] = mapped_column(Text, nullable=False)
    expected_answer: Mapped[str | None] = mapped_column(Text)
    relevant_chunk_ids: Mapped[list | None] = mapped_column(JSON)
    question_type: Mapped[str] = mapped_column(String(64), default="general", nullable=False)
    # upload order; created_at ties within one transaction, so it cannot order items
    position: Mapped[int] = mapped_column(Integer, default=0, nullable=False)


class EvaluationRun(UUIDMixin, TimestampMixin, Base):
    __tablename__ = "evaluation_runs"

    dataset_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("evaluation_datasets.id", ondelete="CASCADE"), index=True
    )
    status: Mapped[EvalRunStatus] = mapped_column(
        Enum(EvalRunStatus, name="eval_run_status"), default=EvalRunStatus.PENDING
    )
    config: Mapped[dict | None] = mapped_column(JSON)
    metrics: Mapped[dict | None] = mapped_column(JSON)          # aggregate summary
    metrics_by_type: Mapped[dict | None] = mapped_column(JSON)  # per question type
    error: Mapped[str | None] = mapped_column(Text)
    completed_at: Mapped[_dt.datetime | None] = mapped_column(DateTime(timezone=True))
    created_by: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"))


class EvaluationResult(UUIDMixin, TimestampMixin, Base):
    """Per-question outcome of a run: what was retrieved and how it scored, so
    failures can be inspected rather than hidden inside an average."""
    __tablename__ = "evaluation_results"
    __table_args__ = (UniqueConstraint("run_id", "item_id"),)

    run_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("evaluation_runs.id", ondelete="CASCADE"), index=True)
    item_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("evaluation_items.id", ondelete="CASCADE"), index=True)
    retrieved_ids: Mapped[list | None] = mapped_column(JSON)
    scores: Mapped[dict | None] = mapped_column(JSON)
    answer: Mapped[str | None] = mapped_column(Text)
    latency_ms: Mapped[float | None] = mapped_column(Float)
