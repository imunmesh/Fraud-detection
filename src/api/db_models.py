"""SQLAlchemy ORM models for FraudShield AI PostgreSQL persistence."""
from datetime import datetime, timezone

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .db import Base

AutoID = BigInteger().with_variant(Integer, "sqlite")


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class UploadModel(Base):
    __tablename__ = "uploads"

    upload_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    size_bytes: Mapped[int] = mapped_column(BigInteger, nullable=False)
    row_count: Mapped[int] = mapped_column(Integer, nullable=False)
    columns_json: Mapped[list] = mapped_column(JSON, nullable=False)
    has_ground_truth_label: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    transaction_types_json: Mapped[dict] = mapped_column(JSON, nullable=False)
    step_min: Mapped[int] = mapped_column(Integer, nullable=False)
    step_max: Mapped[int] = mapped_column(Integer, nullable=False)
    total_amount: Mapped[float] = mapped_column(Float, nullable=False)
    detection_status: Mapped[str] = mapped_column(String(32), nullable=False, default="uploaded")
    uploaded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow)
    detected_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    transactions: Mapped[list["TransactionModel"]] = relationship(
        back_populates="upload", cascade="all, delete-orphan"
    )


class TransactionModel(Base):
    __tablename__ = "transactions"
    __table_args__ = (
        Index("ix_transactions_upload_row", "upload_id", "row_index", unique=True),
        Index("ix_transactions_dest_step", "name_dest", "step"),
    )

    transaction_id: Mapped[int] = mapped_column(AutoID, primary_key=True, autoincrement=True)
    upload_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("uploads.upload_id", ondelete="CASCADE"), nullable=False, index=True
    )
    row_index: Mapped[int] = mapped_column(Integer, nullable=False)
    step: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    type: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    amount: Mapped[float] = mapped_column(Float, nullable=False)
    name_orig: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    oldbalance_org: Mapped[float] = mapped_column(Float, nullable=False)
    newbalance_orig: Mapped[float] = mapped_column(Float, nullable=False)
    name_dest: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    oldbalance_dest: Mapped[float] = mapped_column(Float, nullable=False)
    newbalance_dest: Mapped[float] = mapped_column(Float, nullable=False)
    actual_fraud: Mapped[int | None] = mapped_column(Integer, nullable=True)

    upload: Mapped["UploadModel"] = relationship(back_populates="transactions")
    detection_result: Mapped["DetectionResultModel | None"] = relationship(
        back_populates="transaction", uselist=False, cascade="all, delete-orphan"
    )
    investigation_reports: Mapped[list["InvestigationReportModel"]] = relationship(
        back_populates="transaction", cascade="all, delete-orphan"
    )


class DetectionResultModel(Base):
    __tablename__ = "detection_results"
    __table_args__ = (
        Index("ix_detection_upload_risk", "upload_id", "risk_category", "predicted_fraud"),
    )

    id: Mapped[int] = mapped_column(AutoID, primary_key=True, autoincrement=True)
    transaction_id: Mapped[int] = mapped_column(
        AutoID,
        ForeignKey("transactions.transaction_id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
        index=True,
    )
    upload_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("uploads.upload_id", ondelete="CASCADE"), nullable=False, index=True
    )
    xgb_prob: Mapped[float] = mapped_column(Float, nullable=False)
    rf_prob: Mapped[float] = mapped_column(Float, nullable=False)
    anomaly_score: Mapped[float] = mapped_column(Float, nullable=False)
    fraud_risk_score: Mapped[float] = mapped_column(Float, nullable=False, index=True)
    risk_category: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    predicted_fraud: Mapped[bool] = mapped_column(Boolean, nullable=False, index=True)
    engineered_context_json: Mapped[dict] = mapped_column(JSON, nullable=False)
    features_json: Mapped[dict] = mapped_column(JSON, nullable=False)
    thresholds_used_json: Mapped[dict] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow)

    transaction: Mapped["TransactionModel"] = relationship(back_populates="detection_result")


class InvestigationReportModel(Base):
    __tablename__ = "investigation_reports"
    __table_args__ = (
        Index("ix_investigation_tx_upload", "transaction_id", "upload_id"),
    )

    id: Mapped[int] = mapped_column(AutoID, primary_key=True, autoincrement=True)
    transaction_id: Mapped[int] = mapped_column(
        AutoID, ForeignKey("transactions.transaction_id", ondelete="CASCADE"), nullable=False, index=True
    )
    upload_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("uploads.upload_id", ondelete="CASCADE"), nullable=False, index=True
    )
    model_explained: Mapped[str] = mapped_column(String(32), nullable=False, default="xgboost")
    shap_scale: Mapped[str] = mapped_column(String(32), nullable=False, default="log-odds")
    shap_base_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    shap_scope_note: Mapped[str] = mapped_column(Text, nullable=False)
    shap_top_factors_json: Mapped[list | None] = mapped_column(JSON, nullable=True)
    shap_all_contributions_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    backend_requested: Mapped[str | None] = mapped_column(String(32), nullable=True)
    backend_used: Mapped[str | None] = mapped_column(String(32), nullable=True)
    fallback_used: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    fallback_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    investigation_summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    grounding_warnings_json: Mapped[list | None] = mapped_column(JSON, nullable=True)
    case_sent_to_llm_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow, onupdate=_utcnow
    )

    transaction: Mapped["TransactionModel"] = relationship(back_populates="investigation_reports")
