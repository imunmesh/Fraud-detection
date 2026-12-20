"""Initial PostgreSQL schema for FraudShield AI.

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-12-20
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0001_initial_schema"
down_revision: Union[str, Sequence[str], None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "uploads",
        sa.Column("upload_id", sa.String(length=64), primary_key=True),
        sa.Column("filename", sa.String(length=255), nullable=False),
        sa.Column("size_bytes", sa.BigInteger(), nullable=False),
        sa.Column("row_count", sa.Integer(), nullable=False),
        sa.Column("columns_json", sa.JSON(), nullable=False),
        sa.Column("has_ground_truth_label", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("transaction_types_json", sa.JSON(), nullable=False),
        sa.Column("step_min", sa.Integer(), nullable=False),
        sa.Column("step_max", sa.Integer(), nullable=False),
        sa.Column("total_amount", sa.Float(), nullable=False),
        sa.Column("detection_status", sa.String(length=32), nullable=False, server_default="uploaded"),
        sa.Column("uploaded_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("detected_at", sa.DateTime(timezone=True), nullable=True),
    )

    op.create_table(
        "transactions",
        sa.Column("transaction_id", sa.BigInteger().with_variant(sa.Integer(), "sqlite"), primary_key=True, autoincrement=True),
        sa.Column("upload_id", sa.String(length=64), sa.ForeignKey("uploads.upload_id", ondelete="CASCADE"), nullable=False),
        sa.Column("row_index", sa.Integer(), nullable=False),
        sa.Column("step", sa.Integer(), nullable=False),
        sa.Column("type", sa.String(length=32), nullable=False),
        sa.Column("amount", sa.Float(), nullable=False),
        sa.Column("name_orig", sa.String(length=128), nullable=False),
        sa.Column("oldbalance_org", sa.Float(), nullable=False),
        sa.Column("newbalance_orig", sa.Float(), nullable=False),
        sa.Column("name_dest", sa.String(length=128), nullable=False),
        sa.Column("oldbalance_dest", sa.Float(), nullable=False),
        sa.Column("newbalance_dest", sa.Float(), nullable=False),
        sa.Column("actual_fraud", sa.Integer(), nullable=True),
    )
    op.create_index("ix_transactions_upload_id", "transactions", ["upload_id"])
    op.create_index("ix_transactions_upload_row", "transactions", ["upload_id", "row_index"], unique=True)
    op.create_index("ix_transactions_dest_step", "transactions", ["name_dest", "step"])
    op.create_index("ix_transactions_step", "transactions", ["step"])
    op.create_index("ix_transactions_type", "transactions", ["type"])
    op.create_index("ix_transactions_name_orig", "transactions", ["name_orig"])
    op.create_index("ix_transactions_name_dest", "transactions", ["name_dest"])

    op.create_table(
        "detection_results",
        sa.Column("id", sa.BigInteger().with_variant(sa.Integer(), "sqlite"), primary_key=True, autoincrement=True),
        sa.Column("transaction_id", sa.BigInteger().with_variant(sa.Integer(), "sqlite"), sa.ForeignKey("transactions.transaction_id", ondelete="CASCADE"), nullable=False, unique=True),
        sa.Column("upload_id", sa.String(length=64), sa.ForeignKey("uploads.upload_id", ondelete="CASCADE"), nullable=False),
        sa.Column("xgb_prob", sa.Float(), nullable=False),
        sa.Column("rf_prob", sa.Float(), nullable=False),
        sa.Column("anomaly_score", sa.Float(), nullable=False),
        sa.Column("fraud_risk_score", sa.Float(), nullable=False),
        sa.Column("risk_category", sa.String(length=16), nullable=False),
        sa.Column("predicted_fraud", sa.Boolean(), nullable=False),
        sa.Column("engineered_context_json", sa.JSON(), nullable=False),
        sa.Column("features_json", sa.JSON(), nullable=False),
        sa.Column("thresholds_used_json", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_detection_results_transaction_id", "detection_results", ["transaction_id"], unique=True)
    op.create_index("ix_detection_results_upload_id", "detection_results", ["upload_id"])
    op.create_index("ix_detection_results_fraud_risk_score", "detection_results", ["fraud_risk_score"])
    op.create_index("ix_detection_results_risk_category", "detection_results", ["risk_category"])
    op.create_index("ix_detection_results_predicted_fraud", "detection_results", ["predicted_fraud"])
    op.create_index("ix_detection_upload_risk", "detection_results", ["upload_id", "risk_category", "predicted_fraud"])

    op.create_table(
        "investigation_reports",
        sa.Column("id", sa.BigInteger().with_variant(sa.Integer(), "sqlite"), primary_key=True, autoincrement=True),
        sa.Column("transaction_id", sa.BigInteger().with_variant(sa.Integer(), "sqlite"), sa.ForeignKey("transactions.transaction_id", ondelete="CASCADE"), nullable=False),
        sa.Column("upload_id", sa.String(length=64), sa.ForeignKey("uploads.upload_id", ondelete="CASCADE"), nullable=False),
        sa.Column("model_explained", sa.String(length=32), nullable=False),
        sa.Column("shap_scale", sa.String(length=32), nullable=False),
        sa.Column("shap_base_value", sa.Float(), nullable=True),
        sa.Column("shap_scope_note", sa.Text(), nullable=False),
        sa.Column("shap_top_factors_json", sa.JSON(), nullable=True),
        sa.Column("shap_all_contributions_json", sa.JSON(), nullable=True),
        sa.Column("backend_requested", sa.String(length=32), nullable=True),
        sa.Column("backend_used", sa.String(length=32), nullable=True),
        sa.Column("fallback_used", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("fallback_reason", sa.Text(), nullable=True),
        sa.Column("investigation_summary", sa.Text(), nullable=True),
        sa.Column("grounding_warnings_json", sa.JSON(), nullable=True),
        sa.Column("case_sent_to_llm_json", sa.JSON(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_investigation_reports_transaction_id", "investigation_reports", ["transaction_id"])
    op.create_index("ix_investigation_reports_upload_id", "investigation_reports", ["upload_id"])
    op.create_index("ix_investigation_tx_upload", "investigation_reports", ["transaction_id", "upload_id"])


def downgrade() -> None:
    op.drop_table("investigation_reports")
    op.drop_table("detection_results")
    op.drop_table("transactions")
    op.drop_table("uploads")
