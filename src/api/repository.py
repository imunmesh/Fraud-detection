"""SQLAlchemy repository for FraudShield AI PostgreSQL persistence."""
from bisect import bisect_left
from datetime import datetime, timezone
import math

import numpy as np
import pandas as pd
from sqlalchemy import case, delete, func, or_, select
from sqlalchemy.orm import Session

from .db_models import (
    DetectionResultModel,
    InvestigationReportModel,
    TransactionModel,
    UploadModel,
)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _iso(dt: datetime | None) -> str:
    if dt is None:
        return _utcnow().isoformat()
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.isoformat()


def create_upload_and_transactions(
    db: Session,
    *,
    upload_id: str,
    filename: str,
    size_bytes: int,
    columns: list[str],
    has_ground_truth_label: bool,
    transaction_types: dict[str, int],
    step_min: int,
    step_max: int,
    total_amount: float,
    ordered_df: pd.DataFrame,
) -> UploadModel:
    """Persist an upload header and all validated transaction rows in one transaction."""
    upload = UploadModel(
        upload_id=upload_id,
        filename=filename,
        size_bytes=size_bytes,
        row_count=int(len(ordered_df)),
        columns_json=columns,
        has_ground_truth_label=has_ground_truth_label,
        transaction_types_json=transaction_types,
        step_min=step_min,
        step_max=step_max,
        total_amount=total_amount,
        detection_status="uploaded",
        uploaded_at=_utcnow(),
    )
    db.add(upload)

    has_label = "isFraud" in ordered_df.columns
    tx_rows = [
        TransactionModel(
            upload_id=upload_id,
            row_index=int(idx),
            step=int(row["step"]),
            type=str(row["type"]),
            amount=float(row["amount"]),
            name_orig=str(row["nameOrig"]),
            oldbalance_org=float(row["oldbalanceOrg"]),
            newbalance_orig=float(row["newbalanceOrig"]),
            name_dest=str(row["nameDest"]),
            oldbalance_dest=float(row["oldbalanceDest"]),
            newbalance_dest=float(row["newbalanceDest"]),
            actual_fraud=(int(row["isFraud"]) if has_label and pd.notna(row["isFraud"]) else None),
        )
        for idx, row in ordered_df.iterrows()
    ]
    db.add_all(tx_rows)
    db.flush()
    return upload


def get_upload(db: Session, upload_id: str | None = None) -> UploadModel | None:
    if upload_id:
        return db.get(UploadModel, upload_id)
    stmt = select(UploadModel).order_by(UploadModel.uploaded_at.desc()).limit(1)
    return db.execute(stmt).scalar_one_or_none()


def get_latest_detected_upload(db: Session, upload_id: str | None = None) -> UploadModel | None:
    if upload_id:
        stmt = select(UploadModel).where(
            UploadModel.upload_id == upload_id,
            UploadModel.detection_status == "detected",
        )
        return db.execute(stmt).scalar_one_or_none()
    stmt = (
        select(UploadModel)
        .where(UploadModel.detection_status == "detected")
        .order_by(UploadModel.detected_at.desc(), UploadModel.uploaded_at.desc())
        .limit(1)
    )
    return db.execute(stmt).scalar_one_or_none()


def get_upload_transactions(db: Session, upload_id: str) -> list[TransactionModel]:
    stmt = (
        select(TransactionModel)
        .where(TransactionModel.upload_id == upload_id)
        .order_by(TransactionModel.row_index.asc())
    )
    return list(db.execute(stmt).scalars().all())


def get_prior_destination_counts(
    db: Session,
    upload_id: str,
    ordered_df: pd.DataFrame,
) -> np.ndarray:
    """Count prior persisted transactions to each `nameDest` in strictly earlier `step`s.

    Excludes `upload_id` itself, same-step rows (`db.step == row.step`), and future rows
    (`db.step > row.step`).
    """
    n = len(ordered_df)
    if n == 0:
        return np.zeros(0, dtype=np.int64)

    max_step = int(ordered_df["step"].max())
    if max_step <= 0:
        return np.zeros(n, dtype=np.int64)

    unique_dests = ordered_df["nameDest"].astype(str).unique().tolist()
    counts_by_dest: dict[str, list[tuple[int, int]]] = {}

    chunk_size = 900
    for start in range(0, len(unique_dests), chunk_size):
        chunk = unique_dests[start : start + chunk_size]
        stmt = (
            select(
                TransactionModel.name_dest,
                TransactionModel.step,
                func.count(TransactionModel.transaction_id),
            )
            .where(
                TransactionModel.upload_id != upload_id,
                TransactionModel.name_dest.in_(chunk),
                TransactionModel.step < max_step,
            )
            .group_by(TransactionModel.name_dest, TransactionModel.step)
        )
        for name_dest, step_val, cnt in db.execute(stmt).all():
            counts_by_dest.setdefault(str(name_dest), []).append((int(step_val), int(cnt)))

    if not counts_by_dest:
        return np.zeros(n, dtype=np.int64)

    prefix_index: dict[str, tuple[list[int], list[int]]] = {}
    for dest, pairs in counts_by_dest.items():
        pairs.sort(key=lambda pair: pair[0])
        steps: list[int] = []
        prefix: list[int] = []
        running = 0
        for st, c in pairs:
            running += c
            steps.append(st)
            prefix.append(running)
        prefix_index[dest] = (steps, prefix)

    out = np.zeros(n, dtype=np.int64)
    for i, (dest, row_step) in enumerate(zip(ordered_df["nameDest"].astype(str), ordered_df["step"].astype(int))):
        entry = prefix_index.get(dest)
        if entry is None:
            continue
        steps, prefix = entry
        pos = bisect_left(steps, int(row_step))
        if pos > 0:
            out[i] = prefix[pos - 1]
    return out


def save_detection_results(
    db: Session,
    upload: UploadModel,
    tx_models: list[TransactionModel],
    scored_df: pd.DataFrame,
    features_df: pd.DataFrame,
    thresholds_used: dict[str, float],
    engineered_fields: list[str],
    int_context_fields: set[str],
) -> list[DetectionResultModel]:
    """Replace any prior detection results for `upload` and store new predictions."""
    db.execute(delete(DetectionResultModel).where(DetectionResultModel.upload_id == upload.upload_id))

    now = _utcnow()
    detections: list[DetectionResultModel] = []
    for pos, tx in enumerate(tx_models):
        s_row = scored_df.iloc[pos]
        f_row = features_df.iloc[pos]

        eng_context = {
            col: (int(f_row[col]) if col in int_context_fields else round(float(f_row[col]), 6))
            for col in engineered_fields
        }
        feat_dict = {str(col): float(f_row[col]) for col in features_df.columns}

        detections.append(
            DetectionResultModel(
                transaction_id=tx.transaction_id,
                upload_id=upload.upload_id,
                xgb_prob=round(float(s_row["xgb_prob"]), 6),
                rf_prob=round(float(s_row["rf_prob"]), 6),
                anomaly_score=round(float(s_row["anomaly_score"]), 6),
                fraud_risk_score=round(float(s_row["risk_score"]), 6),
                risk_category=str(s_row["risk_category"]),
                predicted_fraud=bool(int(s_row["flagged"]) == 1),
                engineered_context_json=eng_context,
                features_json=feat_dict,
                thresholds_used_json=thresholds_used,
                created_at=now,
            )
        )

    db.add_all(detections)
    upload.detection_status = "detected"
    upload.detected_at = now
    db.flush()
    return detections


def query_transactions(
    db: Session,
    *,
    upload_id: str,
    risk_category: str | None = None,
    predicted_fraud: bool | None = None,
    tx_type: str | None = None,
    search: str | None = None,
    page: int = 1,
    page_size: int = 50,
    sort_by: str = "fraud_risk_score",
    order: str = "desc",
) -> tuple[int, int, list[tuple[TransactionModel, DetectionResultModel]]]:
    """Query paginated, filtered, searched, and sorted transactions from the database."""
    filters = [TransactionModel.upload_id == upload_id]
    if risk_category is not None:
        filters.append(DetectionResultModel.risk_category == risk_category)
    if predicted_fraud is not None:
        filters.append(DetectionResultModel.predicted_fraud == predicted_fraud)
    if tx_type is not None and tx_type.strip():
        filters.append(TransactionModel.type == tx_type.strip())
    if search is not None and search.strip():
        term = search.strip()
        if term.isdigit():
            filters.append(TransactionModel.transaction_id == int(term))
        else:
            like_term = f"%{term}%"
            filters.append(
                or_(
                    TransactionModel.name_orig.ilike(like_term),
                    TransactionModel.name_dest.ilike(like_term),
                    TransactionModel.type.ilike(like_term),
                )
            )

    count_stmt = (
        select(func.count(TransactionModel.transaction_id))
        .join(DetectionResultModel, DetectionResultModel.transaction_id == TransactionModel.transaction_id)
        .where(*filters)
    )
    total = int(db.execute(count_stmt).scalar_one() or 0)
    total_pages = max(1, math.ceil(total / page_size)) if total > 0 else 0

    sort_col_map = {
        "fraud_risk_score": DetectionResultModel.fraud_risk_score,
        "amount": TransactionModel.amount,
        "step": TransactionModel.step,
        "transaction_id": TransactionModel.transaction_id,
    }
    sort_col = sort_col_map[sort_by]
    primary_order = sort_col.asc() if order == "asc" else sort_col.desc()

    stmt = (
        select(TransactionModel, DetectionResultModel)
        .join(DetectionResultModel, DetectionResultModel.transaction_id == TransactionModel.transaction_id)
        .where(*filters)
        .order_by(primary_order, TransactionModel.transaction_id.asc())
        .offset((page - 1) * page_size)
        .limit(page_size)
    )
    rows = list(db.execute(stmt).all())
    return total, total_pages, rows


def get_transaction_with_detection(
    db: Session,
    transaction_id: int,
    upload_id: str | None = None,
) -> tuple[TransactionModel, DetectionResultModel] | None:
    stmt = (
        select(TransactionModel, DetectionResultModel)
        .join(DetectionResultModel, DetectionResultModel.transaction_id == TransactionModel.transaction_id)
        .where(TransactionModel.transaction_id == transaction_id)
    )
    if upload_id:
        stmt = stmt.where(TransactionModel.upload_id == upload_id)
    row = db.execute(stmt).first()
    return (row[0], row[1]) if row else None


def upsert_shap_explanation(
    db: Session,
    *,
    transaction_id: int,
    upload_id: str,
    base_value: float,
    scope_note: str,
    top_factors: list[dict],
    all_contributions: dict[str, float],
) -> InvestigationReportModel:
    stmt = (
        select(InvestigationReportModel)
        .where(
            InvestigationReportModel.transaction_id == transaction_id,
            InvestigationReportModel.upload_id == upload_id,
        )
        .order_by(InvestigationReportModel.id.desc())
        .limit(1)
    )
    report = db.execute(stmt).scalar_one_or_none()
    now = _utcnow()
    if report is None:
        report = InvestigationReportModel(
            transaction_id=transaction_id,
            upload_id=upload_id,
            model_explained="xgboost",
            shap_scale="log-odds",
            shap_base_value=base_value,
            shap_scope_note=scope_note,
            shap_top_factors_json=top_factors,
            shap_all_contributions_json=all_contributions,
            created_at=now,
            updated_at=now,
        )
        db.add(report)
    else:
        report.shap_base_value = base_value
        report.shap_scope_note = scope_note
        report.shap_top_factors_json = top_factors
        report.shap_all_contributions_json = all_contributions
        report.updated_at = now
    db.flush()
    return report


def save_investigation_report(
    db: Session,
    *,
    transaction_id: int,
    upload_id: str,
    base_value: float,
    scope_note: str,
    top_factors: list[dict],
    all_contributions: dict[str, float],
    backend_requested: str,
    backend_used: str,
    fallback_used: bool,
    fallback_reason: str | None,
    summary: str,
    grounding_warnings: list[str],
    case_sent_to_llm: dict,
) -> InvestigationReportModel:
    stmt = (
        select(InvestigationReportModel)
        .where(
            InvestigationReportModel.transaction_id == transaction_id,
            InvestigationReportModel.upload_id == upload_id,
        )
        .order_by(InvestigationReportModel.id.desc())
        .limit(1)
    )
    report = db.execute(stmt).scalar_one_or_none()
    now = _utcnow()
    if report is None:
        report = InvestigationReportModel(
            transaction_id=transaction_id,
            upload_id=upload_id,
            model_explained="xgboost",
            shap_scale="log-odds",
            created_at=now,
            updated_at=now,
        )
        db.add(report)

    report.shap_base_value = base_value
    report.shap_scope_note = scope_note
    report.shap_top_factors_json = top_factors
    report.shap_all_contributions_json = all_contributions
    report.backend_requested = backend_requested
    report.backend_used = backend_used
    report.fallback_used = fallback_used
    report.fallback_reason = fallback_reason
    report.investigation_summary = summary
    report.grounding_warnings_json = grounding_warnings
    report.case_sent_to_llm_json = case_sent_to_llm
    report.updated_at = now
    db.flush()
    return report


def get_investigation_report(
    db: Session,
    transaction_id: int,
    upload_id: str | None = None,
) -> InvestigationReportModel | None:
    stmt = select(InvestigationReportModel).where(
        InvestigationReportModel.transaction_id == transaction_id,
        InvestigationReportModel.investigation_summary.is_not(None),
    )
    if upload_id:
        stmt = stmt.where(InvestigationReportModel.upload_id == upload_id)
    stmt = stmt.order_by(InvestigationReportModel.updated_at.desc(), InvestigationReportModel.id.desc()).limit(1)
    return db.execute(stmt).scalar_one_or_none()


def get_dashboard_aggregates(db: Session, upload_id: str) -> dict:
    agg_stmt = select(
        func.count(DetectionResultModel.id),
        func.coalesce(func.sum(case((DetectionResultModel.predicted_fraud.is_(True), 1), else_=0)), 0),
        func.coalesce(func.sum(case((DetectionResultModel.risk_category == "High", 1), else_=0)), 0),
        func.coalesce(func.avg(DetectionResultModel.fraud_risk_score), 0.0),
    ).where(DetectionResultModel.upload_id == upload_id)

    total, suspicious, high_risk, avg_score = db.execute(agg_stmt).one()

    bucket_stmt = (
        select(DetectionResultModel.risk_category, func.count(DetectionResultModel.id))
        .where(DetectionResultModel.upload_id == upload_id)
        .group_by(DetectionResultModel.risk_category)
    )
    counts = {"Low": 0, "Medium": 0, "High": 0}
    for cat, cnt in db.execute(bucket_stmt).all():
        counts[str(cat)] = int(cnt)

    return {
        "total": int(total or 0),
        "suspicious": int(suspicious or 0),
        "high_risk": int(high_risk or 0),
        "avg_score": float(avg_score or 0.0),
        "counts": counts,
    }


def list_uploads(db: Session, limit: int = 50) -> list[UploadModel]:
    stmt = select(UploadModel).order_by(UploadModel.uploaded_at.desc()).limit(limit)
    return list(db.execute(stmt).scalars().all())


def get_dashboard_analytics(db: Session, upload_id: str) -> dict:
    step_stmt = (
        select(
            TransactionModel.step,
            func.count(TransactionModel.transaction_id),
            func.coalesce(func.sum(case((DetectionResultModel.predicted_fraud.is_(True), 1), else_=0)), 0),
            func.coalesce(func.sum(TransactionModel.amount), 0.0),
        )
        .join(DetectionResultModel, DetectionResultModel.transaction_id == TransactionModel.transaction_id)
        .where(TransactionModel.upload_id == upload_id)
        .group_by(TransactionModel.step)
        .order_by(TransactionModel.step.asc())
    )
    step_volume = [
        {
            "step": int(step_val),
            "total_count": int(cnt),
            "suspicious_count": int(susp),
            "total_amount": round(float(amt), 2),
        }
        for step_val, cnt, susp, amt in db.execute(step_stmt).all()
    ]

    scores_stmt = select(
        DetectionResultModel.fraud_risk_score,
        DetectionResultModel.predicted_fraud,
    ).where(DetectionResultModel.upload_id == upload_id)

    bins = [
        {"bucket": f"{i/10:.1f}-{(i+1)/10:.1f}", "min_score": i / 10.0, "max_score": (i + 1) / 10.0, "count": 0, "suspicious_count": 0}
        for i in range(10)
    ]
    for score_val, pred in db.execute(scores_stmt).all():
        idx = min(9, max(0, int(float(score_val) * 10)))
        bins[idx]["count"] += 1
        if pred:
            bins[idx]["suspicious_count"] += 1

    return {"step_volume": step_volume, "score_distribution": bins}


def query_reports(
    db: Session,
    *,
    upload_id: str | None = None,
    risk_category: str | None = None,
    date_from: datetime | None = None,
    date_to: datetime | None = None,
    page: int = 1,
    page_size: int = 50,
) -> tuple[int, int, list[tuple[InvestigationReportModel, TransactionModel, DetectionResultModel]]]:
    filters = [InvestigationReportModel.investigation_summary.is_not(None)]
    if upload_id:
        filters.append(InvestigationReportModel.upload_id == upload_id)
    if risk_category:
        filters.append(DetectionResultModel.risk_category == risk_category)
    if date_from is not None:
        filters.append(InvestigationReportModel.updated_at >= date_from)
    if date_to is not None:
        filters.append(InvestigationReportModel.updated_at <= date_to)

    count_stmt = (
        select(func.count(InvestigationReportModel.id))
        .join(TransactionModel, TransactionModel.transaction_id == InvestigationReportModel.transaction_id)
        .join(DetectionResultModel, DetectionResultModel.transaction_id == InvestigationReportModel.transaction_id)
        .where(*filters)
    )
    total = int(db.execute(count_stmt).scalar_one() or 0)
    total_pages = max(1, math.ceil(total / page_size)) if total > 0 else 0

    stmt = (
        select(InvestigationReportModel, TransactionModel, DetectionResultModel)
        .join(TransactionModel, TransactionModel.transaction_id == InvestigationReportModel.transaction_id)
        .join(DetectionResultModel, DetectionResultModel.transaction_id == InvestigationReportModel.transaction_id)
        .where(*filters)
        .order_by(InvestigationReportModel.updated_at.desc(), InvestigationReportModel.id.desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
    )
    rows = list(db.execute(stmt).all())
    return total, total_pages, rows
