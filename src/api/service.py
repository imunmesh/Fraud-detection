"""Service layer orchestrating ML, SHAP, LLM, and PostgreSQL persistence."""
from datetime import datetime, timezone
import io
from pathlib import Path
from typing import Callable
import uuid

import numpy as np
import pandas as pd
from sqlalchemy.orm import Session, sessionmaker

from ..data import LABEL_COLUMN, validate_schema
from ..explain import TX_FIELDS, shap_contributions, top_factors
from ..features import FEATURE_COLUMNS
from ..llm import (
    BaseClient,
    LLMError,
    ResilientExplainer,
    TemplateClient,
    check_grounding,
    get_client,
)
from ..predict import score_transactions
from . import config as api_config
from . import repository
from .db import session_scope
from .db_models import DetectionResultModel, TransactionModel, UploadModel
from .exceptions import BadRequestError, ModelNotLoadedError, NotFoundError, PayloadTooLargeError
from .schemas import (
    DashboardAnalyticsResponse,
    DashboardSummaryResponse,
    DetectResponse,
    InvestigationResponse,
    PaginatedTransactionsResponse,
    ReportListItem,
    ReportsListResponse,
    RiskBucketSummary,
    RiskCategory,
    ScoreBinPoint,
    ShapFactor,
    StepVolumePoint,
    TransactionDetailResponse,
    TransactionExplanationResponse,
    TransactionPrediction,
    UploadListItem,
    UploadSummaryResponse,
)

NUMERIC_REQUIRED_COLUMNS = [
    "step",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
]
NON_NULL_TEXT_COLUMNS = ["type", "nameOrig", "nameDest"]
ENGINEERED_CONTEXT_FIELDS = [
    "hour_of_day",
    "is_night",
    "error_balance_orig",
    "error_balance_dest",
    "amount_to_balance_orig",
    "orig_emptied",
    "dest_was_empty",
    "dest_prior_txn_count",
    "dest_is_merchant",
]
INT_CONTEXT_FIELDS = {
    "hour_of_day",
    "is_night",
    "orig_emptied",
    "dest_was_empty",
    "dest_prior_txn_count",
    "dest_is_merchant",
}
SHAP_SCOPE_NOTE = (
    "These SHAP contributions explain the XGBoost model's log-odds output only, "
    "not the entire ensemble (XGBoost + Random Forest + Isolation Forest)."
)


def _require_bundle(bundle: dict | None) -> dict:
    if bundle is None:
        raise ModelNotLoadedError()
    return bundle


def _iso(dt: datetime | None) -> str:
    if dt is None:
        return datetime.now(timezone.utc).isoformat()
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.isoformat()


def _models_to_prediction(tx: TransactionModel, det: DetectionResultModel) -> TransactionPrediction:
    return TransactionPrediction(
        transaction_id=int(tx.transaction_id),
        step=int(tx.step),
        type=str(tx.type),
        amount=round(float(tx.amount), 2),
        nameOrig=str(tx.name_orig),
        oldbalanceOrg=round(float(tx.oldbalance_org), 2),
        newbalanceOrig=round(float(tx.newbalance_orig), 2),
        nameDest=str(tx.name_dest),
        oldbalanceDest=round(float(tx.oldbalance_dest), 2),
        newbalanceDest=round(float(tx.newbalance_dest), 2),
        xgb_prob=round(float(det.xgb_prob), 6),
        rf_prob=round(float(det.rf_prob), 6),
        anomaly_score=round(float(det.anomaly_score), 6),
        fraud_risk_score=round(float(det.fraud_risk_score), 6),
        risk_category=str(det.risk_category),
        predicted_fraud=bool(det.predicted_fraud),
        actual_fraud=tx.actual_fraud,
    )


def _validate_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        raise BadRequestError("Uploaded CSV contains no transaction rows.", error_code="EMPTY_CSV")
    try:
        validate_schema(df, require_label=False)
    except ValueError as exc:
        raise BadRequestError(str(exc), error_code="MISSING_COLUMNS") from exc

    cleaned = df.copy()
    for col in NON_NULL_TEXT_COLUMNS:
        if cleaned[col].isna().any() or (cleaned[col].astype(str).str.strip() == "").any():
            raise BadRequestError(
                f"Column '{col}' contains empty or null values.",
                error_code="INVALID_COLUMN_VALUES",
            )
        cleaned[col] = cleaned[col].astype(str).str.strip()

    for col in NUMERIC_REQUIRED_COLUMNS:
        converted = pd.to_numeric(cleaned[col], errors="coerce")
        if converted.isna().any() or not np.isfinite(converted.to_numpy()).all():
            raise BadRequestError(
                f"Column '{col}' contains non-numeric, NaN, or infinite values.",
                error_code="INVALID_NUMERIC_VALUES",
            )
        cleaned[col] = converted

    if (cleaned["step"] < 0).any():
        raise BadRequestError("Column 'step' must be non-negative.", error_code="INVALID_STEP")
    if (cleaned["amount"] < 0).any():
        raise BadRequestError("Column 'amount' must be non-negative.", error_code="INVALID_AMOUNT")

    if LABEL_COLUMN in cleaned.columns:
        labels = pd.to_numeric(cleaned[LABEL_COLUMN], errors="coerce")
        if labels.isna().any() or not labels.isin([0, 1]).all():
            raise BadRequestError(
                f"Optional column '{LABEL_COLUMN}' must contain only 0 or 1 values.",
                error_code="INVALID_LABEL",
            )
        cleaned[LABEL_COLUMN] = labels.astype(int)

    return cleaned


def validate_and_store_upload(
    filename: str | None,
    content: bytes,
    session_factory: sessionmaker[Session],
    max_upload_bytes: int | None = None,
) -> UploadSummaryResponse:
    """Validate uploaded CSV bytes and persist upload + transactions in PostgreSQL."""
    max_bytes = max_upload_bytes or api_config.get_max_upload_bytes()
    safe_name = Path(filename or "").name.strip()
    if not safe_name or not safe_name.lower().endswith(".csv"):
        raise BadRequestError("Only .csv files are accepted.", error_code="INVALID_FILE_EXTENSION")

    size_bytes = len(content)
    if size_bytes == 0:
        raise BadRequestError("Uploaded CSV file is empty.", error_code="EMPTY_FILE")
    if size_bytes > max_bytes:
        raise PayloadTooLargeError(
            f"Uploaded file ({size_bytes:,} bytes) exceeds maximum limit of {max_bytes:,} bytes.",
            error_code="FILE_TOO_LARGE",
        )

    try:
        df = pd.read_csv(io.BytesIO(content))
    except (UnicodeDecodeError, pd.errors.EmptyDataError, pd.errors.ParserError, ValueError) as exc:
        raise BadRequestError(f"Failed to parse CSV file: {exc}", error_code="INVALID_CSV") from exc

    cleaned = _validate_dataframe(df)
    ordered = cleaned.sort_values("step", kind="stable").reset_index(drop=True)

    upload_id = uuid.uuid4().hex
    tx_types = {str(k): int(v) for k, v in ordered["type"].value_counts().to_dict().items()}
    columns = [str(c) for c in ordered.columns]
    has_label = LABEL_COLUMN in ordered.columns
    step_min = int(ordered["step"].min())
    step_max = int(ordered["step"].max())
    total_amount = round(float(ordered["amount"].sum()), 2)

    with session_scope(session_factory) as db:
        upload = repository.create_upload_and_transactions(
            db,
            upload_id=upload_id,
            filename=safe_name,
            size_bytes=size_bytes,
            columns=columns,
            has_ground_truth_label=has_label,
            transaction_types=tx_types,
            step_min=step_min,
            step_max=step_max,
            total_amount=total_amount,
            ordered_df=ordered,
        )
        uploaded_at = _iso(upload.uploaded_at)

    return UploadSummaryResponse(
        upload_id=upload_id,
        filename=safe_name,
        size_bytes=size_bytes,
        row_count=int(len(ordered)),
        columns=columns,
        has_ground_truth_label=has_label,
        transaction_types=tx_types,
        step_range={"min_step": step_min, "max_step": step_max},
        total_amount=total_amount,
        uploaded_at=uploaded_at,
    )


def _transactions_to_dataframe(tx_models: list[TransactionModel]) -> pd.DataFrame:
    rows = [
        {
            "step": tx.step,
            "type": tx.type,
            "amount": tx.amount,
            "nameOrig": tx.name_orig,
            "oldbalanceOrg": tx.oldbalance_org,
            "newbalanceOrig": tx.newbalance_orig,
            "nameDest": tx.name_dest,
            "oldbalanceDest": tx.oldbalance_dest,
            "newbalanceDest": tx.newbalance_dest,
            **({"isFraud": tx.actual_fraud} if tx.actual_fraud is not None else {}),
        }
        for tx in tx_models
    ]
    return pd.DataFrame(rows)


def run_detection(
    session_factory: sessionmaker[Session],
    bundle: dict | None,
    upload_id: str | None = None,
) -> DetectResponse:
    """Score persisted transactions using the loaded ML models and strictly earlier DB history."""
    loaded_bundle = _require_bundle(bundle)

    with session_scope(session_factory) as db:
        upload = repository.get_upload(db, upload_id)
        if upload is None:
            if upload_id:
                raise NotFoundError(
                    f"Upload '{upload_id}' was not found.",
                    error_code="UPLOAD_NOT_FOUND",
                )
            raise NotFoundError(
                "No uploaded CSV found. Upload a CSV file via POST /api/upload first.",
                error_code="UPLOAD_NOT_FOUND",
            )

        tx_models = repository.get_upload_transactions(db, upload.upload_id)
        if not tx_models:
            raise NotFoundError(
                f"No transactions found for upload '{upload.upload_id}'.",
                error_code="UPLOAD_NOT_FOUND",
            )

        ordered_df = _transactions_to_dataframe(tx_models)
        prior_dest_counts = repository.get_prior_destination_counts(
            db, upload.upload_id, ordered_df
        )

        scored_df, features_df = score_transactions(
            ordered_df, loaded_bundle, prior_dest_counts=prior_dest_counts
        )
        scored_df["risk_category"] = [
            api_config.classify_risk(float(score)) for score in scored_df["risk_score"]
        ]
        thresholds_used = {k: float(v) for k, v in loaded_bundle["thresholds"].items()}

        detections = repository.save_detection_results(
            db,
            upload=upload,
            tx_models=tx_models,
            scored_df=scored_df,
            features_df=features_df,
            thresholds_used=thresholds_used,
            engineered_fields=ENGINEERED_CONTEXT_FIELDS,
            int_context_fields=INT_CONTEXT_FIELDS,
        )

        predictions = [_models_to_prediction(tx, det) for tx, det in zip(tx_models, detections)]
        suspicious_count = sum(1 for p in predictions if p.predicted_fraud)
        high_risk_count = sum(1 for p in predictions if p.risk_category == "High")
        resolved_upload_id = upload.upload_id

    return DetectResponse(
        upload_id=resolved_upload_id,
        total_transactions=len(predictions),
        suspicious_transactions=suspicious_count,
        high_risk_transactions=high_risk_count,
        thresholds_used=thresholds_used,
        transactions=predictions,
    )


def _require_detected_upload(db: Session, upload_id: str | None = None) -> UploadModel:
    upload = repository.get_latest_detected_upload(db, upload_id)
    if upload is None:
        if upload_id:
            raise NotFoundError(
                f"No detection results found for upload_id '{upload_id}'. Run POST /api/detect first.",
                error_code="DETECTION_NOT_FOUND",
            )
        raise NotFoundError(
            "No detection results available yet. Upload a CSV via POST /api/upload and run POST /api/detect.",
            error_code="DETECTION_NOT_FOUND",
        )
    return upload


def list_transactions(
    session_factory: sessionmaker[Session],
    upload_id: str | None = None,
    risk_category: RiskCategory | None = None,
    predicted_fraud: bool | None = None,
    tx_type: str | None = None,
    search: str | None = None,
    page: int = 1,
    page_size: int = 50,
    sort_by: str = "fraud_risk_score",
    order: str = "desc",
) -> PaginatedTransactionsResponse:
    """Return paginated, filtered, searched, and sorted transaction predictions from PostgreSQL."""
    valid_sorts = {"fraud_risk_score", "amount", "step", "transaction_id"}
    if sort_by not in valid_sorts:
        raise BadRequestError(
            f"Unsupported sort_by '{sort_by}'. Choose one of {sorted(valid_sorts)}.",
            error_code="INVALID_SORT_FIELD",
        )

    with session_scope(session_factory) as db:
        upload = _require_detected_upload(db, upload_id)
        total, total_pages, rows = repository.query_transactions(
            db,
            upload_id=upload.upload_id,
            risk_category=risk_category,
            predicted_fraud=predicted_fraud,
            tx_type=tx_type,
            search=search,
            page=page,
            page_size=page_size,
            sort_by=sort_by,
            order=order,
        )
        items = [_models_to_prediction(tx, det) for tx, det in rows]
        resolved_upload_id = upload.upload_id

    return PaginatedTransactionsResponse(
        upload_id=resolved_upload_id,
        page=page,
        page_size=page_size,
        total=total,
        total_pages=total_pages,
        items=items,
    )


def get_transaction_detail(
    session_factory: sessionmaker[Session],
    transaction_id: int,
    upload_id: str | None = None,
) -> TransactionDetailResponse:
    """Return complete transaction record, model scores, and engineered context."""
    with session_scope(session_factory) as db:
        _require_detected_upload(db, upload_id)
        found = repository.get_transaction_with_detection(db, transaction_id, upload_id=upload_id)
        if found is None:
            raise NotFoundError(
                f"Transaction '{transaction_id}' was not found.",
                error_code="TRANSACTION_NOT_FOUND",
            )
        tx, det = found
        base = _models_to_prediction(tx, det)
        context = dict(det.engineered_context_json)

    return TransactionDetailResponse(**base.model_dump(), engineered_context=context)


def _compute_shap_from_detection(
    bundle: dict,
    transaction_id: int,
    det: DetectionResultModel,
    top_k: int = 5,
) -> tuple[float, list[dict], dict[str, float]]:
    x_single = pd.DataFrame([det.features_json], columns=FEATURE_COLUMNS, index=[transaction_id])
    contribs_df, bias = shap_contributions(bundle, x_single, return_bias=True)
    contrib_row = contribs_df.loc[transaction_id]
    feat_row = x_single.loc[transaction_id]
    factors = top_factors(contrib_row, feat_row, k=top_k)
    all_contribs = {str(col): round(float(contrib_row[col]), 6) for col in contribs_df.columns}
    return float(bias[0]), factors, all_contribs


def explain_transaction(
    session_factory: sessionmaker[Session],
    bundle: dict | None,
    transaction_id: int,
    top_k: int = 5,
    upload_id: str | None = None,
) -> TransactionExplanationResponse:
    """Compute XGBoost TreeSHAP explanation for one transaction and persist SHAP metadata."""
    loaded_bundle = _require_bundle(bundle)

    with session_scope(session_factory) as db:
        _require_detected_upload(db, upload_id)
        found = repository.get_transaction_with_detection(db, transaction_id, upload_id=upload_id)
        if found is None:
            raise NotFoundError(
                f"Transaction '{transaction_id}' was not found.",
                error_code="TRANSACTION_NOT_FOUND",
            )
        tx, det = found
        base_value, factors, all_contribs = _compute_shap_from_detection(
            loaded_bundle, transaction_id, det, top_k=top_k
        )
        rounded_base = round(base_value, 6)
        repository.upsert_shap_explanation(
            db,
            transaction_id=tx.transaction_id,
            upload_id=tx.upload_id,
            base_value=rounded_base,
            scope_note=SHAP_SCOPE_NOTE,
            top_factors=factors,
            all_contributions=all_contribs,
        )
        resolved_upload_id = tx.upload_id

    return TransactionExplanationResponse(
        transaction_id=transaction_id,
        upload_id=resolved_upload_id,
        base_value=rounded_base,
        scope_note=SHAP_SCOPE_NOTE,
        top_factors=[ShapFactor(**f) for f in factors],
        all_contributions=all_contribs,
    )


def _build_single_case(
    tx: TransactionModel,
    det: DetectionResultModel,
    factors: list[dict],
) -> dict:
    """Build a single-transaction case dict (never including labels or bulk rows)."""
    tx_dict = {
        "step": int(tx.step),
        "type": str(tx.type),
        "amount": float(tx.amount),
        "nameOrig": str(tx.name_orig),
        "nameDest": str(tx.name_dest),
        "oldbalanceOrg": float(tx.oldbalance_org),
        "newbalanceOrig": float(tx.newbalance_orig),
        "oldbalanceDest": float(tx.oldbalance_dest),
        "newbalanceDest": float(tx.newbalance_dest),
        "hour_of_day": int(det.engineered_context_json["hour_of_day"]),
    }
    # Keep field order consistent with src.explain.TX_FIELDS
    ordered_tx = {f: tx_dict[f] for f in TX_FIELDS}
    ordered_tx["hour_of_day"] = tx_dict["hour_of_day"]

    return {
        "row_id": int(tx.transaction_id),
        "transaction": ordered_tx,
        "scores": {
            "risk_score": round(float(det.fraud_risk_score), 4),
            "xgb_prob": round(float(det.xgb_prob), 4),
            "rf_prob": round(float(det.rf_prob), 4),
            "anomaly_score": round(float(det.anomaly_score), 4),
            "flagged": int(1 if det.predicted_fraud else 0),
        },
        "top_factors": factors,
    }


def investigate_transaction(
    session_factory: sessionmaker[Session],
    bundle: dict | None,
    transaction_id: int,
    backend: str | None = None,
    model: str | None = None,
    top_k: int = 5,
    upload_id: str | None = None,
    client_factory: Callable[[str, str | None], BaseClient] | None = None,
) -> InvestigationResponse:
    """Send ONLY one transaction case to Gemini (with template fallback) and persist report."""
    loaded_bundle = _require_bundle(bundle)

    with session_scope(session_factory) as db:
        _require_detected_upload(db, upload_id)
        found = repository.get_transaction_with_detection(db, transaction_id, upload_id=upload_id)
        if found is None:
            raise NotFoundError(
                f"Transaction '{transaction_id}' was not found.",
                error_code="TRANSACTION_NOT_FOUND",
            )
        tx, det = found
        base_value, factors, all_contribs = _compute_shap_from_detection(
            loaded_bundle, transaction_id, det, top_k=top_k
        )
        case = _build_single_case(tx, det, factors)
        resolved_upload_id = tx.upload_id

    requested = backend or api_config.DEFAULT_INVESTIGATION_BACKEND
    factory = client_factory or (lambda b, m: get_client(b, model=m))

    fallback_used = False
    fallback_reason: str | None = None
    backend_used = requested

    try:
        client = factory(requested, model)
    except LLMError as exc:
        fallback_used = True
        fallback_reason = f"{type(exc).__name__}: {exc}"
        backend_used = "template"
        client = TemplateClient()

    explainer = ResilientExplainer(client)
    summary, note = explainer.explain(case)
    if note:
        fallback_used = True
        fallback_reason = note
        backend_used = "template"

    warnings = check_grounding(summary, case)

    with session_scope(session_factory) as db:
        repository.save_investigation_report(
            db,
            transaction_id=transaction_id,
            upload_id=resolved_upload_id,
            base_value=round(base_value, 6),
            scope_note=SHAP_SCOPE_NOTE,
            top_factors=factors,
            all_contributions=all_contribs,
            backend_requested=requested,
            backend_used=backend_used,
            fallback_used=fallback_used,
            fallback_reason=fallback_reason,
            summary=summary,
            grounding_warnings=warnings,
            case_sent_to_llm=case,
        )

    return InvestigationResponse(
        transaction_id=transaction_id,
        upload_id=resolved_upload_id,
        backend_requested=requested,
        backend_used=backend_used,
        fallback_used=fallback_used,
        fallback_reason=fallback_reason,
        summary=summary,
        grounding_warnings=warnings,
        case_sent_to_llm=case,
    )


def get_saved_investigation(
    session_factory: sessionmaker[Session],
    transaction_id: int,
    upload_id: str | None = None,
) -> InvestigationResponse:
    """Retrieve a previously persisted investigation report from PostgreSQL."""
    with session_scope(session_factory) as db:
        _require_detected_upload(db, upload_id)
        found = repository.get_transaction_with_detection(db, transaction_id, upload_id=upload_id)
        if found is None:
            raise NotFoundError(
                f"Transaction '{transaction_id}' was not found.",
                error_code="TRANSACTION_NOT_FOUND",
            )
        report = repository.get_investigation_report(db, transaction_id, upload_id=upload_id)
        if report is None or report.investigation_summary is None:
            raise NotFoundError(
                f"No investigation report has been generated yet for transaction '{transaction_id}'.",
                error_code="INVESTIGATION_NOT_FOUND",
            )
        return InvestigationResponse(
            transaction_id=int(report.transaction_id),
            upload_id=str(report.upload_id),
            backend_requested=str(report.backend_requested or "template"),
            backend_used=str(report.backend_used or "template"),
            fallback_used=bool(report.fallback_used),
            fallback_reason=report.fallback_reason,
            summary=str(report.investigation_summary),
            grounding_warnings=list(report.grounding_warnings_json or []),
            case_sent_to_llm=dict(report.case_sent_to_llm_json or {}),
        )


def get_dashboard_summary(
    session_factory: sessionmaker[Session],
    upload_id: str | None = None,
) -> DashboardSummaryResponse:
    """Compute aggregate fraud detection and risk distribution metrics via SQL queries."""
    with session_scope(session_factory) as db:
        upload = _require_detected_upload(db, upload_id)
        agg = repository.get_dashboard_aggregates(db, upload.upload_id)
        resolved_upload_id = upload.upload_id

    total = agg["total"]
    suspicious = agg["suspicious"]
    high_risk = agg["high_risk"]
    pct = round((suspicious / total) * 100.0, 2) if total > 0 else 0.0
    avg_score = round(agg["avg_score"], 4) if total > 0 else 0.0

    distribution: dict[RiskCategory, RiskBucketSummary] = {}
    for category in ("Low", "Medium", "High"):
        count = agg["counts"][category]
        cat_pct = round((count / total) * 100.0, 2) if total > 0 else 0.0
        distribution[category] = RiskBucketSummary(count=count, percentage=cat_pct)

    return DashboardSummaryResponse(
        upload_id=resolved_upload_id,
        total_transactions=total,
        suspicious_transactions=suspicious,
        high_risk_transactions=high_risk,
        fraud_detection_percentage=pct,
        average_fraud_risk_score=avg_score,
        risk_distribution=distribution,
    )


def _upload_to_item(u: UploadModel) -> UploadListItem:
    return UploadListItem(
        upload_id=u.upload_id,
        filename=u.filename,
        size_bytes=int(u.size_bytes),
        row_count=int(u.row_count),
        columns=list(u.columns_json),
        has_ground_truth_label=bool(u.has_ground_truth_label),
        transaction_types={str(k): int(v) for k, v in u.transaction_types_json.items()},
        step_range={"min_step": int(u.step_min), "max_step": int(u.step_max)},
        total_amount=float(u.total_amount),
        uploaded_at=_iso(u.uploaded_at),
        detection_status=str(u.detection_status),
        detected_at=_iso(u.detected_at) if u.detected_at else None,
    )


def list_uploads(session_factory: sessionmaker[Session], limit: int = 50) -> list[UploadListItem]:
    with session_scope(session_factory) as db:
        uploads = repository.list_uploads(db, limit=limit)
        return [_upload_to_item(u) for u in uploads]


def get_dashboard_analytics(
    session_factory: sessionmaker[Session],
    upload_id: str | None = None,
) -> DashboardAnalyticsResponse:
    with session_scope(session_factory) as db:
        upload = _require_detected_upload(db, upload_id)
        analytics = repository.get_dashboard_analytics(db, upload.upload_id)
        upload_item = _upload_to_item(upload)

    return DashboardAnalyticsResponse(
        upload=upload_item,
        step_volume=[StepVolumePoint(**pt) for pt in analytics["step_volume"]],
        score_distribution=[ScoreBinPoint(**b) for b in analytics["score_distribution"]],
    )


def list_reports(
    session_factory: sessionmaker[Session],
    *,
    upload_id: str | None = None,
    risk_category: RiskCategory | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    page: int = 1,
    page_size: int = 50,
) -> ReportsListResponse:
    parsed_from: datetime | None = None
    parsed_to: datetime | None = None
    try:
        if date_from:
            parsed_from = datetime.fromisoformat(date_from)
            if parsed_from.tzinfo is None:
                parsed_from = parsed_from.replace(tzinfo=timezone.utc)
        if date_to:
            # Include full end day if YYYY-MM-DD was provided
            if len(date_to.strip()) == 10:
                parsed_to = datetime.fromisoformat(date_to.strip() + "T23:59:59+00:00")
            else:
                parsed_to = datetime.fromisoformat(date_to)
                if parsed_to.tzinfo is None:
                    parsed_to = parsed_to.replace(tzinfo=timezone.utc)
    except ValueError as exc:
        raise BadRequestError(f"Invalid date filter: {exc}", error_code="INVALID_DATE_FILTER") from exc

    with session_scope(session_factory) as db:
        total, total_pages, rows = repository.query_reports(
            db,
            upload_id=upload_id,
            risk_category=risk_category,
            date_from=parsed_from,
            date_to=parsed_to,
            page=page,
            page_size=page_size,
        )
        items = [
            ReportListItem(
                id=int(rep.id),
                transaction_id=int(tx.transaction_id),
                upload_id=str(rep.upload_id),
                step=int(tx.step),
                type=str(tx.type),
                amount=round(float(tx.amount), 2),
                nameOrig=str(tx.name_orig),
                nameDest=str(tx.name_dest),
                fraud_risk_score=round(float(det.fraud_risk_score), 6),
                risk_category=str(det.risk_category),
                predicted_fraud=bool(det.predicted_fraud),
                backend_requested=rep.backend_requested,
                backend_used=rep.backend_used,
                fallback_used=bool(rep.fallback_used),
                fallback_reason=rep.fallback_reason,
                summary=str(rep.investigation_summary or ""),
                grounding_warnings=list(rep.grounding_warnings_json or []),
                top_factors=[ShapFactor(**f) for f in (rep.shap_top_factors_json or [])],
                scope_note=str(rep.shap_scope_note),
                created_at=_iso(rep.created_at),
                updated_at=_iso(rep.updated_at),
            )
            for rep, tx, det in rows
        ]

    return ReportsListResponse(
        total=total,
        page=page,
        page_size=page_size,
        total_pages=total_pages,
        items=items,
    )
