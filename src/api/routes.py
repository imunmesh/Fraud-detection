"""FastAPI route definitions for FraudShield AI."""
from typing import Literal

from fastapi import APIRouter, Body, File, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool

from . import config as api_config
from . import repository, service
from .db import check_db_health, is_postgres_url, session_scope
from .schemas import (
    DashboardAnalyticsResponse,
    DashboardSummaryResponse,
    DetectRequest,
    DetectResponse,
    ErrorResponse,
    HealthResponse,
    InvestigateRequest,
    InvestigationResponse,
    PaginatedTransactionsResponse,
    ReportsListResponse,
    RiskCategory,
    TransactionDetailResponse,
    TransactionExplanationResponse,
    UploadListItem,
    UploadSummaryResponse,
)

router = APIRouter()


@router.get("/", include_in_schema=False)
async def root() -> dict[str, str]:
    return {
        "service": api_config.API_TITLE,
        "version": api_config.API_VERSION,
        "docs": "/docs",
        "redoc": "/redoc",
        "health": "/health",
    }


COMMON_ERROR_RESPONSES = {
    400: {"model": ErrorResponse, "description": "Invalid input or CSV validation error"},
    404: {"model": ErrorResponse, "description": "Upload, detection session, or transaction not found"},
    503: {"model": ErrorResponse, "description": "Trained model bundle not loaded"},
}


@router.get(
    "/health",
    response_model=HealthResponse,
    tags=["Health"],
    summary="Check API, database, and model load status",
)
async def health_check(request: Request) -> HealthResponse:
    bundle = getattr(request.app.state, "model_bundle", None)
    model_path = str(getattr(request.app.state, "model_path", api_config.get_model_path()))
    load_error = getattr(request.app.state, "model_load_error", None)
    engine = request.app.state.db_engine
    session_factory = request.app.state.db_session_factory
    db_url = getattr(request.app.state, "database_url", "")

    def _db_status():
        connected = check_db_health(engine)
        active_id = None
        det_ready = False
        if connected:
            with session_scope(session_factory) as db:
                latest_up = repository.get_upload(db)
                latest_det = repository.get_latest_detected_upload(db)
                active_id = latest_up.upload_id if latest_up else None
                det_ready = latest_det is not None
        return connected, active_id, det_ready

    db_connected, active_upload_id, detection_ready = await run_in_threadpool(_db_status)

    models_loaded = bundle is not None
    loaded_models = ["xgb", "rf", "iso", "ensemble"] if models_loaded else []
    thresholds = (
        {k: float(v) for k, v in bundle["thresholds"].items()}
        if models_loaded and "thresholds" in bundle
        else None
    )
    backend_label = "postgresql" if is_postgres_url(db_url) else "sqlite"

    return HealthResponse(
        status="ok" if (models_loaded and db_connected) else "degraded",
        models_loaded=models_loaded,
        model_path=model_path,
        loaded_models=loaded_models,
        thresholds=thresholds,
        risk_thresholds={
            "medium": api_config.RISK_MEDIUM_THRESHOLD,
            "high": api_config.RISK_HIGH_THRESHOLD,
        },
        active_upload_id=active_upload_id,
        detection_ready=detection_ready,
        database_connected=db_connected,
        database_backend=backend_label,
        model_metadata=bundle.get("metadata") if models_loaded else None,
        detail=load_error,
    )


@router.post(
    "/api/upload",
    response_model=UploadSummaryResponse,
    tags=["Detection"],
    summary="Upload, validate, and persist a transaction CSV file",
    responses={
        400: {"model": ErrorResponse, "description": "Invalid CSV extension, schema, or values"},
        413: {"model": ErrorResponse, "description": "Uploaded file exceeds size limit"},
    },
)
async def upload_csv(request: Request, file: UploadFile = File(...)) -> UploadSummaryResponse:
    max_bytes = getattr(request.app.state, "max_upload_bytes", api_config.get_max_upload_bytes())
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await file.read(1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            await file.close()
            raise service.PayloadTooLargeError(
                f"Uploaded file exceeds maximum limit of {max_bytes:,} bytes.",
                error_code="FILE_TOO_LARGE",
            )
        chunks.append(chunk)
    await file.close()

    content = b"".join(chunks)
    return await run_in_threadpool(
        service.validate_and_store_upload,
        file.filename,
        content,
        request.app.state.db_session_factory,
        max_bytes,
    )


@router.post(
    "/api/detect",
    response_model=DetectResponse,
    tags=["Detection"],
    summary="Score persisted transactions with the FraudShield ML ensemble",
    responses=COMMON_ERROR_RESPONSES,
)
async def detect_fraud(
    request: Request,
    payload: DetectRequest | None = Body(default=None),
) -> DetectResponse:
    upload_id = payload.upload_id if payload else None
    return await run_in_threadpool(
        service.run_detection,
        request.app.state.db_session_factory,
        request.app.state.model_bundle,
        upload_id,
    )


@router.get(
    "/api/transactions",
    response_model=PaginatedTransactionsResponse,
    tags=["Transactions"],
    summary="List paginated, filtered, and searched transaction predictions",
    responses=COMMON_ERROR_RESPONSES,
)
async def get_transactions(
    request: Request,
    upload_id: str | None = Query(default=None, description="Optional upload_id (defaults to latest)."),
    risk_category: RiskCategory | None = Query(default=None, description="Filter by Low, Medium, or High."),
    predicted_fraud: bool | None = Query(default=None, description="Filter by predicted fraud status."),
    tx_type: str | None = Query(default=None, description="Optional exact transaction type filter."),
    search: str | None = Query(default=None, description="Search by account ID, type, or transaction_id."),
    page: int = Query(default=1, ge=1, description="1-based page number."),
    page_size: int = Query(default=50, ge=1, le=200, description="Items per page."),
    sort_by: Literal["fraud_risk_score", "amount", "step", "transaction_id"] = Query(
        default="fraud_risk_score"
    ),
    order: Literal["asc", "desc"] = Query(default="desc"),
) -> PaginatedTransactionsResponse:
    return await run_in_threadpool(
        service.list_transactions,
        request.app.state.db_session_factory,
        upload_id,
        risk_category,
        predicted_fraud,
        tx_type,
        search,
        page,
        page_size,
        sort_by,
        order,
    )


@router.get(
    "/api/transactions/{transaction_id}",
    response_model=TransactionDetailResponse,
    tags=["Transactions"],
    summary="Get complete details and model scores for one transaction",
    responses=COMMON_ERROR_RESPONSES,
)
async def get_transaction(
    request: Request,
    transaction_id: int,
    upload_id: str | None = Query(default=None, description="Optional upload_id (defaults to latest)."),
) -> TransactionDetailResponse:
    return await run_in_threadpool(
        service.get_transaction_detail,
        request.app.state.db_session_factory,
        transaction_id,
        upload_id,
    )


@router.get(
    "/api/transactions/{transaction_id}/explanation",
    response_model=TransactionExplanationResponse,
    tags=["Explainability"],
    summary="Get XGBoost TreeSHAP explanation for one transaction",
    responses=COMMON_ERROR_RESPONSES,
)
async def get_transaction_explanation(
    request: Request,
    transaction_id: int,
    top_k: int = Query(default=5, ge=1, le=20, description="Number of top SHAP factors to return."),
    upload_id: str | None = Query(default=None, description="Optional upload_id (defaults to latest)."),
) -> TransactionExplanationResponse:
    return await run_in_threadpool(
        service.explain_transaction,
        request.app.state.db_session_factory,
        request.app.state.model_bundle,
        transaction_id,
        top_k,
        upload_id,
    )


@router.post(
    "/api/transactions/{transaction_id}/investigate",
    response_model=InvestigationResponse,
    tags=["Investigation"],
    summary="Generate and persist an AI investigation summary for a single transaction",
    responses=COMMON_ERROR_RESPONSES,
)
async def investigate_transaction(
    request: Request,
    transaction_id: int,
    payload: InvestigateRequest | None = Body(default=None),
    upload_id: str | None = Query(default=None, description="Optional upload_id (defaults to latest)."),
) -> InvestigationResponse:
    req = payload or InvestigateRequest()
    client_factory = getattr(request.app.state, "llm_client_factory", None)
    return await run_in_threadpool(
        service.investigate_transaction,
        request.app.state.db_session_factory,
        request.app.state.model_bundle,
        transaction_id,
        req.backend,
        req.model,
        req.top_k,
        upload_id,
        client_factory,
    )


@router.get(
    "/api/transactions/{transaction_id}/investigation",
    response_model=InvestigationResponse,
    tags=["Investigation"],
    summary="Retrieve a persisted AI investigation report for a transaction",
    responses=COMMON_ERROR_RESPONSES,
)
async def get_saved_investigation(
    request: Request,
    transaction_id: int,
    upload_id: str | None = Query(default=None, description="Optional upload_id (defaults to latest)."),
) -> InvestigationResponse:
    return await run_in_threadpool(
        service.get_saved_investigation,
        request.app.state.db_session_factory,
        transaction_id,
        upload_id,
    )


@router.get(
    "/api/dashboard/summary",
    response_model=DashboardSummaryResponse,
    tags=["Dashboard"],
    summary="Get aggregate detection KPIs and risk distribution from PostgreSQL",
    responses=COMMON_ERROR_RESPONSES,
)
async def dashboard_summary(
    request: Request,
    upload_id: str | None = Query(default=None, description="Optional upload_id (defaults to latest)."),
) -> DashboardSummaryResponse:
    return await run_in_threadpool(
        service.get_dashboard_summary,
        request.app.state.db_session_factory,
        upload_id,
    )


@router.get(
    "/api/dashboard/analytics",
    response_model=DashboardAnalyticsResponse,
    tags=["Dashboard"],
    summary="Get step-level volume and Fraud Risk Score histogram from PostgreSQL",
    responses=COMMON_ERROR_RESPONSES,
)
async def dashboard_analytics(
    request: Request,
    upload_id: str | None = Query(default=None, description="Optional upload_id (defaults to latest)."),
) -> DashboardAnalyticsResponse:
    return await run_in_threadpool(
        service.get_dashboard_analytics,
        request.app.state.db_session_factory,
        upload_id,
    )


@router.get(
    "/api/uploads",
    response_model=list[UploadListItem],
    tags=["Detection"],
    summary="List persisted CSV upload batches",
)
async def get_uploads(
    request: Request,
    limit: int = Query(default=50, ge=1, le=200),
) -> list[UploadListItem]:
    return await run_in_threadpool(
        service.list_uploads,
        request.app.state.db_session_factory,
        limit,
    )


@router.get(
    "/api/reports",
    response_model=ReportsListResponse,
    tags=["Investigation"],
    summary="List persisted AI investigation reports with date and risk filtering",
    responses=COMMON_ERROR_RESPONSES,
)
async def get_reports(
    request: Request,
    upload_id: str | None = Query(default=None),
    risk_category: RiskCategory | None = Query(default=None),
    date_from: str | None = Query(default=None, description="ISO date/datetime lower bound (e.g. 2026-12-20)."),
    date_to: str | None = Query(default=None, description="ISO date/datetime upper bound (e.g. 2026-12-20)."),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=50, ge=1, le=200),
) -> ReportsListResponse:
    return await run_in_threadpool(
        service.list_reports,
        request.app.state.db_session_factory,
        upload_id=upload_id,
        risk_category=risk_category,
        date_from=date_from,
        date_to=date_to,
        page=page,
        page_size=page_size,
    )
