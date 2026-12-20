"""FastAPI application factory for FraudShield AI."""
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from ..predict import load_bundle
from . import config as api_config
from .db import create_db_engine, create_session_factory, init_db
from .exceptions import APIError
from .routes import router

OPENAPI_TAGS = [
    {"name": "Health", "description": "Service readiness, database status, and model artifact status."},
    {"name": "Detection", "description": "CSV upload validation, persistence, and ensemble scoring."},
    {"name": "Transactions", "description": "Database-backed pagination, filtering, search, and detail lookup."},
    {"name": "Explainability", "description": "Per-transaction XGBoost TreeSHAP feature attributions."},
    {"name": "Investigation", "description": "Grounded single-case AI investigation reports persisted to DB."},
    {"name": "Dashboard", "description": "Aggregate fraud KPIs and risk category distributions."},
]


def create_app(
    model_path: Path | None = None,
    model_bundle: dict | None = None,
    upload_dir: Path | None = None,
    max_upload_bytes: int | None = None,
    llm_client_factory=None,
    database_url: str | None = None,
) -> FastAPI:
    """Create and configure the FraudShield AI FastAPI application.

    Loads the saved model artifact once during startup lifespan (never retraining)
    and initializes database connectivity without overwriting existing rows.
    """
    resolved_model_path = Path(model_path) if model_path else api_config.get_model_path()
    resolved_upload_dir = Path(upload_dir) if upload_dir else api_config.get_upload_dir()
    resolved_max_bytes = max_upload_bytes or api_config.get_max_upload_bytes()
    resolved_db_url = database_url or api_config.get_database_url(fallback_dir=resolved_upload_dir)

    engine = create_db_engine(resolved_db_url)
    session_factory = create_session_factory(engine)

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        init_db(application.state.db_engine)
        if application.state.model_bundle is None and not application.state.skip_autoload:
            if resolved_model_path.exists():
                try:
                    application.state.model_bundle = load_bundle(resolved_model_path)
                    application.state.model_load_error = None
                except Exception as exc:
                    application.state.model_bundle = None
                    application.state.model_load_error = (
                        f"Failed to load model artifact '{resolved_model_path}': {exc}"
                    )
            else:
                application.state.model_load_error = (
                    f"Model artifact not found at '{resolved_model_path}'. "
                    "Train models first with `python -m src.train`."
                )
        yield
        application.state.db_engine.dispose()

    application = FastAPI(
        title=api_config.API_TITLE,
        version=api_config.API_VERSION,
        description=api_config.API_DESCRIPTION,
        openapi_tags=OPENAPI_TAGS,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )

    application.state.model_path = resolved_model_path
    application.state.model_bundle = model_bundle
    application.state.skip_autoload = model_bundle is not None
    application.state.model_load_error = None
    application.state.max_upload_bytes = resolved_max_bytes
    application.state.database_url = resolved_db_url
    application.state.db_engine = engine
    application.state.db_session_factory = session_factory
    application.state.llm_client_factory = llm_client_factory

    application.add_middleware(
        CORSMiddleware,
        allow_origins=api_config.get_cors_origins(),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.exception_handler(APIError)
    async def handle_api_error(_request: Request, exc: APIError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.detail, "error_code": exc.error_code},
        )

    @application.exception_handler(Exception)
    async def handle_unexpected_error(_request: Request, _exc: Exception) -> JSONResponse:
        return JSONResponse(
            status_code=500,
            content={
                "detail": "An unexpected internal error occurred.",
                "error_code": "INTERNAL_SERVER_ERROR",
            },
        )

    application.include_router(router)
    return application


app = create_app()
