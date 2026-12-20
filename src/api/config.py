"""Configuration for the FraudShield AI FastAPI backend."""
import os
import tempfile
from pathlib import Path
from typing import Literal

from .. import config as ml_config

API_TITLE = "FraudShield AI API"
API_VERSION = "0.1.0"
API_DESCRIPTION = (
    "Post-transaction financial fraud detection, XGBoost TreeSHAP explainability, "
    "and grounded LLM investigation API built on FraudShield AI's classical ML ensemble."
)


def _int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return int(raw)


def _float_env(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return float(raw)


def get_cors_origins() -> list[str]:
    """Return allowed CORS origins from env or sensible local React dev defaults."""
    raw = os.getenv("FRAUDSHIELD_CORS_ORIGINS", "")
    if raw.strip():
        return [origin.strip() for origin in raw.split(",") if origin.strip()]
    return [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ]


def get_max_upload_bytes() -> int:
    mb = max(1, _int_env("FRAUDSHIELD_MAX_UPLOAD_MB", 50))
    return mb * 1024 * 1024


def get_upload_dir() -> Path:
    custom = os.getenv("FRAUDSHIELD_UPLOAD_DIR", "").strip()
    if custom:
        return Path(custom)
    return Path(tempfile.gettempdir()) / "fraudshield_uploads"


def get_model_path() -> Path:
    custom = os.getenv("FRAUDSHIELD_MODEL_PATH", "").strip()
    if custom:
        return Path(custom)
    return ml_config.MODEL_DIR / "fraud_models.joblib"


def get_database_url(fallback_dir: Path | None = None) -> str:
    """Return the configured DATABASE_URL, or a local fallback path for isolated tests."""
    raw = os.getenv("DATABASE_URL", "").strip()
    if raw:
        return raw
    base = Path(fallback_dir) if fallback_dir else get_upload_dir()
    base.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{(base / 'fraudshield.db').as_posix()}"


RISK_MEDIUM_THRESHOLD = _float_env("FRAUDSHIELD_MEDIUM_THRESHOLD", 0.30)
RISK_HIGH_THRESHOLD = _float_env("FRAUDSHIELD_HIGH_THRESHOLD", 0.70)
DEFAULT_INVESTIGATION_BACKEND = os.getenv("FRAUDSHIELD_LLM_BACKEND", "gemini")


def classify_risk(
    fraud_risk_score: float,
    medium_threshold: float = RISK_MEDIUM_THRESHOLD,
    high_threshold: float = RISK_HIGH_THRESHOLD,
) -> Literal["Low", "Medium", "High"]:
    """Map a Fraud Risk Score in [0, 1] to Low, Medium, or High risk."""
    if fraud_risk_score >= high_threshold:
        return "High"
    if fraud_risk_score >= medium_threshold:
        return "Medium"
    return "Low"
