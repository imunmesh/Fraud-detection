"""Pydantic request and response schemas for the FraudShield AI API."""
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

RiskCategory = Literal["Low", "Medium", "High"]
LLMBackend = Literal["gemini", "template", "anthropic", "openai"]


class ErrorResponse(BaseModel):
    detail: str = Field(..., description="Human-readable error description.")
    error_code: str | None = Field(default=None, description="Machine-readable error identifier.")


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"] = Field(
        ..., description="'ok' when trained models are loaded, 'degraded' if model artifact is missing."
    )
    models_loaded: bool
    model_path: str
    loaded_models: list[str] = Field(default_factory=list)
    thresholds: dict[str, float] | None = Field(
        default=None, description="Validation-tuned classification thresholds from the loaded model bundle."
    )
    risk_thresholds: dict[str, float] = Field(
        ..., description="Thresholds mapping Fraud Risk Score into Low, Medium, and High categories."
    )
    active_upload_id: str | None = None
    detection_ready: bool
    database_connected: bool = False
    database_backend: str | None = None
    model_metadata: dict[str, Any] | None = Field(
        default=None,
        description="Optional provenance metadata stored in the loaded model artifact.",
    )
    detail: str | None = None


class UploadSummaryResponse(BaseModel):
    upload_id: str
    filename: str
    size_bytes: int
    row_count: int
    columns: list[str]
    has_ground_truth_label: bool
    transaction_types: dict[str, int]
    step_range: dict[str, int]
    total_amount: float
    uploaded_at: str


class DetectRequest(BaseModel):
    upload_id: str | None = Field(
        default=None,
        description="Identifier returned by POST /api/upload. Uses the latest upload when omitted.",
    )


class TransactionPrediction(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "transaction_id": 0,
                "step": 1,
                "type": "TRANSFER",
                "amount": 181.0,
                "nameOrig": "C1231006815",
                "oldbalanceOrg": 181.0,
                "newbalanceOrig": 0.0,
                "nameDest": "C1666544295",
                "oldbalanceDest": 0.0,
                "newbalanceDest": 0.0,
                "xgb_prob": 0.9412,
                "rf_prob": 0.885,
                "anomaly_score": 0.712,
                "fraud_risk_score": 0.8928,
                "risk_category": "High",
                "predicted_fraud": True,
                "actual_fraud": None,
            }
        }
    )

    transaction_id: int
    step: int
    type: str
    amount: float
    nameOrig: str
    oldbalanceOrg: float
    newbalanceOrig: float
    nameDest: str
    oldbalanceDest: float
    newbalanceDest: float
    xgb_prob: float = Field(..., description="XGBoost predicted probability in [0, 1].")
    rf_prob: float = Field(..., description="Random Forest predicted probability in [0, 1].")
    anomaly_score: float = Field(
        ...,
        description="Unsupervised Isolation Forest anomaly score rescaled to [0, 1] (not a probability).",
    )
    fraud_risk_score: float = Field(
        ...,
        description="Weighted ensemble Fraud Risk Score in [0, 1] (ranking score, not a calibrated probability).",
    )
    risk_category: RiskCategory
    predicted_fraud: bool
    actual_fraud: int | None = Field(
        default=None,
        description="Optional ground-truth isFraud column from uploaded CSV if available.",
    )


class DetectResponse(BaseModel):
    upload_id: str
    total_transactions: int
    suspicious_transactions: int
    high_risk_transactions: int
    thresholds_used: dict[str, float]
    transactions: list[TransactionPrediction]


class PaginatedTransactionsResponse(BaseModel):
    upload_id: str
    page: int
    page_size: int
    total: int
    total_pages: int
    items: list[TransactionPrediction]


class TransactionDetailResponse(TransactionPrediction):
    engineered_context: dict[str, float | int] = Field(
        ..., description="Selected post-transaction engineered features for this transaction."
    )


class ShapFactor(BaseModel):
    feature: str
    meaning: str
    value: float
    shap: float
    pushes: Literal["toward fraud", "away from fraud"]


class TransactionExplanationResponse(BaseModel):
    transaction_id: int
    upload_id: str
    model_explained: Literal["xgboost"] = "xgboost"
    scale: Literal["log-odds"] = "log-odds"
    base_value: float
    scope_note: str = Field(
        ...,
        description="Clarifies that SHAP values explain the XGBoost model only, not the entire ensemble.",
    )
    top_factors: list[ShapFactor]
    all_contributions: dict[str, float]


class InvestigateRequest(BaseModel):
    backend: LLMBackend | None = Field(
        default=None,
        description="LLM backend to use ('gemini' by default, falling back to 'template' if unavailable).",
    )
    model: str | None = Field(default=None, description="Optional model name override for the backend.")
    top_k: int = Field(default=5, ge=1, le=20, description="Number of top XGBoost SHAP factors to include.")


class InvestigationResponse(BaseModel):
    transaction_id: int
    upload_id: str
    backend_requested: str
    backend_used: str
    fallback_used: bool
    fallback_reason: str | None = None
    summary: str
    grounding_warnings: list[str]
    case_sent_to_llm: dict[str, Any] = Field(
        ...,
        description="Exact single-transaction JSON payload sent to the explainer (never the full dataset or labels).",
    )


class RiskBucketSummary(BaseModel):
    count: int
    percentage: float


class DashboardSummaryResponse(BaseModel):
    upload_id: str
    total_transactions: int
    suspicious_transactions: int
    high_risk_transactions: int
    fraud_detection_percentage: float
    average_fraud_risk_score: float
    risk_distribution: dict[RiskCategory, RiskBucketSummary]


class UploadListItem(UploadSummaryResponse):
    detection_status: str
    detected_at: str | None = None


class StepVolumePoint(BaseModel):
    step: int
    total_count: int
    suspicious_count: int
    total_amount: float


class ScoreBinPoint(BaseModel):
    bucket: str
    min_score: float
    max_score: float
    count: int
    suspicious_count: int


class DashboardAnalyticsResponse(BaseModel):
    upload: UploadListItem
    step_volume: list[StepVolumePoint]
    score_distribution: list[ScoreBinPoint]


class ReportListItem(BaseModel):
    id: int
    transaction_id: int
    upload_id: str
    step: int
    type: str
    amount: float
    nameOrig: str
    nameDest: str
    fraud_risk_score: float
    risk_category: RiskCategory
    predicted_fraud: bool
    backend_requested: str | None = None
    backend_used: str | None = None
    fallback_used: bool
    fallback_reason: str | None = None
    summary: str
    grounding_warnings: list[str]
    top_factors: list[ShapFactor]
    scope_note: str
    created_at: str
    updated_at: str


class ReportsListResponse(BaseModel):
    total: int
    page: int
    page_size: int
    total_pages: int
    items: list[ReportListItem]
