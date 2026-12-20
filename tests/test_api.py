"""Integration and unit tests for the FraudShield AI FastAPI backend."""
import io

from fastapi.testclient import TestClient
import joblib
import pandas as pd
import pytest

from src.api.app import create_app
from src.features import FEATURE_COLUMNS, build_features
from src.llm import GeminiClient
from src.make_sample_data import make_sample
from src.models import IsolationScorer, ensemble_score, make_rf, make_xgb


@pytest.fixture(autouse=True)
def _clear_gemini_env(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)


@pytest.fixture(scope="module")
def saved_model_path(tmp_path_factory):
    """Train a tiny bundle once and persist it as a joblib artifact for API tests."""
    df = make_sample(2_000, fraud_rate=0.05)
    X = build_features(df)
    y = df["isFraud"]
    pos_weight = float((y == 0).sum() / max((y == 1).sum(), 1))

    xgb = make_xgb(pos_weight).fit(X, y)
    rf = make_rf().fit(X, y)
    iso = IsolationScorer().fit(X)
    ens = ensemble_score(xgb.predict_proba(X)[:, 1], rf.predict_proba(X)[:, 1], iso.score(X))
    thr = float(pd.Series(ens).quantile(0.9))

    artifact_dir = tmp_path_factory.mktemp("models")
    model_file = artifact_dir / "fraud_models.joblib"
    joblib.dump(
        {
            "xgb": xgb,
            "rf": rf,
            "iso": iso,
            "features": FEATURE_COLUMNS,
            "thresholds": {"xgb": 0.5, "rf": 0.5, "iso": 0.5, "ensemble": thr},
        },
        model_file,
    )
    return model_file


@pytest.fixture()
def sample_csv_bytes():
    df = make_sample(120, fraud_rate=0.08).drop(columns=["isFraud", "isFlaggedFraud"])
    return df.to_csv(index=False).encode("utf-8")


@pytest.fixture()
def api_client(saved_model_path, tmp_path):
    app = create_app(
        model_path=saved_model_path,
        upload_dir=tmp_path / "uploads",
        max_upload_bytes=5 * 1024 * 1024,
    )
    with TestClient(app) as client:
        yield client


def _upload_and_detect(client: TestClient, csv_bytes: bytes):
    up = client.post(
        "/api/upload",
        files={"file": ("transactions.csv", io.BytesIO(csv_bytes), "text/csv")},
    )
    assert up.status_code == 200, up.text
    upload_id = up.json()["upload_id"]
    det = client.post("/api/detect", json={"upload_id": upload_id})
    assert det.status_code == 200, det.text
    return up.json(), det.json()


# --- Health & startup -------------------------------------------------------
def test_health_reports_loaded_models(api_client):
    resp = api_client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["models_loaded"] is True
    assert body["loaded_models"] == ["xgb", "rf", "iso", "ensemble"]
    assert set(body["risk_thresholds"].keys()) == {"medium", "high"}


def test_missing_model_artifact_does_not_retrain_and_returns_503(tmp_path, sample_csv_bytes):
    missing_model = tmp_path / "does_not_exist.joblib"
    app = create_app(model_path=missing_model, upload_dir=tmp_path / "uploads")
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "degraded"
        assert health.json()["models_loaded"] is False
        assert not missing_model.exists()

        up = client.post(
            "/api/upload",
            files={"file": ("sample.csv", io.BytesIO(sample_csv_bytes), "text/csv")},
        )
        assert up.status_code == 200
        det = client.post("/api/detect")
        assert det.status_code == 503
        assert det.json()["error_code"] == "MODEL_NOT_LOADED"


# --- Upload validation ------------------------------------------------------
def test_upload_validates_extension_size_schema_and_values(saved_model_path, tmp_path):
    app = create_app(
        model_path=saved_model_path,
        upload_dir=tmp_path / "uploads",
        max_upload_bytes=200,
    )
    with TestClient(app) as client:
        bad_ext = client.post(
            "/api/upload",
            files={"file": ("bad.txt", io.BytesIO(b"a,b\n1,2\n"), "text/plain")},
        )
        assert bad_ext.status_code == 400
        assert bad_ext.json()["error_code"] == "INVALID_FILE_EXTENSION"

        empty = client.post(
            "/api/upload",
            files={"file": ("empty.csv", io.BytesIO(b""), "text/csv")},
        )
        assert empty.status_code == 400
        assert empty.json()["error_code"] == "EMPTY_FILE"

        too_big = client.post(
            "/api/upload",
            files={"file": ("big.csv", io.BytesIO(b"x" * 250), "text/csv")},
        )
        assert too_big.status_code == 413
        assert too_big.json()["error_code"] == "FILE_TOO_LARGE"


def test_upload_rejects_missing_columns_and_non_numeric(api_client):
    missing_col = b"step,type,amount\n1,TRANSFER,100.0\n"
    r1 = api_client.post(
        "/api/upload",
        files={"file": ("missing.csv", io.BytesIO(missing_col), "text/csv")},
    )
    assert r1.status_code == 400
    assert r1.json()["error_code"] == "MISSING_COLUMNS"

    bad_num = (
        b"step,type,amount,nameOrig,oldbalanceOrg,newbalanceOrig,nameDest,oldbalanceDest,newbalanceDest\n"
        b"1,TRANSFER,not_a_number,C1,100,0,C2,0,100\n"
    )
    r2 = api_client.post(
        "/api/upload",
        files={"file": ("badnum.csv", io.BytesIO(bad_num), "text/csv")},
    )
    assert r2.status_code == 400
    assert r2.json()["error_code"] == "INVALID_NUMERIC_VALUES"


def test_upload_summary_without_labels(api_client, sample_csv_bytes):
    resp = api_client.post(
        "/api/upload",
        files={"file": ("batch.csv", io.BytesIO(sample_csv_bytes), "text/csv")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["filename"] == "batch.csv"
    assert body["row_count"] == 120
    assert body["has_ground_truth_label"] is False
    assert body["step_range"]["min_step"] <= body["step_range"]["max_step"]


# --- Detection & Transactions -----------------------------------------------
def test_detect_before_upload_returns_404(api_client):
    resp = api_client.post("/api/detect")
    assert resp.status_code == 404
    assert resp.json()["error_code"] == "UPLOAD_NOT_FOUND"


def test_detect_scores_assigns_risk_and_supports_pagination_filtering(api_client, sample_csv_bytes):
    upload_summary, detect_body = _upload_and_detect(api_client, sample_csv_bytes)
    assert detect_body["upload_id"] == upload_summary["upload_id"]
    assert detect_body["total_transactions"] == 120
    assert len(detect_body["transactions"]) == 120

    first = detect_body["transactions"][0]
    assert 0.0 <= first["anomaly_score"] <= 1.0
    assert 0.0 <= first["fraud_risk_score"] <= 1.0
    assert first["risk_category"] in {"Low", "Medium", "High"}
    assert isinstance(first["predicted_fraud"], bool)

    # Pagination
    page1 = api_client.get("/api/transactions?page=1&page_size=25")
    assert page1.status_code == 200
    p1_data = page1.json()
    assert p1_data["total"] == 120
    assert p1_data["total_pages"] == 5
    assert len(p1_data["items"]) == 25

    # Filtering by risk_category and predicted_fraud
    high_only = api_client.get("/api/transactions?risk_category=High")
    assert high_only.status_code == 200
    assert all(item["risk_category"] == "High" for item in high_only.json()["items"])

    flagged_only = api_client.get("/api/transactions?predicted_fraud=true")
    assert flagged_only.status_code == 200
    assert all(item["predicted_fraud"] is True for item in flagged_only.json()["items"])


def test_transaction_detail_and_not_found(api_client, sample_csv_bytes):
    _, detect_body = _upload_and_detect(api_client, sample_csv_bytes)
    tx_id = detect_body["transactions"][0]["transaction_id"]

    detail = api_client.get(f"/api/transactions/{tx_id}")
    assert detail.status_code == 200
    body = detail.json()
    assert body["transaction_id"] == tx_id
    assert "engineered_context" in body
    assert "error_balance_orig" in body["engineered_context"]

    missing = api_client.get("/api/transactions/999999")
    assert missing.status_code == 404
    assert missing.json()["error_code"] == "TRANSACTION_NOT_FOUND"


# --- SHAP Explanation -------------------------------------------------------
def test_shap_explanation_clarifies_xgboost_scope(api_client, sample_csv_bytes):
    _, detect_body = _upload_and_detect(api_client, sample_csv_bytes)
    tx_id = detect_body["transactions"][0]["transaction_id"]

    resp = api_client.get(f"/api/transactions/{tx_id}/explanation?top_k=4")
    assert resp.status_code == 200
    body = resp.json()
    assert body["transaction_id"] == tx_id
    assert body["model_explained"] == "xgboost"
    assert body["scale"] == "log-odds"
    assert "not the entire ensemble" in body["scope_note"].lower()
    assert len(body["top_factors"]) == 4
    assert len(body["all_contributions"]) == len(FEATURE_COLUMNS)


# --- Gemini Investigation & Offline Template Fallback -----------------------
def test_investigate_falls_back_to_template_when_api_key_missing(api_client, sample_csv_bytes):
    _, detect_body = _upload_and_detect(api_client, sample_csv_bytes)
    tx_id = detect_body["transactions"][0]["transaction_id"]

    resp = api_client.post(f"/api/transactions/{tx_id}/investigate")
    assert resp.status_code == 200
    body = resp.json()
    assert body["backend_requested"] == "gemini"
    assert body["backend_used"] == "template"
    assert body["fallback_used"] is True
    assert "MissingAPIKeyError" in body["fallback_reason"]
    assert "not proof of fraud" in body["summary"]
    assert body["grounding_warnings"] == []
    assert body["case_sent_to_llm"]["row_id"] == tx_id
    assert "isFraud" not in body["case_sent_to_llm"]


def test_investigate_uses_gemini_for_single_transaction_only(saved_model_path, tmp_path, sample_csv_bytes):
    captured_calls = []

    class FakeResponse:
        def __init__(self, text):
            self.text = text
            self.candidates = []

    class FakeModels:
        def generate_content(self, *, model, contents, config):
            captured_calls.append({"model": model, "contents": contents, "config": config})
            return FakeResponse(
                "**Summary**\nSingle transaction reviewed. This risk score is not proof of fraud."
            )

    class FakeSdkClient:
        def __init__(self):
            self.models = FakeModels()

    def fake_factory(backend, model):
        assert backend == "gemini"
        return GeminiClient(model=model, api_key="dummy-test-key", client=FakeSdkClient())

    app = create_app(
        model_path=saved_model_path,
        upload_dir=tmp_path / "uploads",
        llm_client_factory=fake_factory,
    )
    with TestClient(app) as client:
        _, detect_body = _upload_and_detect(client, sample_csv_bytes)
        tx_id = detect_body["transactions"][5]["transaction_id"]

        resp = client.post(f"/api/transactions/{tx_id}/investigate", json={"backend": "gemini"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["backend_used"] == "gemini"
        assert body["fallback_used"] is False
        assert len(captured_calls) == 1
        assert f'"row_id": {tx_id}' in captured_calls[0]["contents"]
        assert len(captured_calls[0]["contents"]) < 5_000


# --- Dashboard Summary, CORS & Swagger --------------------------------------
def test_dashboard_summary_metrics_and_distribution(api_client, sample_csv_bytes):
    _, detect_body = _upload_and_detect(api_client, sample_csv_bytes)
    resp = api_client.get("/api/dashboard/summary")
    assert resp.status_code == 200
    summary = resp.json()

    assert summary["total_transactions"] == 120
    assert summary["suspicious_transactions"] == detect_body["suspicious_transactions"]
    assert summary["high_risk_transactions"] == detect_body["high_risk_transactions"]

    dist = summary["risk_distribution"]
    assert sum(dist[k]["count"] for k in ("Low", "Medium", "High")) == 120
    expected_pct = round((summary["suspicious_transactions"] / 120) * 100.0, 2)
    assert summary["fraud_detection_percentage"] == expected_pct


def test_cors_and_swagger_docs(api_client):
    cors_resp = api_client.get("/health", headers={"Origin": "http://localhost:5173"})
    assert cors_resp.status_code == 200
    assert cors_resp.headers.get("access-control-allow-origin") == "http://localhost:5173"

    openapi = api_client.get("/openapi.json")
    assert openapi.status_code == 200
    paths = openapi.json()["paths"]
    for expected_path in (
        "/health",
        "/api/upload",
        "/api/detect",
        "/api/transactions",
        "/api/transactions/{transaction_id}",
        "/api/transactions/{transaction_id}/explanation",
        "/api/transactions/{transaction_id}/investigate",
        "/api/dashboard/summary",
    ):
        assert expected_path in paths

    docs = api_client.get("/docs")
    assert docs.status_code == 200
