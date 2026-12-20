"""Complete end-to-end backend integration tests for FraudShield AI.

Covers all 12 integration requirements and architectural invariants without
modifying ML algorithms or requiring PostgreSQL.
"""
import io

from fastapi.testclient import TestClient
import joblib
import numpy as np
import pandas as pd
import pytest

from src.api.app import create_app
from src.api.config import classify_risk
from src.features import FEATURE_COLUMNS, build_features
from src.llm import GeminiClient
from src.make_sample_data import make_sample
from src.models import IsolationScorer, ensemble_score, make_rf, make_xgb


@pytest.fixture(autouse=True)
def _clean_gemini_env(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)


@pytest.fixture(scope="module")
def trained_artifact(tmp_path_factory):
    """Train and persist a real bundle once; reused (never retrained) by the API."""
    df = make_sample(3_000, fraud_rate=0.05)
    X = build_features(df)
    y = df["isFraud"]
    pos_weight = float((y == 0).sum() / max((y == 1).sum(), 1))

    xgb = make_xgb(pos_weight).fit(X, y)
    rf = make_rf().fit(X, y)
    iso = IsolationScorer().fit(X)
    ens = ensemble_score(xgb.predict_proba(X)[:, 1], rf.predict_proba(X)[:, 1], iso.score(X))
    thr = float(pd.Series(ens).quantile(0.92))

    model_dir = tmp_path_factory.mktemp("integration_models")
    artifact_path = model_dir / "fraud_models.joblib"
    bundle = {
        "xgb": xgb,
        "rf": rf,
        "iso": iso,
        "features": FEATURE_COLUMNS,
        "thresholds": {"xgb": 0.5, "rf": 0.5, "iso": 0.5, "ensemble": thr},
    }
    joblib.dump(bundle, artifact_path)
    return artifact_path, bundle


def _valid_paysim_df() -> pd.DataFrame:
    """Build an unsorted PaySim-shaped frame covering legit, borderline, and fraud-like rows."""
    base = make_sample(150, fraud_rate=0.10).drop(columns=["isFraud", "isFlaggedFraud"])
    # Deliberately shuffle step order to verify API sorts safely before feature engineering.
    return base.sample(frac=1.0, random_state=7).reset_index(drop=True)


# 1 & 2. Valid CSV upload + invalid CSV handling
def test_csv_upload_valid_and_invalid_handling(trained_artifact, tmp_path):
    artifact_path, _ = trained_artifact
    app = create_app(model_path=artifact_path, upload_dir=tmp_path / "uploads", max_upload_bytes=100_000)

    valid_bytes = _valid_paysim_df().to_csv(index=False).encode("utf-8")

    with TestClient(app) as client:
        # Valid CSV
        ok = client.post(
            "/api/upload",
            files={"file": ("paysim_valid.csv", io.BytesIO(valid_bytes), "text/csv")},
        )
        assert ok.status_code == 200
        body = ok.json()
        assert body["row_count"] == 150
        assert body["has_ground_truth_label"] is False
        assert body["step_range"]["min_step"] <= body["step_range"]["max_step"]

        # Invalid extension
        bad_ext = client.post(
            "/api/upload",
            files={"file": ("paysim.json", io.BytesIO(b"{}"), "application/json")},
        )
        assert bad_ext.status_code == 400

        # Empty CSV
        empty = client.post(
            "/api/upload",
            files={"file": ("empty.csv", io.BytesIO(b""), "text/csv")},
        )
        assert empty.status_code == 400

        # Binary / invalid UTF-8 bytes
        bad_utf8 = client.post(
            "/api/upload",
            files={"file": ("corrupt.csv", io.BytesIO(b"\xff\xfe\x00\x01"), "text/csv")},
        )
        assert bad_utf8.status_code == 400

        # Missing required columns
        missing = client.post(
            "/api/upload",
            files={"file": ("missing.csv", io.BytesIO(b"step,type,amount\n1,TRANSFER,50.0\n"), "text/csv")},
        )
        assert missing.status_code == 400
        assert missing.json()["error_code"] == "MISSING_COLUMNS"

        # Negative amount
        neg_amt = client.post(
            "/api/upload",
            files={
                "file": (
                    "neg.csv",
                    io.BytesIO(
                        b"step,type,amount,nameOrig,oldbalanceOrg,newbalanceOrig,nameDest,oldbalanceDest,newbalanceDest\n"
                        b"1,TRANSFER,-10.0,C1,100,90,C2,0,10\n"
                    ),
                    "text/csv",
                )
            },
        )
        assert neg_amt.status_code == 400
        assert neg_amt.json()["error_code"] == "INVALID_AMOUNT"

        # Oversized CSV
        too_big = client.post(
            "/api/upload",
            files={"file": ("huge.csv", io.BytesIO(b"a" * 100_001), "text/csv")},
        )
        assert too_big.status_code == 413


# 3, 4, 5, 6 + Feature engineering & categorical encoding consistency + threshold consistency
def test_detection_matches_training_feature_engineering_and_ensemble_math(trained_artifact, tmp_path):
    artifact_path, bundle = trained_artifact
    app = create_app(model_path=artifact_path, upload_dir=tmp_path / "uploads")

    raw_df = _valid_paysim_df()
    # Add a second subset with ONLY a single transaction type ('TRANSFER') to verify categorical encoding
    transfer_only_df = raw_df[raw_df["type"] == "TRANSFER"].head(10).copy()
    assert len(transfer_only_df) > 0

    with TestClient(app) as client:
        up = client.post(
            "/api/upload",
            files={"file": ("valid.csv", io.BytesIO(raw_df.to_csv(index=False).encode()), "text/csv")},
        )
        upload_id = up.json()["upload_id"]
        det = client.post("/api/detect", json={"upload_id": upload_id})
        assert det.status_code == 200
        det_body = det.json()

        # Verify transaction IDs are unique 0..N-1
        txs = det_body["transactions"]
        tx_ids = [t["transaction_id"] for t in txs]
        assert len(tx_ids) == len(set(tx_ids)) == len(raw_df)

        # Compute expected features & predictions directly using training pipeline functions
        expected_sorted = raw_df.sort_values("step", kind="stable").reset_index(drop=True)
        X_expected = build_features(expected_sorted)
        assert list(X_expected.columns) == FEATURE_COLUMNS

        expected_xgb = bundle["xgb"].predict_proba(X_expected)[:, 1]
        expected_rf = bundle["rf"].predict_proba(X_expected)[:, 1]
        expected_iso = bundle["iso"].score(X_expected)
        expected_ens = ensemble_score(expected_xgb, expected_rf, expected_iso)
        ens_threshold = bundle["thresholds"]["ensemble"]

        for i, tx in enumerate(txs):
            assert np.isclose(tx["xgb_prob"], float(expected_xgb[i]), atol=1e-5)
            assert np.isclose(tx["rf_prob"], float(expected_rf[i]), atol=1e-5)
            assert np.isclose(tx["anomaly_score"], float(expected_iso[i]), atol=1e-5)
            assert 0.0 <= tx["anomaly_score"] <= 1.0
            assert np.isclose(tx["fraud_risk_score"], float(expected_ens[i]), atol=1e-5)
            assert tx["risk_category"] == classify_risk(float(expected_ens[i]))
            assert tx["predicted_fraud"] is bool(expected_ens[i] >= ens_threshold)

        # Single-category CSV must still produce identical 20-column feature encoding without error
        up2 = client.post(
            "/api/upload",
            files={"file": ("transfer_only.csv", io.BytesIO(transfer_only_df.to_csv(index=False).encode()), "text/csv")},
        )
        det2 = client.post("/api/detect", json={"upload_id": up2.json()["upload_id"]})
        assert det2.status_code == 200
        assert det2.json()["total_transactions"] == len(transfer_only_df)


# 6. Verify Low, Medium, High risk categorization across thresholds
def test_risk_categorization_covers_low_medium_and_high():
    assert classify_risk(0.0) == "Low"
    assert classify_risk(0.2999) == "Low"
    assert classify_risk(0.30) == "Medium"
    assert classify_risk(0.6999) == "Medium"
    assert classify_risk(0.70) == "High"
    assert classify_risk(1.0) == "High"


# Upload isolation check
def test_csv_uploads_are_isolated_from_one_another(trained_artifact, tmp_path):
    artifact_path, _ = trained_artifact
    app = create_app(model_path=artifact_path, upload_dir=tmp_path / "uploads")

    df_a = _valid_paysim_df().head(25).copy()
    df_b = _valid_paysim_df().tail(40).copy()
    # Give df_b a shared destination across steps so dest_prior_txn_count differs if mixed
    df_b["nameDest"] = "C_SHARED_DEST_B"
    df_b["step"] = np.arange(1, 41)

    with TestClient(app) as client:
        up_a = client.post(
            "/api/upload",
            files={"file": ("a.csv", io.BytesIO(df_a.to_csv(index=False).encode()), "text/csv")},
        ).json()["upload_id"]
        up_b = client.post(
            "/api/upload",
            files={"file": ("b.csv", io.BytesIO(df_b.to_csv(index=False).encode()), "text/csv")},
        ).json()["upload_id"]

        assert up_a != up_b
        det_a = client.post("/api/detect", json={"upload_id": up_a}).json()
        det_b = client.post("/api/detect", json={"upload_id": up_b}).json()

        assert det_a["total_transactions"] == 25
        assert det_b["total_transactions"] == 40

        # Querying upload A explicitly after B was detected still returns A's isolated dataset
        sum_a = client.get(f"/api/dashboard/summary?upload_id={up_a}").json()
        sum_b = client.get(f"/api/dashboard/summary?upload_id={up_b}").json()
        assert sum_a["upload_id"] == up_a
        assert sum_a["total_transactions"] == 25
        assert sum_b["upload_id"] == up_b
        assert sum_b["total_transactions"] == 40

        # Transaction detail from A is isolated from B and IDs are globally unique
        tx_a_id = det_a["transactions"][0]["transaction_id"]
        tx_b_id = det_b["transactions"][0]["transaction_id"]
        assert tx_a_id != tx_b_id

        tx_a_0 = client.get(f"/api/transactions/{tx_a_id}?upload_id={up_a}").json()
        tx_b_0 = client.get(f"/api/transactions/{tx_b_id}?upload_id={up_b}").json()
        assert tx_b_0["nameDest"] == "C_SHARED_DEST_B"
        assert tx_a_0["nameDest"] != "C_SHARED_DEST_B"
        assert client.get(f"/api/transactions/{tx_a_id}?upload_id={up_b}").status_code == 404


# 7, 8, 9, 11. Transactions retrieval, pagination/filtering, SHAP correctness, dashboard consistency
def test_transactions_shap_and_dashboard_consistency(trained_artifact, tmp_path):
    artifact_path, bundle = trained_artifact
    app = create_app(model_path=artifact_path, upload_dir=tmp_path / "uploads")

    raw_df = _valid_paysim_df()

    with TestClient(app) as client:
        up_id = client.post(
            "/api/upload",
            files={"file": ("batch.csv", io.BytesIO(raw_df.to_csv(index=False).encode()), "text/csv")},
        ).json()["upload_id"]
        det = client.post("/api/detect", json={"upload_id": up_id}).json()
        all_txs = det["transactions"]

        # Pagination across all items
        collected_ids = []
        for page in range(1, 5):
            r = client.get(f"/api/transactions?page={page}&page_size=40&sort_by=transaction_id&order=asc")
            assert r.status_code == 200
            collected_ids.extend(item["transaction_id"] for item in r.json()["items"])
        assert len(collected_ids) == len(set(collected_ids)) == len(raw_df)
        assert collected_ids == [t["transaction_id"] for t in all_txs]

        # Filtering by risk_category and predicted_fraud
        for category in ("Low", "Medium", "High"):
            r = client.get(f"/api/transactions?risk_category={category}&page_size=200")
            assert r.status_code == 200
            expected_count = sum(1 for t in all_txs if t["risk_category"] == category)
            assert r.json()["total"] == expected_count
            assert all(t["risk_category"] == category for t in r.json()["items"])

        r_fraud = client.get("/api/transactions?predicted_fraud=true&page_size=200")
        assert r_fraud.status_code == 200
        expected_suspicious = [t for t in all_txs if t["predicted_fraud"]]
        assert r_fraud.json()["total"] == len(expected_suspicious)

        # Pick highest-risk suspicious transaction (or highest-risk overall) and verify SHAP corresponds to THAT tx
        top_tx = sorted(all_txs, key=lambda t: t["fraud_risk_score"], reverse=True)[0]
        tid = top_tx["transaction_id"]

        detail = client.get(f"/api/transactions/{tid}").json()
        exp = client.get(f"/api/transactions/{tid}/explanation?top_k=5").json()

        assert exp["transaction_id"] == tid
        assert exp["model_explained"] == "xgboost"
        assert exp["scale"] == "log-odds"
        assert "not the entire ensemble" in exp["scope_note"].lower()

        # Verify SHAP additivity against XGBoost raw margin for that specific transaction
        row_pos = [t["transaction_id"] for t in all_txs].index(tid)
        expected_sorted = raw_df.sort_values("step", kind="stable").reset_index(drop=True)
        X_row = build_features(expected_sorted).iloc[[row_pos]]
        expected_margin = float(bundle["xgb"].predict(X_row, output_margin=True)[0])
        shap_sum_plus_bias = sum(exp["all_contributions"].values()) + exp["base_value"]
        assert np.isclose(shap_sum_plus_bias, expected_margin, atol=1e-3)

        # Verify each top factor's value matches that transaction's actual feature value
        for factor in exp["top_factors"]:
            assert np.isclose(factor["value"], float(X_row[factor["feature"]].iloc[0]), atol=1e-6)
        assert np.isclose(detail["amount"], float(expected_sorted.loc[row_pos, "amount"]), atol=1e-2)

        # Dashboard summary matches actual detection results
        dash = client.get("/api/dashboard/summary").json()
        assert dash["total_transactions"] == len(all_txs)
        assert dash["suspicious_transactions"] == len(expected_suspicious)
        assert dash["high_risk_transactions"] == sum(1 for t in all_txs if t["risk_category"] == "High")
        assert dash["fraud_detection_percentage"] == round((len(expected_suspicious) / len(all_txs)) * 100.0, 2)
        dist = dash["risk_distribution"]
        assert sum(dist[k]["count"] for k in ("Low", "Medium", "High")) == len(all_txs)


# 10. Gemini investigation using mocked response (single transaction only, never whole CSV)
def test_gemini_investigation_mocked_and_single_case_only(trained_artifact, tmp_path):
    artifact_path, _ = trained_artifact
    captured = []

    class FakeResponse:
        def __init__(self, text):
            self.text = text
            self.candidates = []

    class FakeModels:
        def generate_content(self, *, model, contents, config):
            captured.append({"model": model, "contents": contents, "config": config})
            return FakeResponse(
                "**Summary**\nFlagged transaction reviewed; risk score is not proof of fraud."
            )

    class FakeSdk:
        def __init__(self):
            self.models = FakeModels()

    def factory(backend, model):
        assert backend == "gemini"
        return GeminiClient(model=model or "gemini-2.5-flash", api_key="mock-key", client=FakeSdk())

    app = create_app(
        model_path=artifact_path,
        upload_dir=tmp_path / "uploads",
        llm_client_factory=factory,
    )

    df = _valid_paysim_df()
    # Add ground truth column to prove it is NEVER sent to Gemini
    df["isFraud"] = 1

    with TestClient(app) as client:
        client.post("/api/upload", files={"file": ("with_label.csv", io.BytesIO(df.to_csv(index=False).encode()), "text/csv")})
        det = client.post("/api/detect").json()
        tid = det["transactions"][3]["transaction_id"]

        inv = client.post(f"/api/transactions/{tid}/investigate", json={"backend": "gemini", "top_k": 5})
        assert inv.status_code == 200
        body = inv.json()

        assert body["backend_requested"] == "gemini"
        assert body["backend_used"] == "gemini"
        assert body["fallback_used"] is False
        assert len(captured) == 1
        prompt_sent = captured[0]["contents"]
        assert f'"row_id": {tid}' in prompt_sent
        assert "isFraud" not in prompt_sent
        assert len(prompt_sent) < 5_000


# 12. Missing model artifacts and invalid API requests
def test_missing_model_and_invalid_requests(trained_artifact, tmp_path):
    # A. Missing model artifact on startup
    missing_path = tmp_path / "nonexistent.joblib"
    app_no_model = create_app(model_path=missing_path, upload_dir=tmp_path / "uploads_a")
    csv_bytes = _valid_paysim_df().head(15).to_csv(index=False).encode("utf-8")

    with TestClient(app_no_model) as client:
        h = client.get("/health").json()
        assert h["status"] == "degraded"
        assert h["models_loaded"] is False
        assert h["detection_ready"] is False
        assert not missing_path.exists()

        up = client.post("/api/upload", files={"file": ("ok.csv", io.BytesIO(csv_bytes), "text/csv")})
        assert up.status_code == 200
        assert client.post("/api/detect").status_code == 503

    # B. Invalid requests against loaded app
    artifact_path, _ = trained_artifact
    app_loaded = create_app(model_path=artifact_path, upload_dir=tmp_path / "uploads_b")
    with TestClient(app_loaded) as client:
        assert client.post("/api/detect", json={"upload_id": "unknown-id"}).status_code == 404
        assert client.get("/api/transactions").status_code == 404
        assert client.get("/api/dashboard/summary").status_code == 404
        assert client.get("/api/transactions/0").status_code == 404
        assert client.get("/api/transactions/0/explanation").status_code == 404
        assert client.post("/api/transactions/0/investigate").status_code == 404

        client.post("/api/upload", files={"file": ("ok.csv", io.BytesIO(csv_bytes), "text/csv")})
        client.post("/api/detect")

        assert client.get("/api/transactions?risk_category=Critical").status_code == 422
        assert client.get("/api/transactions?page=0").status_code == 422
        assert client.get("/api/transactions/-1").status_code == 404
        assert client.get("/api/transactions/9999").status_code == 404
