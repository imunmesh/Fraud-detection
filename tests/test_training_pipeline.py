"""Tests for the updated training pipeline, cleaning, provenance metadata, and API compatibility."""
import json

from fastapi.testclient import TestClient
import joblib
import numpy as np
import pandas as pd
import pytest

from src.api.app import create_app
from src.data import clean_transactions, load_transactions_with_stats, time_split
from src.features import FEATURE_COLUMNS, build_features
from src.make_sample_data import make_sample
from src.predict import load_bundle, score_transactions
from src.train import train_pipeline


def test_missing_default_paysim_raises_without_synthetic_fallback(tmp_path, monkeypatch):
    missing = tmp_path / "paysim.csv"
    with pytest.raises(FileNotFoundError, match="official Kaggle PaySim"):
        load_transactions_with_stats(missing)


def test_clean_transactions_drops_invalid_rows_and_sorts():
    df = pd.DataFrame([
        {
            "step": 5, "type": "TRANSFER", "amount": 100.0, "nameOrig": "C1",
            "oldbalanceOrg": 100.0, "newbalanceOrig": 0.0, "nameDest": "C2",
            "oldbalanceDest": 0.0, "newbalanceDest": 100.0, "isFraud": 1, "isFlaggedFraud": 0,
        },
        {
            "step": 2, "type": "PAYMENT", "amount": "bad_amount", "nameOrig": "C3",
            "oldbalanceOrg": 50.0, "newbalanceOrig": 40.0, "nameDest": "M1",
            "oldbalanceDest": 0.0, "newbalanceDest": 0.0, "isFraud": 0, "isFlaggedFraud": 0,
        },
        {
            "step": 1, "type": "CASH_OUT", "amount": 25.0, "nameOrig": "C4",
            "oldbalanceOrg": 25.0, "newbalanceOrig": 0.0, "nameDest": "C5",
            "oldbalanceDest": 0.0, "newbalanceDest": 25.0, "isFraud": 0, "isFlaggedFraud": 1,
        },
    ])
    cleaned, stats = clean_transactions(df, require_label=True, drop_invalid=True)
    assert stats == {"raw_rows": 3, "valid_rows": 2, "dropped_invalid_rows": 1}
    assert cleaned["step"].tolist() == [1, 5]


def test_is_flagged_fraud_is_excluded_from_features_and_predictions():
    df = make_sample(200, fraud_rate=0.05)
    df_flipped = df.copy()
    df_flipped["isFlaggedFraud"] = 1

    assert "isFlaggedFraud" not in FEATURE_COLUMNS
    assert "isFraud" not in FEATURE_COLUMNS
    pd.testing.assert_frame_equal(build_features(df), build_features(df_flipped))


def test_no_history_leakage_across_time_split():
    df = make_sample(400, fraud_rate=0.05)
    train, val, test = time_split(df)
    assert train["step"].max() < val["step"].min() < test["step"].min()

    # Mutating future validation/test destinations must not change train features
    X_full = build_features(df)
    df_past_only = df[df["step"] <= train["step"].max()].copy()
    X_past_only = build_features(df_past_only)
    pd.testing.assert_frame_equal(X_full.loc[train.index], X_past_only)


def test_train_pipeline_saves_provenance_comparison_report_and_loads_in_fastapi(tmp_path):
    csv_path = tmp_path / "paysim.csv"
    model_dir = tmp_path / "models"
    report_dir = tmp_path / "reports"

    # Write a small synthetic CSV into tmp_path only to exercise train_pipeline mechanics
    df = make_sample(1_500, fraud_rate=0.06)
    df.to_csv(csv_path, index=False)

    out = train_pipeline(
        data_path=csv_path,
        model_dir=model_dir,
        report_dir=report_dir,
        dataset_source="test_fixture",
    )

    artifact = model_dir / "fraud_models.joblib"
    metadata_file = model_dir / "fraud_models.metadata.json"
    report_md = report_dir / "model_comparison_report.md"
    summary_json = report_dir / "training_summary.json"
    metrics_json = report_dir / "metrics.json"

    for p in (artifact, metadata_file, report_md, summary_json, metrics_json):
        assert p.exists()

    bundle = load_bundle(artifact)
    assert set(["xgb", "rf", "iso", "features", "thresholds", "metadata"]).issubset(bundle.keys())
    meta = bundle["metadata"]
    assert meta["dataset_source"] == "test_fixture"
    assert meta["dataset_filename"] == "paysim.csv"
    assert meta["dataset_row_count"] == 1500
    assert len(meta["dataset_sha256"]) == 64
    assert meta["excluded_columns"] == ["isFraud", "isFlaggedFraud"]
    assert meta["feature_columns"] == FEATURE_COLUMNS
    assert (
        meta["splits"]["train"]["rows"]
        + meta["splits"]["validation"]["rows"]
        + meta["splits"]["test"]["rows"]
        == 1500
    )

    md_text = report_md.read_text(encoding="utf-8")
    assert "Precision" in md_text and "PR-AUC" in md_text and "ROC-AUC" in md_text
    assert "TP" in md_text and "FP" in md_text and "FN" in md_text and "TN" in md_text

    # FastAPI loads the new artifact cleanly on startup without retraining
    app = create_app(model_path=artifact, upload_dir=tmp_path / "uploads")
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        h_body = health.json()
        assert h_body["models_loaded"] is True
        assert h_body["model_metadata"]["dataset_sha256"] == meta["dataset_sha256"]
        assert h_body["model_metadata"]["dataset_filename"] == "paysim.csv"

    # Also verify score_transactions works identically with the new artifact
    scored, X = score_transactions(df.drop(columns=["isFraud", "isFlaggedFraud"]), bundle)
    assert np.isfinite(scored["risk_score"]).all()
    assert list(X.columns) == FEATURE_COLUMNS
