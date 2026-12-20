"""Integration tests for PostgreSQL/SQLAlchemy persistence, migrations, search, and history."""
import io
import os
from pathlib import Path

from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
import joblib
import pandas as pd
import pytest
from sqlalchemy import inspect, select

from src.api.app import create_app
from src.api.db import create_db_engine, create_session_factory, normalize_database_url, redact_database_url
from src.api.db_models import (
    DetectionResultModel,
    InvestigationReportModel,
    TransactionModel,
    UploadModel,
)
from src.features import FEATURE_COLUMNS, build_features
from src.llm import GeminiClient
from src.make_sample_data import make_sample
from src.models import IsolationScorer, ensemble_score, make_rf, make_xgb


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)


@pytest.fixture(scope="module")
def saved_model_path(tmp_path_factory):
    df = make_sample(1_500, fraud_rate=0.06)
    X = build_features(df)
    y = df["isFraud"]
    pos_weight = float((y == 0).sum() / max((y == 1).sum(), 1))

    xgb = make_xgb(pos_weight).fit(X, y)
    rf = make_rf().fit(X, y)
    iso = IsolationScorer().fit(X)
    ens = ensemble_score(xgb.predict_proba(X)[:, 1], rf.predict_proba(X)[:, 1], iso.score(X))
    thr = float(pd.Series(ens).quantile(0.9))

    artifact = tmp_path_factory.mktemp("db_models") / "fraud_models.joblib"
    joblib.dump(
        {
            "xgb": xgb,
            "rf": rf,
            "iso": iso,
            "features": FEATURE_COLUMNS,
            "thresholds": {"xgb": 0.5, "rf": 0.5, "iso": 0.5, "ensemble": thr},
        },
        artifact,
    )
    return artifact


def _csv_from_rows(rows: list[dict]) -> bytes:
    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8")


# --- URL normalization & Neon support ---------------------------------------
def test_database_url_normalization_and_redaction():
    assert normalize_database_url("postgres://user:secret@ep-1.neon.tech/neondb?sslmode=require") == (
        "postgresql+psycopg2://user:secret@ep-1.neon.tech/neondb?sslmode=require"
    )
    assert normalize_database_url("postgresql://user:secret@localhost:5432/fraudshield") == (
        "postgresql+psycopg2://user:secret@localhost:5432/fraudshield"
    )
    assert redact_database_url("postgresql+psycopg2://user:my-secret@localhost:5432/fraudshield") == (
        "postgresql+psycopg2://user:***@localhost:5432/fraudshield"
    )


# --- Alembic migrations -----------------------------------------------------
def test_alembic_migrations_create_and_drop_all_four_tables(tmp_path):
    db_file = tmp_path / "alembic_test.db"
    db_url = f"sqlite:///{db_file.as_posix()}"

    repo_root = Path(__file__).resolve().parents[1]
    cfg = Config(str(repo_root / "alembic.ini"))
    cfg.set_main_option("script_location", str(repo_root / "alembic"))
    cfg.set_main_option("sqlalchemy.url", db_url)

    command.upgrade(cfg, "head")
    engine = create_db_engine(db_url)
    tables = set(inspect(engine).get_table_names())
    assert {"uploads", "transactions", "detection_results", "investigation_reports"}.issubset(tables)

    command.downgrade(cfg, "base")
    tables_after = set(inspect(engine).get_table_names())
    assert not ({"uploads", "transactions", "detection_results", "investigation_reports"} & tables_after)

    command.upgrade(cfg, "head")
    engine.dispose()


# --- Persistence across all 4 tables, multiple uploads, search, & restart ---
def test_database_persistence_multiple_uploads_search_and_restart(saved_model_path, tmp_path):
    db_url = f"sqlite:///{(tmp_path / 'persistent.db').as_posix()}"

    class FakeResponse:
        def __init__(self, text):
            self.text = text
            self.candidates = []

    class FakeModels:
        def generate_content(self, *, model, contents, config):
            return FakeResponse(
                "**Summary**\nPersisted Gemini investigation summary. Not proof of fraud."
            )

    class FakeSdk:
        def __init__(self):
            self.models = FakeModels()

    def gemini_factory(backend, model):
        return GeminiClient(model=model or "gemini-2.5-flash", api_key="mock-key", client=FakeSdk())

    df1 = make_sample(40, fraud_rate=0.10).drop(columns=["isFraud", "isFlaggedFraud"])
    df2 = make_sample(30, fraud_rate=0.10).drop(columns=["isFraud", "isFlaggedFraud"])
    # Distinct searchable accounts in df2
    df2.loc[0, "nameOrig"] = "C_SEARCH_ALPHA_999"
    df2.loc[0, "nameDest"] = "C_SEARCH_DEST_888"

    app1 = create_app(
        model_path=saved_model_path,
        upload_dir=tmp_path / "u1",
        database_url=db_url,
        llm_client_factory=gemini_factory,
    )
    with TestClient(app1) as c1:
        up1 = c1.post("/api/upload", files={"file": ("u1.csv", io.BytesIO(df1.to_csv(index=False).encode()), "text/csv")}).json()
        up2 = c1.post("/api/upload", files={"file": ("u2.csv", io.BytesIO(df2.to_csv(index=False).encode()), "text/csv")}).json()

        det1 = c1.post("/api/detect", json={"upload_id": up1["upload_id"]}).json()
        det2 = c1.post("/api/detect", json={"upload_id": up2["upload_id"]}).json()

        ids1 = [t["transaction_id"] for t in det1["transactions"]]
        ids2 = [t["transaction_id"] for t in det2["transactions"]]
        assert set(ids1).isdisjoint(set(ids2))
        assert len(ids1) == 40 and len(ids2) == 30

        # Search by account name & numeric transaction_id in DB
        search_orig = c1.get(f"/api/transactions?upload_id={up2['upload_id']}&search=ALPHA_999").json()
        assert search_orig["total"] == 1
        assert search_orig["items"][0]["nameOrig"] == "C_SEARCH_ALPHA_999"

        target_tx_id = search_orig["items"][0]["transaction_id"]
        search_id = c1.get(f"/api/transactions?upload_id={up2['upload_id']}&search={target_tx_id}").json()
        assert search_id["total"] == 1
        assert search_id["items"][0]["transaction_id"] == target_tx_id

        # Pagination + sorting on DB
        p1 = c1.get(f"/api/transactions?upload_id={up1['upload_id']}&page=1&page_size=15&sort_by=amount&order=desc").json()
        p2 = c1.get(f"/api/transactions?upload_id={up1['upload_id']}&page=2&page_size=15&sort_by=amount&order=desc").json()
        assert p1["total"] == 40 and p1["total_pages"] == 3
        assert len(p1["items"]) == 15 and len(p2["items"]) == 15
        assert p1["items"][-1]["amount"] >= p2["items"][0]["amount"]

        # Persist SHAP explanation and Gemini investigation report
        exp = c1.get(f"/api/transactions/{target_tx_id}/explanation").json()
        assert exp["transaction_id"] == target_tx_id
        inv = c1.post(f"/api/transactions/{target_tx_id}/investigate", json={"backend": "gemini"}).json()
        assert inv["backend_used"] == "gemini"

    # Simulate full server restart with a brand new FastAPI app instance on the same DB
    app2 = create_app(
        model_path=saved_model_path,
        upload_dir=tmp_path / "u2_fresh_dir",
        database_url=db_url,
    )
    with TestClient(app2) as c2:
        health = c2.get("/health").json()
        assert health["status"] == "ok"
        assert health["database_connected"] is True
        assert health["detection_ready"] is True

        # Both uploads, detection results, SHAP explanations, and investigation reports survived restart
        dash1 = c2.get(f"/api/dashboard/summary?upload_id={up1['upload_id']}").json()
        dash2 = c2.get(f"/api/dashboard/summary?upload_id={up2['upload_id']}").json()
        assert dash1["total_transactions"] == 40
        assert dash2["total_transactions"] == 30

        tx_detail = c2.get(f"/api/transactions/{target_tx_id}").json()
        assert tx_detail["nameOrig"] == "C_SEARCH_ALPHA_999"

        saved_inv = c2.get(f"/api/transactions/{target_tx_id}/investigation").json()
        assert saved_inv["backend_used"] == "gemini"
        assert "Persisted Gemini investigation summary" in saved_inv["summary"]

        exp_after = c2.get(f"/api/transactions/{target_tx_id}/explanation").json()
        assert exp_after["top_factors"] == exp["top_factors"]

        # New additive endpoints: /api/uploads, /api/dashboard/analytics, /api/reports
        uploads_list = c2.get("/api/uploads").json()
        assert len(uploads_list) == 2

        analytics = c2.get(f"/api/dashboard/analytics?upload_id={up2['upload_id']}").json()
        assert analytics["upload"]["upload_id"] == up2["upload_id"]
        assert sum(pt["total_count"] for pt in analytics["step_volume"]) == 30
        assert sum(b["count"] for b in analytics["score_distribution"]) == 30

        reports_list = c2.get("/api/reports").json()
        assert reports_list["total"] == 1
        assert reports_list["items"][0]["transaction_id"] == target_tx_id
        assert reports_list["items"][0]["backend_used"] == "gemini"

    # Verify rows directly in all 4 SQL tables
    engine = create_db_engine(db_url)
    SessionLocal = create_session_factory(engine)
    with SessionLocal() as db:
        assert len(db.execute(select(UploadModel)).scalars().all()) == 2
        assert len(db.execute(select(TransactionModel)).scalars().all()) == 70
        assert len(db.execute(select(DetectionResultModel)).scalars().all()) == 70
        reports = db.execute(select(InvestigationReportModel)).scalars().all()
        assert len(reports) == 1
        assert reports[0].transaction_id == target_tx_id
        assert reports[0].shap_top_factors_json is not None
    engine.dispose()


# --- Persistent destination history across uploads (strictly earlier steps) ---
def test_persistent_destination_history_strictly_earlier_steps_only(saved_model_path, tmp_path):
    db_url = f"sqlite:///{(tmp_path / 'history.db').as_posix()}"
    app = create_app(model_path=saved_model_path, upload_dir=tmp_path / "hist_dir", database_url=db_url)

    # Upload 1: destination C_HIST_DEST appears at steps 2, 2, 5, and 10
    upload1_rows = [
        dict(step=2, type="TRANSFER", amount=100.0, nameOrig="C_O1", oldbalanceOrg=100.0, newbalanceOrig=0.0, nameDest="C_HIST_DEST", oldbalanceDest=0.0, newbalanceDest=100.0),
        dict(step=2, type="TRANSFER", amount=100.0, nameOrig="C_O2", oldbalanceOrg=100.0, newbalanceOrig=0.0, nameDest="C_HIST_DEST", oldbalanceDest=100.0, newbalanceDest=200.0),
        dict(step=5, type="TRANSFER", amount=100.0, nameOrig="C_O3", oldbalanceOrg=100.0, newbalanceOrig=0.0, nameDest="C_HIST_DEST", oldbalanceDest=200.0, newbalanceDest=300.0),
        dict(step=10, type="TRANSFER", amount=100.0, nameOrig="C_O4", oldbalanceOrg=100.0, newbalanceOrig=0.0, nameDest="C_HIST_DEST", oldbalanceDest=300.0, newbalanceDest=400.0),
    ]

    # Upload 2: C_HIST_DEST appears at steps 2 (same as upload1 step 2!), 5 (same as upload1 step 5!), 7, and 12
    upload2_rows = [
        dict(step=2, type="TRANSFER", amount=50.0, nameOrig="C_O5", oldbalanceOrg=50.0, newbalanceOrig=0.0, nameDest="C_HIST_DEST", oldbalanceDest=0.0, newbalanceDest=50.0),
        dict(step=5, type="TRANSFER", amount=50.0, nameOrig="C_O6", oldbalanceOrg=50.0, newbalanceOrig=0.0, nameDest="C_HIST_DEST", oldbalanceDest=50.0, newbalanceDest=100.0),
        dict(step=7, type="TRANSFER", amount=50.0, nameOrig="C_O7", oldbalanceOrg=50.0, newbalanceOrig=0.0, nameDest="C_HIST_DEST", oldbalanceDest=100.0, newbalanceDest=150.0),
        dict(step=12, type="TRANSFER", amount=50.0, nameOrig="C_O8", oldbalanceOrg=50.0, newbalanceOrig=0.0, nameDest="C_HIST_DEST", oldbalanceDest=150.0, newbalanceDest=200.0),
    ]

    with TestClient(app) as client:
        u1 = client.post("/api/upload", files={"file": ("h1.csv", io.BytesIO(_csv_from_rows(upload1_rows)), "text/csv")}).json()["upload_id"]
        client.post("/api/detect", json={"upload_id": u1})

        u2 = client.post("/api/upload", files={"file": ("h2.csv", io.BytesIO(_csv_from_rows(upload2_rows)), "text/csv")}).json()["upload_id"]
        det2 = client.post("/api/detect", json={"upload_id": u2}).json()

        # Check dest_prior_txn_count for each transaction in upload 2:
        # - step 2: 0 prior from upload1 (<2), 0 within upload2 (<2) => 0 (ignores upload1 step 2, 5, 10)
        # - step 5: 2 prior from upload1 (two at step 2), 1 within upload2 (step 2) => 3 (ignores upload1 step 5, 10)
        # - step 7: 3 prior from upload1 (steps 2,2,5), 2 within upload2 (steps 2,5) => 5 (ignores upload1 step 10)
        # - step 12: 4 prior from upload1 (steps 2,2,5,10), 3 within upload2 (steps 2,5,7) => 7
        counts_by_step = {}
        for tx in det2["transactions"]:
            detail = client.get(f"/api/transactions/{tx['transaction_id']}").json()
            counts_by_step[detail["step"]] = detail["engineered_context"]["dest_prior_txn_count"]

        assert counts_by_step == {2: 0, 5: 3, 7: 5, 12: 7}


@pytest.mark.skipif(
    not os.getenv("TEST_DATABASE_URL"),
    reason="Set TEST_DATABASE_URL to run live PostgreSQL integration verification.",
)
def test_live_postgresql_end_to_end(saved_model_path, tmp_path):
    pg_url = os.environ["TEST_DATABASE_URL"]
    app = create_app(model_path=saved_model_path, upload_dir=tmp_path / "pg_uploads", database_url=pg_url)
    df = make_sample(20, fraud_rate=0.10).drop(columns=["isFraud", "isFlaggedFraud"])
    with TestClient(app) as client:
        h = client.get("/health").json()
        assert h["database_connected"] is True
        assert h["database_backend"] == "postgresql"
        up = client.post("/api/upload", files={"file": ("pg.csv", io.BytesIO(df.to_csv(index=False).encode()), "text/csv")}).json()
        try:
            det = client.post("/api/detect", json={"upload_id": up["upload_id"]}).json()
            assert det["total_transactions"] == 20
        finally:
            from sqlalchemy import delete as sql_delete
            with app.state.db_session_factory() as db:
                db.execute(sql_delete(UploadModel).where(UploadModel.upload_id == up["upload_id"]))
                db.commit()
