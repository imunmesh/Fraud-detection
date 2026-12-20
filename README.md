# AI-Powered Financial Fraud Detection

Detect suspicious transactions with classical ML, then explain them with an LLM.

**Status:** Classical ML pipeline trained on the full Kaggle PaySim dataset, exact XGBoost TreeSHAP explanations, grounded Gemini/template investigation reports, modular FastAPI REST backend, and PostgreSQL/Alembic persistence complete. The React dashboard is next.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Option A: real data (recommended)
# Download PaySim from Kaggle and save it as data/raw/paysim.csv
python -m src.train

# Option B: check the code works with synthetic data first
python -m src.make_sample_data --rows 200000
python -m src.train --data data/raw/paysim_sample.csv

pytest
```

Training writes `models/fraud_models.joblib`, `models/fraud_models.metadata.json`, `reports/metrics.json`, `reports/training_summary.json`, `reports/model_comparison_report.md`, and `reports/xgb_feature_importance.csv`.

## Explanations and investigation reports

After training, explain the riskiest transactions in the held-out test period:

```bash
python -m src.report --backend template                  # offline, no LLM
pip install anthropic && export ANTHROPIC_API_KEY=...
python -m src.report --backend anthropic --n 5           # Anthropic API
ollama pull llama3.1                                     # local open model
python -m src.report --backend openai --model llama3.1   # any OpenAI-compatible server
python -m src.report --backend gemini --n 5              # Google Gemini (see below)
```

Output: `reports/investigation_report.md` and `reports/cases.json`.

How it stays honest:
- XGBoost's exact TreeSHAP values give the top factors for each transaction.
- The LLM sees only that transaction's JSON (facts, scores, factors), never the true label.
- The prompt forbids inventing facts, and `check_grounding` warns in the report if the text contains a number that is not in the case data. It is a heuristic: it catches invented figures, not invented claims.
- Use `--backend template` as a baseline to show what the LLM adds (or does not add).

### Gemini setup

```bash
pip install -r requirements.txt            # includes the official google-genai SDK
export GEMINI_API_KEY="your-key-here"      # required; never hard-code or commit it
export GEMINI_MODEL="gemini-4-hydrogen"    # optional; this is the default
python -m src.report --backend gemini --n 5
```

- `.env.example` is a template. Copy it to `.env` (git-ignored) and load it with `set -a; source .env; set +a`. The app reads environment variables only.
- Model precedence: `--model` flag, then `GEMINI_MODEL`, then `gemini-4-hydrogen`. If the API reports the model as not found, set `GEMINI_MODEL` to a model your key can use.
- **What is sent to Gemini:** the system prompt plus one transaction case per request (transaction facts, model scores, SHAP factors). Never the dataset. The client refuses prompts over 20,000 characters and anything that is not a single case. The case includes account IDs, so pseudonymise them before using real customer data.
- **Errors:** a missing key or missing SDK stops the run with a clear message. Rate limits (429) and server errors (5xx) are retried with exponential backoff (3 attempts), then raise `RateLimitError` / `LLMAPIError`. Rejected keys raise `LLMAuthError` and are not retried.
- **Offline fallback:** if Gemini fails for a case, `src.report` uses the template explanation for that case and writes a note in the report. After an auth error, or two failures in a row, the remaining cases use the template without more retries. `--backend template` always works with no network or key.
- Tests mock the Gemini SDK, so `pytest` needs no API key and makes no network calls.

## Project layout

```
fraud-detection/
├── data/raw/              # paysim.csv goes here (git-ignored)
├── models/                # trained models (git-ignored)
├── reports/               # metrics, feature importance
├── src/
│   ├── config.py          # paths, split fractions, ensemble weights
│   ├── data.py            # load, validate schema, time-based split
│   ├── features.py        # feature engineering (backward-looking only)
│   ├── models.py          # XGBoost, Random Forest, Isolation Forest, ensemble
│   ├── evaluate.py        # PR-AUC, precision/recall/F1, threshold tuning
│   ├── train.py           # end-to-end training script
│   ├── predict.py         # score transactions with the saved models
│   ├── explain.py         # SHAP top factors -> JSON "cases"
│   ├── llm.py             # backends (template/anthropic/openai/gemini), prompt, grounding check, fallback
│   ├── report.py          # CLI: investigation report for the riskiest transactions
│   ├── make_sample_data.py# synthetic PaySim-shaped data for smoke tests
│   └── api/               # FastAPI backend (reuses saved models, SHAP, LLM, and PostgreSQL)
│       ├── app.py         # FastAPI app factory, lifespan DB & model loader, CORS, error handlers
│       ├── config.py      # env-based API, database URL, and risk category thresholds
│       ├── db.py          # SQLAlchemy engine, URL normalization (local/Neon), session helpers
│       ├── db_models.py   # ORM tables: uploads, transactions, detection_results, investigation_reports
│       ├── exceptions.py  # structured HTTP domain exceptions
│       ├── repository.py  # DB persistence, search/filtering/pagination, cross-upload history queries
│       ├── routes.py      # REST endpoints and Swagger/OpenAPI metadata
│       ├── schemas.py     # Pydantic v2 request/response schemas
│       └── service.py     # upload validation, detection, SHAP, and single-case Gemini calls
├── alembic/               # Database migrations (`alembic upgrade head`)
├── alembic.ini
└── tests/
    ├── test_api.py
    ├── test_db_persistence.py
    ├── test_explain.py
    ├── test_gemini.py
    ├── test_integration.py
    ├── test_pipeline.py
    └── test_training_pipeline.py
```

## FastAPI backend

Start the API after training and saving `models/fraud_models.joblib` (the API loads saved artifacts on startup and never retrains during startup or requests):

```bash
# Train models once if models/fraud_models.joblib does not exist yet
python -m src.make_sample_data --rows 20000
python -m src.train --data data/raw/paysim_sample.csv

# Start the FastAPI server (pass --env-file .env if using Gemini)
uvicorn src.api.app:app --reload --host 127.0.0.1 --port 8000
```

Interactive Swagger documentation is available at `http://127.0.0.1:8000/docs` (ReDoc at `http://127.0.0.1:8000/redoc`).

### PostgreSQL setup (local development & Neon deployment)

1. Set `DATABASE_URL` in `.env` (or your environment):
   - **Local PostgreSQL:** `DATABASE_URL=postgresql+psycopg2://postgres:your-password@localhost:5432/fraudshield`
   - **Neon PostgreSQL:** `DATABASE_URL=postgresql+psycopg2://user:password@ep-example.us-east-2.aws.neon.tech/fraudshield?sslmode=require`
   (`postgres://` and `postgresql://` URLs are normalized automatically for SQLAlchemy + `psycopg2`.)
2. Run database migrations:
   ```bash
   python -m alembic upgrade head
   ```
3. Persistent cross-upload destination history (`dest_prior_txn_count`): during API detection, `repository.get_prior_destination_counts` queries `transactions` from other uploads at strictly earlier `step`s (`step < row.step`) and passes them via `prior_dest_counts` to `score_transactions` / `build_features`. Never counts same-step or future transactions.

### Endpoints

| Method | Path | Purpose |
| :--- | :--- | :--- |
| `GET` | `/health` | API status, DB connectivity, loaded model bundle status, and provenance |
| `POST` | `/api/upload` | Validate `.csv` extension, size, schema, and persist upload + transactions to DB |
| `POST` | `/api/detect` | Score persisted transactions with RF, XGBoost, Isolation Forest, and Fraud Risk Score |
| `GET` | `/api/transactions` | DB-backed paginated, filtered (`risk_category`, `predicted_fraud`, `tx_type`), and searched (`search`) results |
| `GET` | `/api/transactions/{transaction_id}` | Full transaction details, model scores, risk category, and engineered context |
| `GET` | `/api/transactions/{transaction_id}/explanation` | XGBoost TreeSHAP explanation (scoped to XGBoost, persisted to `investigation_reports`) |
| `POST` | `/api/transactions/{transaction_id}/investigate` | Single-transaction Gemini summary (with offline template fallback) persisted to `investigation_reports` |
| `GET` | `/api/transactions/{transaction_id}/investigation` | Retrieve a previously persisted investigation report from DB |
| `GET` | `/api/dashboard/summary` | Aggregate counts, fraud detection percentage, and Low/Medium/High distribution from DB |

### Example workflow

```bash
curl http://127.0.0.1:8000/health
curl -F "file=@data/raw/paysim_sample.csv" http://127.0.0.1:8000/api/upload
curl -X POST http://127.0.0.1:8000/api/detect
curl "http://127.0.0.1:8000/api/transactions?risk_category=High&predicted_fraud=true&page=1&page_size=10"
curl http://127.0.0.1:8000/api/transactions/0/explanation
curl -X POST http://127.0.0.1:8000/api/transactions/0/investigate -H "Content-Type: application/json" -d '{"backend":"gemini"}'
curl http://127.0.0.1:8000/api/dashboard/summary
```

## Design decisions

- **No accuracy metric.** Fraud is ~0.1-0.6% of rows, so "always not fraud" scores 99%+. Reports use PR-AUC, precision, recall and F1.
- **Time-based split.** Train on the earliest 60% of hours, tune thresholds on the next 20%, report on the latest 20%. Random splits leak future patterns.
- **Threshold tuned on validation, reported on test.** Never use 0.5 by default.
- **Class imbalance:** `scale_pos_weight` for XGBoost, `balanced_subsample` for Random Forest. Legit rows in the train split are downsampled for speed; validation and test are untouched.
- **Isolation Forest is unsupervised.** It never sees labels, so it can also flag new fraud patterns on data with no labels.
- **Fraud Risk Score, not a probability.** The ensemble blends two classifier outputs and one rescaled anomaly score (weights in `config.py`). These are different kinds of quantities, so the result ranks transactions but is not a calibrated fraud probability. If the UI needs real probabilities, calibrate on the validation set (isotonic or Platt) and say so.
- **History feature:** `dest_prior_txn_count` counts transactions to the same destination in strictly earlier steps. Rows sharing a step have no reliable order, so they are never counted as history for each other. Tests cover this.

## Scope and caveats

- **Post-transaction detection, not prevention.** Features use post-transaction balances (`newbalanceOrig`, `newbalanceDest`) and the balance-mismatch features built from them. That suits investigation and monitoring of completed transactions. It cannot block a payment before it happens; a pre-authorisation model would have to drop those columns and be retrained.
- **Simulation hours.** PaySim's `step` is a simulated hour, so `hour_of_day` and `is_night` are simulation-hour buckets, not verified real-world clock times. Reports say so.
- **Live systems need a history store.** The CSV pipeline derives history from row order after sorting by step. A live app should keep transaction history in a database (e.g. PostgreSQL) and compute history features from it.
- **Synthetic results are not PaySim results.** Numbers from `make_sample_data` only prove the code runs. Do not quote them in a report.

## Roadmap

- [ ] Week 1: EDA notebook on real PaySim, more features
- [ ] Week 2: tune XGBoost, compare models, threshold/cost analysis (cost of a missed fraud vs. a false alarm)
- [x] Week 3: `src/explain.py` (SHAP top features per transaction) and `src/llm.py` (grounded explanations and investigation reports)
- [ ] Train and evaluate on the full real PaySim dataset (next milestone); compare the ensemble against XGBoost alone with PR-AUC
- [x] Gemini backend in `src/llm.py` (verified with mocked responses only; try it once with a real key)
- [x] FastAPI backend (ML engine as a service, Swagger docs, CSV validation & scoring)
- [x] PostgreSQL (local & Neon) + Alembic migrations for `uploads`, `transactions`, `detection_results`, `investigation_reports`, and cross-upload destination history
- [x] React + Vite + TypeScript + Tailwind CSS + Recharts frontend (`frontend/`)
- [ ] React dashboard
- [ ] Natural-language transaction queries (LLM -> validated read-only SQL)
- [ ] Downloadable PDF reports
- [ ] Deployment

## LLM guardrails to remember

- Feed the LLM only SHAP values and facts from the row. Tell it not to invent reasons.
- Treat generated SQL/pandas as untrusted: allow `SELECT` only, validate, and never `exec` raw model output.

## Notes on the data

PaySim is synthetic, and fraud only occurs in `TRANSFER` and `CASH_OUT` rows. Balance-error features are very strong on it, so expect high scores. Say so in your write-up, and consider also testing on the ULB credit-card or IEEE-CIS datasets to show the approach generalises.
