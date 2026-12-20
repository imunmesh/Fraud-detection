# FraudShield AI — Frontend

React + Vite + TypeScript + Tailwind CSS + Recharts frontend for the FraudShield AI post-transaction fraud detection and investigation platform.

## Setup

1. Install dependencies:
   ```bash
   npm install
   ```

2. Configure the backend API URL in `.env` (copy from `.env.example`):
   ```env
   VITE_API_BASE_URL=http://127.0.0.1:8000
   ```
   Do **not** place Gemini or PostgreSQL credentials in frontend environment variables; those remain strictly on the FastAPI backend.

3. Start the development server:
   ```bash
   npm run dev
   ```
   Open `http://127.0.0.1:5173`.

4. Build for production:
   ```bash
   npm run build
   ```

## Backend Connectivity

Ensure the FastAPI backend (`uvicorn src.api.app:app --env-file .env --host 127.0.0.1 --port 8000`) is running with `FRAUDSHIELD_CORS_ORIGINS` allowing `http://127.0.0.1:5173` / `http://localhost:5173`.

### Main User Journey
1. **Upload Dataset** (`/upload`): Drag-and-drop a PaySim CSV, validate schema, persist rows to PostgreSQL, and trigger ML ensemble scoring.
2. **Overview Dashboard** (`/`): Inspect real KPIs, Recharts Risk Distribution, Transaction Volume by Step, Fraud vs Legitimate split, and Risk Score histogram.
3. **Transaction Monitoring** (`/transactions`): Search, filter by type/risk/prediction, sort, and paginate via backend SQL queries.
4. **Transaction Details** (`/transactions/:transactionId`): View balance movement, model scores, and XGBoost TreeSHAP feature contributions (scoped explicitly to XGBoost).
5. **AI Assistant** (`/ai-assistant`): Run grounded Gemini (or offline template fallback) single-transaction investigations persisted to PostgreSQL.
6. **Reports** (`/reports`): Filter saved investigation reports by date and risk category, inspect details, and export PDF reports.
7. **Settings** (`/settings`): Manage analyst preferences and inspect `/health` model provenance, dataset SHA-256, and thresholds.
