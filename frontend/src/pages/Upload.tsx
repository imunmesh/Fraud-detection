import { useRef, useState, type DragEvent } from "react";
import {
  ArrowRight,
  CheckCircle2,
  FileSpreadsheet,
  Loader2,
  Play,
  ShieldCheck,
  UploadCloud,
} from "lucide-react";
import { useNavigate } from "react-router-dom";
import { getApiErrorMessage } from "../api/client";
import { runFraudDetection, uploadCsvFile } from "../api/uploads";
import { ErrorBanner } from "../components/common/Badges";
import { useAppContext } from "../context/AppContext";
import type { DetectResponse, UploadSummaryResponse } from "../types/api";
import { formatAmount, formatBytes, formatInteger } from "../utils/format";

const MAX_CLIENT_BYTES = 50 * 1024 * 1024;

export function Upload() {
  const navigate = useNavigate();
  const { setSelectedUploadId, refreshSystemState } = useAppContext();
  const inputRef = useRef<HTMLInputElement | null>(null);

  const [file, setFile] = useState<File | null>(null);
  const [dragging, setDragging] = useState(false);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [stage, setStage] = useState<"idle" | "uploading" | "uploaded" | "detecting" | "complete">("idle");
  const [error, setError] = useState<string | null>(null);
  const [uploadSummary, setUploadSummary] = useState<UploadSummaryResponse | null>(null);
  const [detectResult, setDetectResult] = useState<DetectResponse | null>(null);

  const handleSelectFile = (candidate: File | null) => {
    setError(null);
    setUploadSummary(null);
    setDetectResult(null);
    setUploadProgress(0);
    setStage("idle");
    if (!candidate) {
      setFile(null);
      return;
    }
    if (!candidate.name.toLowerCase().endsWith(".csv")) {
      setError("Invalid file type. Please select a .csv transaction file.");
      return;
    }
    if (candidate.size === 0) {
      setError("The selected CSV file is empty.");
      return;
    }
    if (candidate.size > MAX_CLIENT_BYTES) {
      setError(`File exceeds maximum upload size of ${formatBytes(MAX_CLIENT_BYTES)}.`);
      return;
    }
    setFile(candidate);
  };

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragging(false);
    const dropped = e.dataTransfer.files?.[0] ?? null;
    handleSelectFile(dropped);
  };

  const handleUploadAndDetect = async () => {
    if (!file) return;
    setError(null);
    setDetectResult(null);
    try {
      setStage("uploading");
      setUploadProgress(5);
      const summary = await uploadCsvFile(file, (pct) => setUploadProgress(pct));
      setUploadSummary(summary);
      setSelectedUploadId(summary.upload_id);
      setStage("uploaded");

      setStage("detecting");
      const detection = await runFraudDetection(summary.upload_id);
      setDetectResult(detection);
      setStage("complete");
      await refreshSystemState();
    } catch (err) {
      setError(getApiErrorMessage(err, "Upload or detection failed"));
      setStage(uploadSummary ? "uploaded" : "idle");
    }
  };

  return (
    <div className="space-y-6">
      <div className="panel p-6">
        <div className="mb-4 flex flex-col gap-1">
          <h2 className="text-base font-semibold text-slate-100">Upload PaySim Transaction CSV</h2>
          <p className="text-xs text-slate-400">
            Required columns:{" "}
            <code className="font-mono text-slate-300">
              step, type, amount, nameOrig, oldbalanceOrg, newbalanceOrig, nameDest, oldbalanceDest, newbalanceDest
            </code>
          </p>
        </div>

        {/* Dropzone */}
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={handleDrop}
          onClick={() => inputRef.current?.click()}
          className={`flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed px-6 py-10 text-center transition ${
            dragging
              ? "border-cyan-400 bg-cyan-500/10"
              : "border-slate-700/80 bg-slate-900/40 hover:border-slate-600 hover:bg-slate-900/70"
          }`}
        >
          <input
            ref={inputRef}
            type="file"
            accept=".csv,text/csv"
            className="hidden"
            onChange={(e) => handleSelectFile(e.target.files?.[0] ?? null)}
          />
          <div className="mb-3 flex h-12 w-12 items-center justify-center rounded-xl border border-slate-700 bg-slate-800/80 text-cyan-400">
            <UploadCloud className="h-6 w-6" />
          </div>
          <p className="text-sm font-medium text-slate-200">
            {file ? file.name : "Drag and drop your CSV file here, or click to browse"}
          </p>
          <p className="mt-1 text-xs text-slate-400">
            {file
              ? `Selected size: ${formatBytes(file.size)} · Ready for schema validation and ML scoring`
              : "Supports PaySim CSV batches up to 50 MB"}
          </p>
        </div>

        {/* Progress & Actions */}
        {file && (
          <div className="mt-4 space-y-3">
            {(stage === "uploading" || stage === "detecting" || uploadProgress > 0) && (
              <div className="space-y-1.5">
                <div className="flex items-center justify-between text-xs">
                  <span className="text-slate-300">
                    {stage === "uploading"
                      ? `Uploading CSV (${uploadProgress}%)...`
                      : stage === "detecting"
                      ? "Running XGBoost, Random Forest, Isolation Forest & cross-upload history scoring..."
                      : stage === "complete"
                      ? "Upload and fraud detection complete"
                      : "CSV validated and stored in PostgreSQL"}
                  </span>
                  <span className="font-mono text-cyan-300">
                    {stage === "detecting" ? "Scoring..." : `${uploadProgress}%`}
                  </span>
                </div>
                <div className="h-2 w-full overflow-hidden rounded-full bg-slate-800">
                  <div
                    className={`h-full transition-all duration-300 ${
                      stage === "detecting" ? "animate-pulse bg-amber-400" : "bg-cyan-400"
                    }`}
                    style={{ width: `${stage === "detecting" ? 100 : uploadProgress}%` }}
                  />
                </div>
              </div>
            )}

            <div className="flex flex-wrap items-center gap-3">
              <button
                type="button"
                disabled={stage === "uploading" || stage === "detecting"}
                onClick={() => void handleUploadAndDetect()}
                className="inline-flex items-center gap-2 rounded-lg bg-cyan-500 px-4 py-2 text-xs font-semibold text-slate-950 transition hover:bg-cyan-400 disabled:cursor-not-allowed disabled:opacity-50"
              >
                {stage === "uploading" || stage === "detecting" ? (
                  <Loader2 className="h-4 w-4 animate-spin" />
                ) : (
                  <Play className="h-4 w-4" />
                )}
                {stage === "uploading"
                  ? "Uploading..."
                  : stage === "detecting"
                  ? "Detecting Fraud..."
                  : "Upload & Run Detection"}
              </button>

              {detectResult && (
                <button
                  type="button"
                  onClick={() => navigate("/transactions")}
                  className="inline-flex items-center gap-2 rounded-lg border border-emerald-500/40 bg-emerald-500/15 px-4 py-2 text-xs font-semibold text-emerald-200 transition hover:bg-emerald-500/25"
                >
                  Open Transaction Monitoring
                  <ArrowRight className="h-4 w-4" />
                </button>
              )}
            </div>
          </div>
        )}
      </div>

      {error && <ErrorBanner title="Upload / Detection Error" message={error} />}

      {/* Summaries */}
      {(uploadSummary || detectResult) && (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
          {uploadSummary && (
            <div className="panel p-5">
              <div className="mb-3 flex items-center gap-2 text-emerald-300">
                <FileSpreadsheet className="h-4 w-4" />
                <h3 className="text-sm font-semibold text-slate-100">Dataset Upload Summary</h3>
              </div>
              <dl className="space-y-2 text-xs">
                <div className="flex justify-between gap-2">
                  <dt className="text-slate-400">Upload ID</dt>
                  <dd className="font-mono text-slate-200">{uploadSummary.upload_id}</dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-slate-400">Filename</dt>
                  <dd className="font-mono text-slate-200">{uploadSummary.filename}</dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-slate-400">Rows Validated</dt>
                  <dd className="font-mono text-slate-200">{formatInteger(uploadSummary.row_count)}</dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-slate-400">Step Range</dt>
                  <dd className="font-mono text-slate-200">
                    {uploadSummary.step_range.min_step} – {uploadSummary.step_range.max_step}
                  </dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-slate-400">Total Amount</dt>
                  <dd className="font-mono text-slate-200">{formatAmount(uploadSummary.total_amount)}</dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-slate-400">Ground Truth Column</dt>
                  <dd className="text-slate-200">
                    {uploadSummary.has_ground_truth_label ? "Present (isFraud)" : "Not included"}
                  </dd>
                </div>
              </dl>
              <div className="mt-3 flex flex-wrap gap-1.5">
                {Object.entries(uploadSummary.transaction_types).map(([type, count]) => (
                  <span
                    key={type}
                    className="rounded-md border border-slate-700/80 bg-slate-800/70 px-2 py-0.5 font-mono text-[11px] text-slate-300"
                  >
                    {type}: {formatInteger(count)}
                  </span>
                ))}
              </div>
            </div>
          )}

          {detectResult && (
            <div className="panel p-5">
              <div className="mb-3 flex items-center gap-2 text-cyan-300">
                <ShieldCheck className="h-4 w-4" />
                <h3 className="text-sm font-semibold text-slate-100">Detection Results</h3>
              </div>
              <dl className="space-y-2 text-xs">
                <div className="flex justify-between">
                  <dt className="text-slate-400">Processed Transactions</dt>
                  <dd className="font-mono text-slate-200">{formatInteger(detectResult.total_transactions)}</dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-slate-400">Predicted Fraud (Flagged)</dt>
                  <dd className="font-mono font-semibold text-rose-300">
                    {formatInteger(detectResult.suspicious_transactions)}
                  </dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-slate-400">High Risk (&ge; 0.70)</dt>
                  <dd className="font-mono text-amber-300">
                    {formatInteger(detectResult.high_risk_transactions)}
                  </dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-slate-400">Ensemble Decision Threshold</dt>
                  <dd className="font-mono text-slate-200">
                    {detectResult.thresholds_used.ensemble?.toFixed(4) ?? "—"}
                  </dd>
                </div>
              </dl>
              <div className="mt-4 flex items-center gap-2 rounded-lg border border-emerald-500/25 bg-emerald-500/10 p-3 text-xs text-emerald-200">
                <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-400" />
                <span>Results persisted to PostgreSQL. Ready to explore and investigate.</span>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
