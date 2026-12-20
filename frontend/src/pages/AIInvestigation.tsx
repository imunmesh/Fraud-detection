import { useCallback, useEffect, useState } from "react";
import {
  AlertTriangle,
  Bot,
  CheckCircle2,
  Download,
  Info,
  Loader2,
  RefreshCw,
  ShieldAlert,
  Sparkles,
  UploadCloud,
} from "lucide-react";
import { Link, useSearchParams } from "react-router-dom";
import { getApiErrorMessage } from "../api/client";
import { getSavedInvestigation, investigateTransaction } from "../api/investigations";
import { listReports } from "../api/reports";
import { getTransactionDetail, listTransactions } from "../api/transactions";
import { EmptyState, ErrorBanner, PredictionBadge, RiskBadge } from "../components/common/Badges";
import { useAppContext } from "../context/AppContext";
import type {
  InvestigationResponse,
  LLMBackend,
  ReportListItem,
  TransactionDetailResponse,
  TransactionPrediction,
} from "../types/api";
import { formatAmount, formatDateTime, parseInvestigationMarkdown } from "../utils/format";
import { downloadInvestigationPdf } from "../utils/pdf";

export function AIInvestigation() {
  const { selectedUploadId, preferences } = useAppContext();
  const [searchParams, setSearchParams] = useSearchParams();

  const [candidates, setCandidates] = useState<TransactionPrediction[]>([]);
  const [selectedTxId, setSelectedTxId] = useState<number | null>(() => {
    const q = Number(searchParams.get("tx"));
    return Number.isInteger(q) && q > 0 ? q : null;
  });
  const [backend, setBackend] = useState<LLMBackend>(preferences.defaultBackend);

  const [detail, setDetail] = useState<TransactionDetailResponse | null>(null);
  const [result, setResult] = useState<InvestigationResponse | null>(null);
  const [previousReports, setPreviousReports] = useState<ReportListItem[]>([]);

  const [loadingList, setLoadingList] = useState(true);
  const [generating, setGenerating] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadWorkspace = useCallback(async () => {
    if (!selectedUploadId) {
      setCandidates([]);
      setPreviousReports([]);
      setLoadingList(false);
      return;
    }
    setLoadingList(true);
    setError(null);
    try {
      const [suspRes, allTopRes, repRes] = await Promise.all([
        listTransactions({
          upload_id: selectedUploadId,
          predicted_fraud: true,
          page: 1,
          page_size: 50,
          sort_by: "fraud_risk_score",
          order: "desc",
        }),
        listTransactions({
          upload_id: selectedUploadId,
          page: 1,
          page_size: 20,
          sort_by: "fraud_risk_score",
          order: "desc",
        }),
        listReports({ page: 1, page_size: 10 }),
      ]);

      const merged = suspRes.items.length > 0 ? suspRes.items : allTopRes.items;
      setCandidates(merged);
      setPreviousReports(repRes.items);

      setSelectedTxId((prev) => {
        if (prev && merged.some((m) => m.transaction_id === prev)) return prev;
        const fromParam = Number(searchParams.get("tx"));
        if (Number.isInteger(fromParam) && fromParam > 0) return fromParam;
        return merged[0]?.transaction_id ?? null;
      });
    } catch (err) {
      setError(getApiErrorMessage(err, "Failed to load suspicious transactions"));
    } finally {
      setLoadingList(false);
    }
  }, [selectedUploadId, searchParams]);

  useEffect(() => {
    void loadWorkspace();
  }, [loadWorkspace]);

  // Load detail & any saved investigation when selectedTxId changes
  useEffect(() => {
    if (!selectedTxId) {
      setDetail(null);
      setResult(null);
      return;
    }
    let cancelled = false;
    const loadSelected = async () => {
      try {
        const det = await getTransactionDetail(selectedTxId);
        if (!cancelled) setDetail(det);
      } catch {
        if (!cancelled) setDetail(null);
      }
      try {
        const saved = await getSavedInvestigation(selectedTxId);
        if (!cancelled) setResult(saved);
      } catch {
        if (!cancelled) setResult(null);
      }
    };
    void loadSelected();
    return () => {
      cancelled = true;
    };
  }, [selectedTxId]);

  const handleGenerate = async () => {
    if (!selectedTxId) return;
    setGenerating(true);
    setError(null);
    try {
      const resp = await investigateTransaction(selectedTxId, { backend, top_k: 5 });
      setResult(resp);
      const reps = await listReports({ page: 1, page_size: 10 });
      setPreviousReports(reps.items);
    } catch (err) {
      setError(getApiErrorMessage(err, "Failed to generate AI investigation"));
    } finally {
      setGenerating(false);
    }
  };

  if (!selectedUploadId && !loadingList) {
    return (
      <EmptyState
        icon={Bot}
        title="No transaction batch ready for AI investigation"
        description="Upload a PaySim CSV and run detection first, then select any suspicious transaction to run grounded Gemini analysis."
        action={
          <Link
            to="/upload"
            className="inline-flex items-center gap-2 rounded-lg bg-cyan-500 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-cyan-400"
          >
            <UploadCloud className="h-4 w-4" /> Upload Dataset
          </Link>
        }
      />
    );
  }

  const parsed = result ? parseInvestigationMarkdown(result.summary) : null;

  const handleDownloadPdf = () => {
    if (!result || !detail) return;
    const syntheticReportItem: ReportListItem = {
      id: result.transaction_id,
      transaction_id: result.transaction_id,
      upload_id: result.upload_id,
      step: detail.step,
      type: detail.type,
      amount: detail.amount,
      nameOrig: detail.nameOrig,
      nameDest: detail.nameDest,
      fraud_risk_score: detail.fraud_risk_score,
      risk_category: detail.risk_category,
      predicted_fraud: detail.predicted_fraud,
      backend_requested: result.backend_requested,
      backend_used: result.backend_used,
      fallback_used: result.fallback_used,
      fallback_reason: result.fallback_reason,
      summary: result.summary,
      grounding_warnings: result.grounding_warnings,
      top_factors: result.case_sent_to_llm.top_factors ?? [],
      scope_note:
        "These SHAP contributions explain the XGBoost model's log-odds output only, not the entire ensemble.",
      created_at: new Date().toISOString(),
      updated_at: new Date().toISOString(),
    };
    downloadInvestigationPdf(syntheticReportItem, detail);
  };

  return (
    <div className="space-y-6">
      {/* Control Bar */}
      <div className="panel p-5">
        <div className="flex flex-col gap-4 lg:flex-row lg:items-end lg:justify-between">
          <div className="grid flex-1 grid-cols-1 gap-3 sm:grid-cols-2">
            <div>
              <label className="mb-1.5 block text-xs font-medium text-slate-300">
                Select Suspicious Transaction
              </label>
              <select
                value={selectedTxId ?? ""}
                onChange={(e) => {
                  const id = Number(e.target.value);
                  setSelectedTxId(Number.isInteger(id) && id > 0 ? id : null);
                  if (id > 0) setSearchParams({ tx: String(id) });
                }}
                className="w-full rounded-lg border border-slate-700/80 bg-slate-900/70 px-3 py-2 text-xs text-slate-100 focus:border-cyan-500/60 focus:outline-none"
              >
                {candidates.map((tx) => (
                  <option key={tx.transaction_id} value={tx.transaction_id}>
                    #{tx.transaction_id} · {tx.type} · {formatAmount(tx.amount)} · Risk{" "}
                    {tx.fraud_risk_score.toFixed(3)} ({tx.risk_category})
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label className="mb-1.5 block text-xs font-medium text-slate-300">
                Explainer Backend
              </label>
              <select
                value={backend}
                onChange={(e) => setBackend(e.target.value as LLMBackend)}
                className="w-full rounded-lg border border-slate-700/80 bg-slate-900/70 px-3 py-2 text-xs text-slate-100 focus:border-cyan-500/60 focus:outline-none"
              >
                <option value="gemini">Google Gemini (with automatic offline template fallback)</option>
                <option value="template">Offline Template (deterministic, zero network)</option>
              </select>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            <button
              type="button"
              disabled={!selectedTxId || generating}
              onClick={() => void handleGenerate()}
              className="inline-flex items-center gap-2 rounded-lg bg-cyan-500 px-4 py-2 text-xs font-semibold text-slate-950 transition hover:bg-cyan-400 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {generating ? (
                <Loader2 className="h-4 w-4 animate-spin" />
              ) : (
                <Sparkles className="h-4 w-4" />
              )}
              {generating ? "Generating..." : result ? "Regenerate Investigation" : "Generate Investigation"}
            </button>

            {result && detail && (
              <button
                type="button"
                onClick={handleDownloadPdf}
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800/80 px-3 py-2 text-xs font-medium text-slate-200 hover:bg-slate-800"
              >
                <Download className="h-3.5 w-3.5" />
                Download PDF
              </button>
            )}
          </div>
        </div>

        <p className="mt-3 text-[11px] text-slate-400">
          Privacy &amp; Grounding Guardrail: Only the selected single-transaction JSON case (facts, model scores, and
          XGBoost SHAP factors) is sent to Gemini — never the full CSV dataset and never ground-truth labels.
        </p>
      </div>

      {error && <ErrorBanner title="Investigation Failed" message={error} onRetry={() => void handleGenerate()} />}

      {generating && (
        <div className="panel flex items-center gap-3 p-5 text-xs text-cyan-200">
          <Loader2 className="h-4 w-4 animate-spin text-cyan-400" />
          <span>Sending single-transaction SHAP case to {backend} and verifying numeric grounding...</span>
        </div>
      )}

      {/* Split View: Model Evidence vs AI-Generated Suggestions */}
      {detail && (
        <div className="grid grid-cols-1 gap-4 xl:grid-cols-5">
          {/* Left: Model-Generated Evidence (2 cols) */}
          <div className="panel space-y-4 p-5 xl:col-span-2">
            <div className="flex items-center justify-between">
              <div>
                <span className="rounded bg-sky-500/15 px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wider text-sky-300">
                  ML Model Evidence
                </span>
                <h3 className="mt-1.5 font-mono text-sm font-semibold text-slate-100">
                  Transaction #{detail.transaction_id}
                </h3>
              </div>
              <div className="flex flex-col items-end gap-1">
                <RiskBadge category={detail.risk_category} />
                <PredictionBadge flagged={detail.predicted_fraud} />
              </div>
            </div>

            <dl className="grid grid-cols-2 gap-2.5 border-y border-slate-800 py-3 text-xs">
              <div>
                <dt className="text-slate-400">Type / Step</dt>
                <dd className="font-mono text-slate-200">
                  {detail.type} · Step {detail.step}
                </dd>
              </div>
              <div>
                <dt className="text-slate-400">Amount</dt>
                <dd className="font-mono font-semibold text-slate-100">{formatAmount(detail.amount)}</dd>
              </div>
              <div>
                <dt className="text-slate-400">Fraud Risk Score</dt>
                <dd className="font-mono font-semibold text-rose-300">
                  {detail.fraud_risk_score.toFixed(4)}
                </dd>
              </div>
              <div>
                <dt className="text-slate-400">XGB / RF / IF</dt>
                <dd className="font-mono text-[11px] text-slate-300">
                  {detail.xgb_prob.toFixed(3)} / {detail.rf_prob.toFixed(3)} / {detail.anomaly_score.toFixed(3)}
                </dd>
              </div>
            </dl>

            {result?.case_sent_to_llm?.top_factors && (
              <div>
                <p className="mb-2 text-xs font-semibold text-slate-200">
                  XGBoost SHAP Reasons for Flag
                </p>
                <div className="space-y-2">
                  {result.case_sent_to_llm.top_factors.map((f) => (
                    <div
                      key={f.feature}
                      className="rounded-lg border border-slate-800 bg-slate-900/50 p-2.5 text-xs"
                    >
                      <div className="flex items-center justify-between">
                        <span className="font-mono text-slate-200">{f.feature}</span>
                        <span
                          className={`font-mono font-semibold ${
                            f.shap >= 0 ? "text-rose-300" : "text-emerald-300"
                          }`}
                        >
                          {f.shap >= 0 ? `+${f.shap.toFixed(4)}` : f.shap.toFixed(4)}
                        </span>
                      </div>
                      <p className="mt-0.5 text-[11px] text-slate-400">
                        {f.meaning} · value: <span className="font-mono text-slate-300">{f.value}</span>
                      </p>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>

          {/* Right: AI-Generated Investigation Output (3 cols) */}
          <div className="panel space-y-4 p-5 xl:col-span-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <span className="rounded bg-purple-500/15 px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wider text-purple-300">
                  AI-Generated Investigative Guidance
                </span>
                <h3 className="mt-1.5 text-sm font-semibold text-slate-100">
                  Investigation Summary &amp; Recommendations
                </h3>
              </div>

              {result && (
                <div className="flex items-center gap-2 text-xs">
                  <span className="rounded-md border border-slate-700 bg-slate-800/80 px-2.5 py-1 font-mono text-[11px] text-slate-200">
                    backend: {result.backend_used}
                  </span>
                  <button
                    type="button"
                    onClick={() => void handleGenerate()}
                    disabled={generating}
                    className="inline-flex items-center gap-1 rounded-md border border-slate-700 px-2 py-1 text-[11px] text-slate-300 hover:bg-slate-800"
                  >
                    <RefreshCw className="h-3 w-3" /> Retry
                  </button>
                </div>
              )}
            </div>

            {!result && !generating && (
              <div className="rounded-xl border border-dashed border-slate-700/80 bg-slate-900/40 p-8 text-center text-xs text-slate-400">
                Click <strong className="text-slate-200">Generate Investigation</strong> to analyze Transaction #
                {detail.transaction_id} and persist the report to PostgreSQL.
              </div>
            )}

            {result && (
              <div className="space-y-4">
                {result.fallback_used && (
                  <div className="flex items-start gap-2.5 rounded-lg border border-amber-500/35 bg-amber-500/10 p-3 text-xs text-amber-200">
                    <Info className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
                    <div>
                      <p className="font-semibold">Offline Template Fallback Used</p>
                      <p className="mt-0.5 text-amber-200/80">{result.fallback_reason}</p>
                    </div>
                  </div>
                )}

                {result.grounding_warnings.length > 0 ? (
                  <div className="flex items-start gap-2.5 rounded-lg border border-amber-500/35 bg-amber-500/10 p-3 text-xs text-amber-200">
                    <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
                    <span>
                      Grounding check flagged numbers not found in case JSON:{" "}
                      <strong className="font-mono">{result.grounding_warnings.join(", ")}</strong>
                    </span>
                  </div>
                ) : (
                  <div className="flex items-center gap-2 rounded-lg border border-emerald-500/25 bg-emerald-500/10 px-3 py-2 text-xs text-emerald-200">
                    <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-400" />
                    <span>All numbers in the investigation summary are grounded in the transaction case JSON.</span>
                  </div>
                )}

                {parsed && (
                  <div className="space-y-4 text-xs leading-relaxed">
                    <div className="rounded-lg border border-slate-800 bg-slate-900/50 p-3.5">
                      <p className="mb-1 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                        Summary
                      </p>
                      <p className="text-slate-200">{parsed.summary || result.summary}</p>
                    </div>

                    {parsed.keyIndicators.length > 0 && (
                      <div>
                        <p className="mb-1.5 flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-rose-300">
                          <ShieldAlert className="h-3.5 w-3.5" /> Suspicious Indicators
                        </p>
                        <ul className="space-y-1.5 text-slate-300">
                          {parsed.keyIndicators.map((item, i) => (
                            <li key={i} className="rounded-md bg-slate-900/50 px-3 py-1.5">
                              • {item}
                            </li>
                          ))}
                        </ul>
                      </div>
                    )}

                    {parsed.mitigatingSignals.length > 0 && (
                      <div>
                        <p className="mb-1.5 text-[11px] font-semibold uppercase tracking-wider text-emerald-300">
                          Mitigating Signals
                        </p>
                        <ul className="space-y-1.5 text-slate-300">
                          {parsed.mitigatingSignals.map((item, i) => (
                            <li key={i} className="rounded-md bg-slate-900/50 px-3 py-1.5">
                              • {item}
                            </li>
                          ))}
                        </ul>
                      </div>
                    )}

                    {parsed.nextSteps.length > 0 && (
                      <div>
                        <p className="mb-1.5 text-[11px] font-semibold uppercase tracking-wider text-cyan-300">
                          Recommended Investigation Steps
                        </p>
                        <ul className="space-y-1.5 text-slate-300">
                          {parsed.nextSteps.map((item, i) => (
                            <li key={i} className="rounded-md bg-slate-900/50 px-3 py-1.5">
                              • {item}
                            </li>
                          ))}
                        </ul>
                      </div>
                    )}
                  </div>
                )}

                <p className="text-[11px] text-slate-500">
                  Note: AI summaries interpret ML model outputs only and never alter predictions or constitute proof of fraud.
                </p>
              </div>
            )}
          </div>
        </div>
      )}

      {/* Previous Investigation Reports */}
      <div className="panel p-5">
        <div className="mb-3 flex items-center justify-between">
          <h3 className="text-sm font-semibold text-slate-100">Previous Saved Investigation Reports</h3>
          <Link to="/reports" className="text-xs text-cyan-400 hover:text-cyan-300">
            Manage all reports
          </Link>
        </div>
        {previousReports.length === 0 ? (
          <p className="text-xs text-slate-400">No saved investigation reports in PostgreSQL yet.</p>
        ) : (
          <div className="grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-3">
            {previousReports.map((rep) => (
              <button
                key={rep.id}
                type="button"
                onClick={() => {
                  setSelectedTxId(rep.transaction_id);
                  setSearchParams({ tx: String(rep.transaction_id) });
                }}
                className="rounded-lg border border-slate-800 bg-slate-900/50 p-3 text-left transition hover:border-cyan-500/40"
              >
                <div className="flex items-center justify-between text-xs">
                  <span className="font-mono text-cyan-300">Tx #{rep.transaction_id}</span>
                  <RiskBadge category={rep.risk_category} />
                </div>
                <p className="mt-1 text-[11px] text-slate-400">
                  {rep.type} · {formatAmount(rep.amount)} · {rep.backend_used}
                </p>
                <p className="mt-1.5 line-clamp-2 text-xs text-slate-300">{rep.summary}</p>
                <p className="mt-1.5 text-[10px] text-slate-500">{formatDateTime(rep.updated_at)}</p>
              </button>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
