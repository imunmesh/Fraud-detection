import { useCallback, useEffect, useState } from "react";
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  Cpu,
  Database,
  FileSpreadsheet,
  Percent,
  ShieldAlert,
  UploadCloud,
} from "lucide-react";
import { Link } from "react-router-dom";
import { getApiErrorMessage } from "../api/client";
import { getDashboardAnalytics, getDashboardSummary } from "../api/dashboard";
import { listReports } from "../api/reports";
import { listTransactions } from "../api/transactions";
import { DashboardCharts } from "../components/charts/DashboardCharts";
import { EmptyState, ErrorBanner, PredictionBadge, RiskBadge } from "../components/common/Badges";
import { KpiCard } from "../components/dashboard/KpiCard";
import { useAppContext } from "../context/AppContext";
import type {
  DashboardAnalyticsResponse,
  DashboardSummaryResponse,
  ReportListItem,
  TransactionPrediction,
} from "../types/api";
import { formatAmount, formatBytes, formatDateTime, formatInteger } from "../utils/format";

export function Dashboard() {
  const { health, selectedUploadId } = useAppContext();

  const [summary, setSummary] = useState<DashboardSummaryResponse | null>(null);
  const [analytics, setAnalytics] = useState<DashboardAnalyticsResponse | null>(null);
  const [suspiciousTxs, setSuspiciousTxs] = useState<TransactionPrediction[]>([]);
  const [highestRiskTxs, setHighestRiskTxs] = useState<TransactionPrediction[]>([]);
  const [recentReports, setRecentReports] = useState<ReportListItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadDashboard = useCallback(async () => {
    if (!selectedUploadId) {
      setSummary(null);
      setAnalytics(null);
      setSuspiciousTxs([]);
      setHighestRiskTxs([]);
      setRecentReports([]);
      setLoading(false);
      setError(null);
      return;
    }

    setLoading(true);
    setError(null);
    try {
      const [sum, ana, susp, highest, reps] = await Promise.all([
        getDashboardSummary(selectedUploadId),
        getDashboardAnalytics(selectedUploadId),
        listTransactions({
          upload_id: selectedUploadId,
          predicted_fraud: true,
          page: 1,
          page_size: 5,
          sort_by: "step",
          order: "desc",
        }),
        listTransactions({
          upload_id: selectedUploadId,
          page: 1,
          page_size: 5,
          sort_by: "fraud_risk_score",
          order: "desc",
        }),
        listReports({ upload_id: selectedUploadId, page: 1, page_size: 5 }),
      ]);
      setSummary(sum);
      setAnalytics(ana);
      setSuspiciousTxs(susp.items);
      setHighestRiskTxs(highest.items);
      setRecentReports(reps.items);
    } catch (err) {
      setError(getApiErrorMessage(err, "Failed to load dashboard metrics"));
    } finally {
      setLoading(false);
    }
  }, [selectedUploadId]);

  useEffect(() => {
    void loadDashboard();
  }, [loadDashboard]);

  if (!loading && !selectedUploadId) {
    return (
      <div className="space-y-6">
        <EmptyState
          icon={UploadCloud}
          title="No detected transaction batch yet"
          description="Upload a PaySim-format CSV file and run detection to populate real KPI metrics, Recharts visualizations, SHAP explanations, and Gemini investigation reports."
          action={
            <Link
              to="/upload"
              className="inline-flex items-center gap-2 rounded-lg bg-cyan-500 px-4 py-2 text-xs font-semibold text-slate-950 transition hover:bg-cyan-400"
            >
              <UploadCloud className="h-4 w-4" />
              Upload Dataset
            </Link>
          }
        />
      </div>
    );
  }

  return (
    <div className="space-y-6">
      {error && <ErrorBanner message={error} onRetry={() => void loadDashboard()} />}

      {loading && (
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
          {[0, 1, 2, 3].map((idx) => (
            <div key={idx} className="panel h-24 animate-pulse bg-slate-900/60" />
          ))}
        </div>
      )}

      {!loading && summary && analytics && (
        <>
          {/* KPI Cards */}
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
            <KpiCard
              label="Total Transactions"
              value={formatInteger(summary.total_transactions)}
              sublabel={`Avg Fraud Risk Score: ${summary.average_fraud_risk_score.toFixed(4)}`}
              icon={Activity}
              tone="info"
            />
            <KpiCard
              label="Suspicious Transactions"
              value={formatInteger(summary.suspicious_transactions)}
              sublabel="Flagged by ensemble threshold"
              icon={ShieldAlert}
              tone="danger"
            />
            <KpiCard
              label="High Risk Transactions"
              value={formatInteger(summary.high_risk_transactions)}
              sublabel={`${summary.risk_distribution.High.percentage.toFixed(2)}% of batch`}
              icon={AlertTriangle}
              tone="warning"
            />
            <KpiCard
              label="Fraud Detection Rate"
              value={`${summary.fraud_detection_percentage.toFixed(2)}%`}
              sublabel="Post-transaction detection"
              icon={Percent}
              tone="default"
            />
          </div>

          {/* 4 Recharts Charts */}
          <DashboardCharts summary={summary} analytics={analytics} />

          {/* Recent Suspicious & Highest-Risk Tables */}
          <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
            <div className="panel overflow-hidden">
              <div className="flex items-center justify-between border-b border-slate-800/80 px-4 py-3">
                <div>
                  <h3 className="text-sm font-semibold text-slate-100">Recent Suspicious Transactions</h3>
                  <p className="text-xs text-slate-400">Latest flagged rows by simulation step</p>
                </div>
                <Link
                  to="/transactions?predicted_fraud=true"
                  className="inline-flex items-center gap-1 text-xs font-medium text-cyan-400 hover:text-cyan-300"
                >
                  View all <ArrowRight className="h-3.5 w-3.5" />
                </Link>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="border-b border-slate-800/80 bg-slate-900/50 text-slate-400">
                    <tr>
                      <th className="px-4 py-2.5">ID</th>
                      <th className="px-4 py-2.5">Type</th>
                      <th className="px-4 py-2.5">Amount</th>
                      <th className="px-4 py-2.5">Score</th>
                      <th className="px-4 py-2.5">Risk</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/60">
                    {suspiciousTxs.length === 0 ? (
                      <tr>
                        <td colSpan={5} className="px-4 py-6 text-center text-slate-400">
                          No transactions flagged as predicted fraud in this batch.
                        </td>
                      </tr>
                    ) : (
                      suspiciousTxs.map((tx) => (
                        <tr key={tx.transaction_id} className="hover:bg-slate-800/40">
                          <td className="px-4 py-2.5 font-mono">
                            <Link to={`/transactions/${tx.transaction_id}`} className="text-cyan-300 hover:underline">
                              #{tx.transaction_id}
                            </Link>
                          </td>
                          <td className="px-4 py-2.5 text-slate-200">{tx.type}</td>
                          <td className="px-4 py-2.5 font-mono text-slate-200">{formatAmount(tx.amount)}</td>
                          <td className="px-4 py-2.5 font-mono text-slate-200">{tx.fraud_risk_score.toFixed(4)}</td>
                          <td className="px-4 py-2.5">
                            <RiskBadge category={tx.risk_category} />
                          </td>
                        </tr>
                      ))
                    )}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="panel overflow-hidden">
              <div className="flex items-center justify-between border-b border-slate-800/80 px-4 py-3">
                <div>
                  <h3 className="text-sm font-semibold text-slate-100">Highest-Risk Transactions</h3>
                  <p className="text-xs text-slate-400">Top Fraud Risk Scores in current batch</p>
                </div>
                <Link
                  to="/transactions"
                  className="inline-flex items-center gap-1 text-xs font-medium text-cyan-400 hover:text-cyan-300"
                >
                  Explorer <ArrowRight className="h-3.5 w-3.5" />
                </Link>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="border-b border-slate-800/80 bg-slate-900/50 text-slate-400">
                    <tr>
                      <th className="px-4 py-2.5">ID</th>
                      <th className="px-4 py-2.5">Origin → Dest</th>
                      <th className="px-4 py-2.5">Score</th>
                      <th className="px-4 py-2.5">Prediction</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/60">
                    {highestRiskTxs.map((tx) => (
                      <tr key={tx.transaction_id} className="hover:bg-slate-800/40">
                        <td className="px-4 py-2.5 font-mono">
                          <Link to={`/transactions/${tx.transaction_id}`} className="text-cyan-300 hover:underline">
                            #{tx.transaction_id}
                          </Link>
                        </td>
                        <td className="px-4 py-2.5 font-mono text-[11px] text-slate-300">
                          {tx.nameOrig} → {tx.nameDest}
                        </td>
                        <td className="px-4 py-2.5 font-mono text-slate-200">{tx.fraud_risk_score.toFixed(4)}</td>
                        <td className="px-4 py-2.5">
                          <PredictionBadge flagged={tx.predicted_fraud} />
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>

          {/* Bottom 3-column summary: Recent Investigations, Model Status, Latest Upload */}
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
            <div className="panel p-4">
              <div className="mb-3 flex items-center justify-between">
                <h3 className="text-sm font-semibold text-slate-100">Recent Investigations</h3>
                <Link to="/reports" className="text-xs text-cyan-400 hover:text-cyan-300">
                  All reports
                </Link>
              </div>
              {recentReports.length === 0 ? (
                <p className="text-xs text-slate-400">
                  No AI investigation reports saved for this batch yet. Open any transaction or visit AI Assistant.
                </p>
              ) : (
                <div className="space-y-2.5">
                  {recentReports.map((rep) => (
                    <Link
                      key={rep.id}
                      to={`/transactions/${rep.transaction_id}`}
                      className="block rounded-lg border border-slate-800/80 bg-slate-900/50 p-2.5 transition hover:border-slate-700"
                    >
                      <div className="flex items-center justify-between text-xs">
                        <span className="font-mono text-cyan-300">Tx #{rep.transaction_id}</span>
                        <RiskBadge category={rep.risk_category} />
                      </div>
                      <p className="mt-1 line-clamp-2 text-[11px] text-slate-400">{rep.summary}</p>
                    </Link>
                  ))}
                </div>
              )}
            </div>

            <div className="panel p-4">
              <div className="mb-3 flex items-center gap-2">
                <Cpu className="h-4 w-4 text-cyan-400" />
                <h3 className="text-sm font-semibold text-slate-100">Model Status Panel</h3>
              </div>
              <dl className="space-y-2 text-xs">
                <div className="flex justify-between">
                  <dt className="text-slate-400">Loaded Models</dt>
                  <dd className="font-mono text-slate-200">{health?.loaded_models.join(", ") || "—"}</dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-slate-400">Dataset Source</dt>
                  <dd className="font-mono text-slate-200">{health?.model_metadata?.dataset_source ?? "—"}</dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-slate-400">Training Rows</dt>
                  <dd className="font-mono text-slate-200">
                    {health?.model_metadata?.dataset_row_count
                      ? formatInteger(health.model_metadata.dataset_row_count)
                      : "—"}
                  </dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-slate-400">Ensemble Threshold</dt>
                  <dd className="font-mono text-slate-200">
                    {health?.thresholds?.ensemble !== undefined ? health.thresholds.ensemble.toFixed(4) : "—"}
                  </dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-slate-400">Database Backend</dt>
                  <dd className="inline-flex items-center gap-1 font-mono text-emerald-300">
                    <Database className="h-3 w-3" />
                    {health?.database_backend ?? "—"}
                  </dd>
                </div>
              </dl>
            </div>

            <div className="panel p-4">
              <div className="mb-3 flex items-center gap-2">
                <FileSpreadsheet className="h-4 w-4 text-cyan-400" />
                <h3 className="text-sm font-semibold text-slate-100">Latest Upload Information</h3>
              </div>
              <dl className="space-y-2 text-xs">
                <div className="flex justify-between gap-2">
                  <dt className="text-slate-400">Filename</dt>
                  <dd className="truncate font-mono text-slate-200">{analytics.upload.filename}</dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-slate-400">Size / Rows</dt>
                  <dd className="font-mono text-slate-200">
                    {formatBytes(analytics.upload.size_bytes)} · {formatInteger(analytics.upload.row_count)}
                  </dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-slate-400">Step Range</dt>
                  <dd className="font-mono text-slate-200">
                    {analytics.upload.step_range.min_step} – {analytics.upload.step_range.max_step}
                  </dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-slate-400">Total Volume</dt>
                  <dd className="font-mono text-slate-200">{formatAmount(analytics.upload.total_amount)}</dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-slate-400">Uploaded At</dt>
                  <dd className="text-slate-200">{formatDateTime(analytics.upload.uploaded_at)}</dd>
                </div>
              </dl>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
