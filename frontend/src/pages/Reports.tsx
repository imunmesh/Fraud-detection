import { useCallback, useEffect, useState } from "react";
import { Download, Eye, FileText, X } from "lucide-react";
import { Link } from "react-router-dom";
import { getApiErrorMessage } from "../api/client";
import { listReports } from "../api/reports";
import { getTransactionDetail } from "../api/transactions";
import { EmptyState, ErrorBanner, PredictionBadge, RiskBadge } from "../components/common/Badges";
import type { ReportListItem, ReportsListResponse, RiskCategory } from "../types/api";
import { formatAmount, formatDateTime } from "../utils/format";
import { downloadInvestigationPdf } from "../utils/pdf";

export function Reports() {
  const [riskCategory, setRiskCategory] = useState<RiskCategory | "">("");
  const [dateFrom, setDateFrom] = useState("");
  const [dateTo, setDateTo] = useState("");
  const [page, setPage] = useState(1);

  const [data, setData] = useState<ReportsListResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [activeReport, setActiveReport] = useState<ReportListItem | null>(null);
  const [downloadingId, setDownloadingId] = useState<number | null>(null);

  const loadReports = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const resp = await listReports({
        risk_category: riskCategory,
        date_from: dateFrom || undefined,
        date_to: dateTo || undefined,
        page,
        page_size: 20,
      });
      setData(resp);
    } catch (err) {
      setError(getApiErrorMessage(err, "Failed to load saved reports"));
    } finally {
      setLoading(false);
    }
  }, [riskCategory, dateFrom, dateTo, page]);

  useEffect(() => {
    void loadReports();
  }, [loadReports]);

  const handleDownloadPdf = async (report: ReportListItem) => {
    setDownloadingId(report.id);
    try {
      const detail = await getTransactionDetail(report.transaction_id).catch(() => null);
      downloadInvestigationPdf(report, detail);
    } finally {
      setDownloadingId(null);
    }
  };

  return (
    <div className="space-y-4">
      {/* Filters */}
      <div className="panel p-4">
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-4">
          <div>
            <label className="mb-1 block text-[11px] text-slate-400">Risk Category</label>
            <select
              value={riskCategory}
              onChange={(e) => {
                setRiskCategory(e.target.value as RiskCategory | "");
                setPage(1);
              }}
              className="w-full rounded-lg border border-slate-700/80 bg-slate-900/70 px-3 py-2 text-xs text-slate-200 focus:border-cyan-500/60 focus:outline-none"
            >
              <option value="">All Categories</option>
              <option value="High">High</option>
              <option value="Medium">Medium</option>
              <option value="Low">Low</option>
            </select>
          </div>
          <div>
            <label className="mb-1 block text-[11px] text-slate-400">From Date</label>
            <input
              type="date"
              value={dateFrom}
              onChange={(e) => {
                setDateFrom(e.target.value);
                setPage(1);
              }}
              className="w-full rounded-lg border border-slate-700/80 bg-slate-900/70 px-3 py-2 text-xs text-slate-200 focus:border-cyan-500/60 focus:outline-none"
            />
          </div>
          <div>
            <label className="mb-1 block text-[11px] text-slate-400">To Date</label>
            <input
              type="date"
              value={dateTo}
              onChange={(e) => {
                setDateTo(e.target.value);
                setPage(1);
              }}
              className="w-full rounded-lg border border-slate-700/80 bg-slate-900/70 px-3 py-2 text-xs text-slate-200 focus:border-cyan-500/60 focus:outline-none"
            />
          </div>
          <div className="flex items-end">
            <button
              type="button"
              onClick={() => {
                setRiskCategory("");
                setDateFrom("");
                setDateTo("");
                setPage(1);
              }}
              className="w-full rounded-lg border border-slate-700 bg-slate-800/70 px-3 py-2 text-xs font-medium text-slate-200 hover:bg-slate-800"
            >
              Reset Filters
            </button>
          </div>
        </div>
      </div>

      {error && <ErrorBanner message={error} onRetry={() => void loadReports()} />}

      {!loading && data && data.items.length === 0 ? (
        <EmptyState
          icon={FileText}
          title="No saved investigation reports found"
          description="Generate an investigation summary in AI Assistant to save reports to PostgreSQL and export PDFs."
          action={
            <Link
              to="/ai-assistant"
              className="inline-flex items-center gap-2 rounded-lg bg-cyan-500 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-cyan-400"
            >
              Open AI Assistant
            </Link>
          }
        />
      ) : (
        <div className="panel overflow-hidden">
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-800 bg-slate-900/60 text-slate-400">
                <tr>
                  <th className="px-4 py-3">Tx ID</th>
                  <th className="px-4 py-3">Type / Amount</th>
                  <th className="px-4 py-3">Score</th>
                  <th className="px-4 py-3">Risk</th>
                  <th className="px-4 py-3">Status</th>
                  <th className="px-4 py-3">Updated</th>
                  <th className="px-4 py-3 text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {loading && (
                  <tr>
                    <td colSpan={7} className="px-4 py-10 text-center text-slate-400">
                      Loading saved investigation reports...
                    </td>
                  </tr>
                )}
                {!loading &&
                  data?.items.map((rep) => (
                    <tr key={rep.id} className="hover:bg-slate-800/40">
                      <td className="px-4 py-3 font-mono text-cyan-300">#{rep.transaction_id}</td>
                      <td className="px-4 py-3 text-slate-200">
                        {rep.type} · <span className="font-mono">{formatAmount(rep.amount)}</span>
                      </td>
                      <td className="px-4 py-3 font-mono text-slate-100">
                        {rep.fraud_risk_score.toFixed(4)}
                      </td>
                      <td className="px-4 py-3">
                        <RiskBadge category={rep.risk_category} />
                      </td>
                      <td className="px-4 py-3">
                        <span className="rounded border border-slate-700 bg-slate-800/80 px-2 py-0.5 font-mono text-[11px] text-slate-200">
                          {rep.backend_used ?? "template"}
                          {rep.fallback_used ? " (fallback)" : ""}
                        </span>
                      </td>
                      <td className="px-4 py-3 text-slate-400">{formatDateTime(rep.updated_at)}</td>
                      <td className="px-4 py-3 text-right">
                        <div className="inline-flex items-center gap-2">
                          <button
                            type="button"
                            onClick={() => setActiveReport(rep)}
                            className="inline-flex items-center gap-1 rounded-md border border-slate-700 bg-slate-800/70 px-2.5 py-1 text-[11px] text-slate-200 hover:border-slate-600"
                          >
                            <Eye className="h-3 w-3" /> View
                          </button>
                          <button
                            type="button"
                            disabled={downloadingId === rep.id}
                            onClick={() => void handleDownloadPdf(rep)}
                            className="inline-flex items-center gap-1 rounded-md border border-cyan-500/40 bg-cyan-500/15 px-2.5 py-1 text-[11px] font-medium text-cyan-200 hover:bg-cyan-500/25 disabled:opacity-50"
                          >
                            <Download className="h-3 w-3" />
                            {downloadingId === rep.id ? "Building..." : "PDF"}
                          </button>
                        </div>
                      </td>
                    </tr>
                  ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Report Detail Modal */}
      {activeReport && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4">
          <div className="panel max-h-[85vh] w-full max-w-2xl overflow-y-auto p-6 shadow-2xl">
            <div className="flex items-start justify-between gap-3 border-b border-slate-800 pb-3">
              <div>
                <h3 className="font-mono text-base font-semibold text-slate-100">
                  Investigation Report — Tx #{activeReport.transaction_id}
                </h3>
                <p className="mt-0.5 text-xs text-slate-400">
                  {activeReport.type} · {formatAmount(activeReport.amount)} · {formatDateTime(activeReport.updated_at)}
                </p>
              </div>
              <button
                type="button"
                onClick={() => setActiveReport(null)}
                className="rounded-md p-1 text-slate-400 hover:bg-slate-800 hover:text-slate-100"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            <div className="mt-4 space-y-4 text-xs">
              <div className="flex flex-wrap items-center gap-2">
                <RiskBadge category={activeReport.risk_category} />
                <PredictionBadge flagged={activeReport.predicted_fraud} />
                <span className="font-mono text-slate-300">
                  Risk Score: {activeReport.fraud_risk_score.toFixed(4)}
                </span>
              </div>

              <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-3.5 whitespace-pre-wrap text-slate-200">
                {activeReport.summary}
              </div>

              <div>
                <p className="mb-1.5 font-semibold text-slate-200">XGBoost SHAP Top Factors</p>
                <p className="mb-2 text-[11px] text-slate-400">{activeReport.scope_note}</p>
                <div className="space-y-1.5">
                  {activeReport.top_factors.map((f) => (
                    <div key={f.feature} className="flex justify-between rounded bg-slate-900/50 px-3 py-1.5">
                      <span className="font-mono text-slate-300">
                        {f.feature} ({f.value})
                      </span>
                      <span className={`font-mono ${f.shap >= 0 ? "text-rose-300" : "text-emerald-300"}`}>
                        {f.shap >= 0 ? `+${f.shap.toFixed(4)}` : f.shap.toFixed(4)}
                      </span>
                    </div>
                  ))}
                </div>
              </div>

              <div className="flex justify-end gap-2 pt-2">
                <Link
                  to={`/transactions/${activeReport.transaction_id}`}
                  className="rounded-lg border border-slate-700 px-3 py-1.5 text-slate-200 hover:bg-slate-800"
                >
                  Open Transaction Details
                </Link>
                <button
                  type="button"
                  onClick={() => void handleDownloadPdf(activeReport)}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-cyan-500 px-3.5 py-1.5 font-semibold text-slate-950 hover:bg-cyan-400"
                >
                  <Download className="h-3.5 w-3.5" /> Download PDF
                </button>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
