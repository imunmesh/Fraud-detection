import { useCallback, useEffect, useState } from "react";
import { Bot, Eye, FileText, SearchCheck, UploadCloud } from "lucide-react";
import { Link } from "react-router-dom";
import { getApiErrorMessage } from "../api/client";
import { listReports } from "../api/reports";
import { listTransactions } from "../api/transactions";
import { EmptyState, ErrorBanner, PredictionBadge, RiskBadge } from "../components/common/Badges";
import { useAppContext } from "../context/AppContext";
import type { ReportListItem, TransactionPrediction } from "../types/api";
import { formatAmount } from "../utils/format";

export function Investigations() {
  const { selectedUploadId } = useAppContext();
  const [queueFilter, setQueueFilter] = useState<"flagged" | "high">("flagged");
  const [items, setItems] = useState<TransactionPrediction[]>([]);
  const [reportsMap, setReportsMap] = useState<Record<number, ReportListItem>>({});
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadQueue = useCallback(async () => {
    if (!selectedUploadId) {
      setItems([]);
      setLoading(false);
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const [txRes, repRes] = await Promise.all([
        listTransactions({
          upload_id: selectedUploadId,
          predicted_fraud: queueFilter === "flagged" ? true : null,
          risk_category: queueFilter === "high" ? "High" : "",
          page: 1,
          page_size: 50,
          sort_by: "fraud_risk_score",
          order: "desc",
        }),
        listReports({ upload_id: selectedUploadId, page: 1, page_size: 200 }),
      ]);
      setItems(txRes.items);
      const map: Record<number, ReportListItem> = {};
      for (const r of repRes.items) {
        map[r.transaction_id] = r;
      }
      setReportsMap(map);
    } catch (err) {
      setError(getApiErrorMessage(err, "Failed to load investigation queue"));
    } finally {
      setLoading(false);
    }
  }, [selectedUploadId, queueFilter]);

  useEffect(() => {
    void loadQueue();
  }, [loadQueue]);

  if (!selectedUploadId && !loading) {
    return (
      <EmptyState
        icon={SearchCheck}
        title="No active investigation queue"
        description="Upload and score a transaction dataset first to triage suspicious cases."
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

  return (
    <div className="space-y-4">
      <div className="panel flex flex-wrap items-center justify-between gap-3 p-4">
        <div>
          <h2 className="text-sm font-semibold text-slate-100">Suspicious Case Queue</h2>
          <p className="text-xs text-slate-400">
            Prioritized by Fraud Risk Score for SHAP review and Gemini AI investigation
          </p>
        </div>
        <div className="flex rounded-lg border border-slate-800 bg-slate-900/70 p-1 text-xs">
          <button
            type="button"
            onClick={() => setQueueFilter("flagged")}
            className={`rounded-md px-3 py-1.5 font-medium transition ${
              queueFilter === "flagged" ? "bg-cyan-500/15 text-cyan-300" : "text-slate-400 hover:text-slate-200"
            }`}
          >
            Predicted Fraud
          </button>
          <button
            type="button"
            onClick={() => setQueueFilter("high")}
            className={`rounded-md px-3 py-1.5 font-medium transition ${
              queueFilter === "high" ? "bg-cyan-500/15 text-cyan-300" : "text-slate-400 hover:text-slate-200"
            }`}
          >
            High Risk (&ge; 0.70)
          </button>
        </div>
      </div>

      {error && <ErrorBanner message={error} onRetry={() => void loadQueue()} />}

      <div className="panel overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-800 bg-slate-900/60 text-slate-400">
              <tr>
                <th className="px-4 py-3">Tx ID</th>
                <th className="px-4 py-3">Type</th>
                <th className="px-4 py-3">Amount</th>
                <th className="px-4 py-3">Accounts</th>
                <th className="px-4 py-3">Score</th>
                <th className="px-4 py-3">Risk</th>
                <th className="px-4 py-3">Prediction</th>
                <th className="px-4 py-3">AI Report Status</th>
                <th className="px-4 py-3 text-right">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60">
              {loading && (
                <tr>
                  <td colSpan={9} className="px-4 py-10 text-center text-slate-400">
                    Loading investigation queue...
                  </td>
                </tr>
              )}
              {!loading && items.length === 0 && (
                <tr>
                  <td colSpan={9} className="px-4 py-10 text-center text-slate-400">
                    No cases in this queue filter.
                  </td>
                </tr>
              )}
              {!loading &&
                items.map((tx) => {
                  const rep = reportsMap[tx.transaction_id];
                  return (
                    <tr key={tx.transaction_id} className="hover:bg-slate-800/40">
                      <td className="px-4 py-3 font-mono text-cyan-300">#{tx.transaction_id}</td>
                      <td className="px-4 py-3 text-slate-200">{tx.type}</td>
                      <td className="px-4 py-3 font-mono text-slate-100">{formatAmount(tx.amount)}</td>
                      <td className="px-4 py-3 font-mono text-[11px] text-slate-300">
                        {tx.nameOrig} → {tx.nameDest}
                      </td>
                      <td className="px-4 py-3 font-mono font-semibold text-slate-100">
                        {tx.fraud_risk_score.toFixed(4)}
                      </td>
                      <td className="px-4 py-3">
                        <RiskBadge category={tx.risk_category} />
                      </td>
                      <td className="px-4 py-3">
                        <PredictionBadge flagged={tx.predicted_fraud} />
                      </td>
                      <td className="px-4 py-3">
                        {rep ? (
                          <span className="inline-flex items-center gap-1 rounded-md border border-emerald-500/30 bg-emerald-500/10 px-2 py-0.5 text-[11px] text-emerald-300">
                            <FileText className="h-3 w-3" />
                            Saved ({rep.backend_used})
                          </span>
                        ) : (
                          <span className="text-[11px] text-slate-500">Not investigated</span>
                        )}
                      </td>
                      <td className="px-4 py-3 text-right">
                        <div className="inline-flex items-center gap-2">
                          <Link
                            to={`/transactions/${tx.transaction_id}`}
                            className="inline-flex items-center gap-1 rounded-md border border-slate-700 bg-slate-800/70 px-2.5 py-1 text-[11px] text-slate-200 hover:border-slate-600"
                          >
                            <Eye className="h-3 w-3" /> Details
                          </Link>
                          <Link
                            to={`/ai-assistant?tx=${tx.transaction_id}`}
                            className="inline-flex items-center gap-1 rounded-md border border-cyan-500/40 bg-cyan-500/15 px-2.5 py-1 text-[11px] font-medium text-cyan-200 hover:bg-cyan-500/25"
                          >
                            <Bot className="h-3 w-3" /> Investigate
                          </Link>
                        </div>
                      </td>
                    </tr>
                  );
                })}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
