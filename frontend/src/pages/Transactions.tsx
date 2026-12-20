import { useCallback, useEffect, useState } from "react";
import {
  Activity,
  ArrowDownUp,
  ChevronLeft,
  ChevronRight,
  Eye,
  Search,
  UploadCloud,
} from "lucide-react";
import { Link, useSearchParams } from "react-router-dom";
import { getApiErrorMessage } from "../api/client";
import { listTransactions } from "../api/transactions";
import { EmptyState, ErrorBanner, PredictionBadge, RiskBadge } from "../components/common/Badges";
import { useAppContext } from "../context/AppContext";
import type { PaginatedTransactionsResponse, RiskCategory } from "../types/api";
import { formatAmount, formatInteger } from "../utils/format";

const TX_TYPES = ["", "CASH_OUT", "TRANSFER", "PAYMENT", "CASH_IN", "DEBIT"] as const;

export function Transactions() {
  const { selectedUploadId, preferences } = useAppContext();
  const [searchParams, setSearchParams] = useSearchParams();

  const [searchInput, setSearchInput] = useState(searchParams.get("search") ?? "");
  const [riskCategory, setRiskCategory] = useState<RiskCategory | "">(
    (searchParams.get("risk_category") as RiskCategory) || ""
  );
  const [txType, setTxType] = useState(searchParams.get("tx_type") ?? "");
  const [predictedFraud, setPredictedFraud] = useState<string>(
    searchParams.get("predicted_fraud") ?? ""
  );
  const [sortBy, setSortBy] = useState<"fraud_risk_score" | "amount" | "step" | "transaction_id">(
    "fraud_risk_score"
  );
  const [order, setOrder] = useState<"asc" | "desc">("desc");
  const [page, setPage] = useState(1);

  const [data, setData] = useState<PaginatedTransactionsResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const paramSearch = searchParams.get("search") ?? "";
    setSearchInput(paramSearch);
    const paramFraud = searchParams.get("predicted_fraud") ?? "";
    setPredictedFraud(paramFraud);
    setPage(1);
  }, [searchParams]);

  const fetchRows = useCallback(async () => {
    if (!selectedUploadId) {
      setData(null);
      setLoading(false);
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const resp = await listTransactions({
        upload_id: selectedUploadId,
        risk_category: riskCategory,
        predicted_fraud:
          predictedFraud === "true" ? true : predictedFraud === "false" ? false : null,
        tx_type: txType || undefined,
        search: searchInput.trim() || undefined,
        page,
        page_size: preferences.defaultPageSize,
        sort_by: sortBy,
        order,
      });
      setData(resp);
    } catch (err) {
      setError(getApiErrorMessage(err, "Failed to query transactions"));
    } finally {
      setLoading(false);
    }
  }, [
    selectedUploadId,
    riskCategory,
    predictedFraud,
    txType,
    searchInput,
    page,
    preferences.defaultPageSize,
    sortBy,
    order,
  ]);

  useEffect(() => {
    void fetchRows();
  }, [fetchRows]);

  const toggleSort = (col: "fraud_risk_score" | "amount") => {
    if (sortBy === col) {
      setOrder((prev) => (prev === "desc" ? "asc" : "desc"));
    } else {
      setSortBy(col);
      setOrder("desc");
    }
    setPage(1);
  };

  if (!selectedUploadId && !loading) {
    return (
      <EmptyState
        icon={Activity}
        title="No scored transactions to monitor"
        description="Upload a PaySim CSV and run detection first to filter, sort, and inspect transactions."
        action={
          <Link
            to="/upload"
            className="inline-flex items-center gap-2 rounded-lg bg-cyan-500 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-cyan-400"
          >
            <UploadCloud className="h-4 w-4" />
            Upload CSV
          </Link>
        }
      />
    );
  }

  return (
    <div className="space-y-4">
      {/* Filter Toolbar */}
      <div className="panel p-4">
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-5">
          <div className="relative lg:col-span-2">
            <Search className="pointer-events-none absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-slate-400" />
            <input
              type="text"
              value={searchInput}
              onChange={(e) => {
                setSearchInput(e.target.value);
                setPage(1);
              }}
              placeholder="Search Transaction ID, Origin, or Destination..."
              className="w-full rounded-lg border border-slate-700/80 bg-slate-900/70 py-2 pl-9 pr-3 text-xs text-slate-100 placeholder-slate-500 focus:border-cyan-500/60 focus:outline-none"
            />
          </div>

          <select
            aria-label="Filter by transaction type"
            value={txType}
            onChange={(e) => {
              setTxType(e.target.value);
              setPage(1);
            }}
            className="rounded-lg border border-slate-700/80 bg-slate-900/70 px-3 py-2 text-xs text-slate-200 focus:border-cyan-500/60 focus:outline-none"
          >
            <option value="">All Types</option>
            {TX_TYPES.filter(Boolean).map((t) => (
              <option key={t} value={t}>
                {t}
              </option>
            ))}
          </select>

          <select
            aria-label="Filter by risk category"
            value={riskCategory}
            onChange={(e) => {
              setRiskCategory(e.target.value as RiskCategory | "");
              setPage(1);
            }}
            className="rounded-lg border border-slate-700/80 bg-slate-900/70 px-3 py-2 text-xs text-slate-200 focus:border-cyan-500/60 focus:outline-none"
          >
            <option value="">All Risk Categories</option>
            <option value="High">High Risk</option>
            <option value="Medium">Medium Risk</option>
            <option value="Low">Low Risk</option>
          </select>

          <select
            aria-label="Filter by predicted fraud"
            value={predictedFraud}
            onChange={(e) => {
              const val = e.target.value;
              setPredictedFraud(val);
              setPage(1);
              if (val) setSearchParams({ predicted_fraud: val });
              else setSearchParams({});
            }}
            className="rounded-lg border border-slate-700/80 bg-slate-900/70 px-3 py-2 text-xs text-slate-200 focus:border-cyan-500/60 focus:outline-none"
          >
            <option value="">All Predictions</option>
            <option value="true">Predicted Fraud</option>
            <option value="false">Not Flagged</option>
          </select>
        </div>
      </div>

      {error && <ErrorBanner message={error} onRetry={() => void fetchRows()} />}

      {/* Table */}
      <div className="panel overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-800 bg-slate-900/60 text-slate-400">
              <tr>
                <th className="px-4 py-3">Transaction ID</th>
                <th className="px-4 py-3">Type</th>
                <th className="px-4 py-3">
                  <button
                    type="button"
                    onClick={() => toggleSort("amount")}
                    className="inline-flex items-center gap-1 hover:text-slate-100"
                  >
                    Amount <ArrowDownUp className="h-3 w-3" />
                  </button>
                </th>
                <th className="px-4 py-3">Origin Account</th>
                <th className="px-4 py-3">Destination Account</th>
                <th className="px-4 py-3">
                  <button
                    type="button"
                    onClick={() => toggleSort("fraud_risk_score")}
                    className="inline-flex items-center gap-1 hover:text-slate-100"
                  >
                    Fraud Risk Score <ArrowDownUp className="h-3 w-3" />
                  </button>
                </th>
                <th className="px-4 py-3">Risk Category</th>
                <th className="px-4 py-3">Prediction</th>
                <th className="px-4 py-3 text-right">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60">
              {loading && (
                <tr>
                  <td colSpan={9} className="px-4 py-10 text-center text-slate-400">
                    Querying PostgreSQL transaction records...
                  </td>
                </tr>
              )}
              {!loading && data && data.items.length === 0 && (
                <tr>
                  <td colSpan={9} className="px-4 py-10 text-center text-slate-400">
                    No transactions match the selected filters.
                  </td>
                </tr>
              )}
              {!loading &&
                data?.items.map((tx) => (
                  <tr
                    key={tx.transaction_id}
                    className="transition hover:bg-slate-800/40"
                  >
                    <td
                      className={`px-4 font-mono text-cyan-300 ${
                        preferences.compactTables ? "py-2" : "py-3"
                      }`}
                    >
                      #{tx.transaction_id}
                    </td>
                    <td className="px-4 text-slate-200">{tx.type}</td>
                    <td className="px-4 font-mono text-slate-100">{formatAmount(tx.amount)}</td>
                    <td className="px-4 font-mono text-[11px] text-slate-300">{tx.nameOrig}</td>
                    <td className="px-4 font-mono text-[11px] text-slate-300">{tx.nameDest}</td>
                    <td className="px-4 font-mono font-semibold text-slate-100">
                      {tx.fraud_risk_score.toFixed(4)}
                    </td>
                    <td className="px-4">
                      <RiskBadge category={tx.risk_category} />
                    </td>
                    <td className="px-4">
                      <PredictionBadge flagged={tx.predicted_fraud} />
                    </td>
                    <td className="px-4 text-right">
                      <Link
                        to={`/transactions/${tx.transaction_id}`}
                        className="inline-flex items-center gap-1 rounded-md border border-slate-700 bg-slate-800/70 px-2.5 py-1 text-[11px] font-medium text-slate-200 transition hover:border-cyan-500/40 hover:text-cyan-200"
                      >
                        <Eye className="h-3 w-3" />
                        Details
                      </Link>
                    </td>
                  </tr>
                ))}
            </tbody>
          </table>
        </div>

        {/* Server-side Pagination Footer */}
        {data && data.total > 0 && (
          <div className="flex flex-col items-center justify-between gap-3 border-t border-slate-800/80 px-4 py-3 text-xs text-slate-400 sm:flex-row">
            <span>
              Showing page <strong className="text-slate-200">{data.page}</strong> of{" "}
              <strong className="text-slate-200">{data.total_pages}</strong> (
              <strong className="text-slate-200">{formatInteger(data.total)}</strong> matching transactions)
            </span>
            <div className="flex items-center gap-2">
              <button
                type="button"
                disabled={page <= 1}
                onClick={() => setPage((p) => Math.max(1, p - 1))}
                className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-slate-200 hover:bg-slate-800 disabled:cursor-not-allowed disabled:opacity-40"
              >
                <ChevronLeft className="h-3.5 w-3.5" />
                Prev
              </button>
              <button
                type="button"
                disabled={page >= data.total_pages}
                onClick={() => setPage((p) => Math.min(data.total_pages, p + 1))}
                className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-slate-200 hover:bg-slate-800 disabled:cursor-not-allowed disabled:opacity-40"
              >
                Next
                <ChevronRight className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
