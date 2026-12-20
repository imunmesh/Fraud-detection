import { useCallback, useEffect, useState } from "react";
import { ArrowLeft, Bot, Info, ShieldAlert } from "lucide-react";
import { Link, useNavigate, useParams } from "react-router-dom";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { getApiErrorMessage } from "../api/client";
import { getTransactionDetail, getTransactionExplanation } from "../api/transactions";
import { ErrorBanner, PredictionBadge, RiskBadge } from "../components/common/Badges";
import type { TransactionDetailResponse, TransactionExplanationResponse } from "../types/api";
import { formatAmount } from "../utils/format";

const TOOLTIP_STYLE = {
  backgroundColor: "#0b101b",
  borderColor: "rgba(148,163,184,0.25)",
  borderRadius: "8px",
  fontSize: "12px",
  color: "#e2e8f0",
};

export function TransactionDetails() {
  const { transactionId } = useParams();
  const navigate = useNavigate();
  const txId = Number(transactionId);

  const [detail, setDetail] = useState<TransactionDetailResponse | null>(null);
  const [explanation, setExplanation] = useState<TransactionExplanationResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadData = useCallback(async () => {
    if (!Number.isInteger(txId) || txId < 0) {
      setError("Invalid transaction ID.");
      setLoading(false);
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const [det, exp] = await Promise.all([
        getTransactionDetail(txId),
        getTransactionExplanation(txId, 8),
      ]);
      setDetail(det);
      setExplanation(exp);
    } catch (err) {
      setError(getApiErrorMessage(err, "Failed to load transaction details"));
    } finally {
      setLoading(false);
    }
  }, [txId]);

  useEffect(() => {
    void loadData();
  }, [loadData]);

  if (loading) {
    return <div className="panel p-8 text-center text-xs text-slate-400">Loading transaction & TreeSHAP values...</div>;
  }

  if (error || !detail) {
    return (
      <div className="space-y-4">
        <ErrorBanner message={error ?? "Transaction not found."} onRetry={() => void loadData()} />
        <Link to="/transactions" className="inline-flex items-center gap-1.5 text-xs text-cyan-400 hover:underline">
          <ArrowLeft className="h-3.5 w-3.5" /> Back to Transaction Monitoring
        </Link>
      </div>
    );
  }

  const modelScoresData = [
    { name: "XGBoost Prob", score: detail.xgb_prob, fill: "#38bdf8" },
    { name: "Random Forest Prob", score: detail.rf_prob, fill: "#818cf8" },
    { name: "IF Anomaly (Not Prob)", score: detail.anomaly_score, fill: "#f59e0b" },
    { name: "Ensemble Risk Score", score: detail.fraud_risk_score, fill: "#f43f5e" },
  ];

  const balanceMovementData = [
    { account: "Sender", Before: detail.oldbalanceOrg, After: detail.newbalanceOrig },
    { account: "Receiver", Before: detail.oldbalanceDest, After: detail.newbalanceDest },
  ];

  const shapChartData = (explanation?.top_factors ?? []).map((f) => ({
    feature: f.feature,
    shap: f.shap,
    meaning: f.meaning,
  }));

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <Link
            to="/transactions"
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700/80 bg-slate-900/70 px-3 py-1.5 text-xs text-slate-300 hover:bg-slate-800"
          >
            <ArrowLeft className="h-3.5 w-3.5" />
            Back
          </Link>
          <div>
            <h2 className="font-mono text-base font-semibold text-slate-100">
              Transaction #{detail.transaction_id}
            </h2>
            <p className="text-xs text-slate-400">
              Simulation Step {detail.step}
              {explanation ? ` · Upload ${explanation.upload_id.slice(0, 10)}…` : ""}
            </p>
          </div>
        </div>

        <button
          type="button"
          onClick={() => navigate(`/ai-assistant?tx=${detail.transaction_id}`)}
          className="inline-flex items-center gap-2 rounded-lg bg-cyan-500 px-4 py-2 text-xs font-semibold text-slate-950 transition hover:bg-cyan-400"
        >
          <Bot className="h-4 w-4" />
          Open AI Investigation
        </button>
      </div>

      {/* Transaction Info + Fraud Assessment */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <div className="panel p-5">
          <h3 className="mb-3 text-sm font-semibold text-slate-100">Transaction Information</h3>
          <dl className="grid grid-cols-2 gap-3 text-xs">
            <div>
              <dt className="text-slate-400">Transaction Type</dt>
              <dd className="mt-0.5 font-medium text-slate-100">{detail.type}</dd>
            </div>
            <div>
              <dt className="text-slate-400">Amount</dt>
              <dd className="mt-0.5 font-mono font-semibold text-slate-100">{formatAmount(detail.amount)}</dd>
            </div>
            <div>
              <dt className="text-slate-400">Origin Account</dt>
              <dd className="mt-0.5 font-mono text-slate-200">{detail.nameOrig}</dd>
            </div>
            <div>
              <dt className="text-slate-400">Destination Account</dt>
              <dd className="mt-0.5 font-mono text-slate-200">{detail.nameDest}</dd>
            </div>
            <div>
              <dt className="text-slate-400">Sender Balance (Old → New)</dt>
              <dd className="mt-0.5 font-mono text-slate-200">
                {formatAmount(detail.oldbalanceOrg)} → {formatAmount(detail.newbalanceOrig)}
              </dd>
            </div>
            <div>
              <dt className="text-slate-400">Receiver Balance (Old → New)</dt>
              <dd className="mt-0.5 font-mono text-slate-200">
                {formatAmount(detail.oldbalanceDest)} → {formatAmount(detail.newbalanceDest)}
              </dd>
            </div>
            <div>
              <dt className="text-slate-400">Simulation Step</dt>
              <dd className="mt-0.5 font-mono text-slate-200">
                Step {detail.step} (Hour bucket {detail.engineered_context.hour_of_day ?? "—"})
              </dd>
            </div>
            <div>
              <dt className="text-slate-400">Prior Dest History (Strictly Earlier Steps)</dt>
              <dd className="mt-0.5 font-mono text-slate-200">
                {detail.engineered_context.dest_prior_txn_count ?? 0} txn(s)
              </dd>
            </div>
          </dl>
        </div>

        <div className="panel p-5">
          <div className="mb-3 flex items-center justify-between">
            <h3 className="text-sm font-semibold text-slate-100">Fraud Assessment</h3>
            <div className="flex items-center gap-2">
              <RiskBadge category={detail.risk_category} />
              <PredictionBadge flagged={detail.predicted_fraud} />
            </div>
          </div>

          {/* Risk Score Indicator */}
          <div className="mb-4 rounded-lg border border-slate-800 bg-slate-900/60 p-3">
            <div className="flex items-center justify-between text-xs">
              <span className="text-slate-400">Ensemble Fraud Risk Score (Ranking Score)</span>
              <span className="font-mono text-lg font-bold text-slate-100">
                {detail.fraud_risk_score.toFixed(4)}
              </span>
            </div>
            <div className="mt-2 h-2.5 w-full overflow-hidden rounded-full bg-slate-800">
              <div
                className={`h-full ${
                  detail.risk_category === "High"
                    ? "bg-rose-500"
                    : detail.risk_category === "Medium"
                    ? "bg-amber-400"
                    : "bg-emerald-400"
                }`}
                style={{ width: `${Math.min(100, Math.round(detail.fraud_risk_score * 100))}%` }}
              />
            </div>
          </div>

          <div className="grid grid-cols-3 gap-2.5 text-xs">
            <div className="rounded-lg border border-slate-800/80 bg-slate-900/40 p-2.5">
              <p className="text-[11px] text-slate-400">XGBoost Score</p>
              <p className="mt-1 font-mono text-sm font-semibold text-sky-300">{detail.xgb_prob.toFixed(4)}</p>
            </div>
            <div className="rounded-lg border border-slate-800/80 bg-slate-900/40 p-2.5">
              <p className="text-[11px] text-slate-400">Random Forest</p>
              <p className="mt-1 font-mono text-sm font-semibold text-indigo-300">{detail.rf_prob.toFixed(4)}</p>
            </div>
            <div className="rounded-lg border border-slate-800/80 bg-slate-900/40 p-2.5">
              <p className="text-[11px] text-slate-400">IF Anomaly Score</p>
              <p className="mt-1 font-mono text-sm font-semibold text-amber-300">
                {detail.anomaly_score.toFixed(4)}
              </p>
            </div>
          </div>
          <p className="mt-2 text-[11px] text-slate-400">
            Note: Isolation Forest outputs a rescaled anomaly score in [0, 1], not a probability.
          </p>
        </div>
      </div>

      {/* Model Score Comparison & Balance Movement Charts */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <div className="panel p-4">
          <h3 className="mb-1 text-sm font-semibold text-slate-100">Model Score Comparison</h3>
          <p className="mb-3 text-xs text-slate-400">Individual classifier outputs vs Fraud Risk Score</p>
          <div className="h-56">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={modelScoresData} margin={{ top: 8, right: 12, left: -12, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" vertical={false} />
                <XAxis dataKey="name" stroke="#94a3b8" fontSize={10} />
                <YAxis domain={[0, 1]} stroke="#94a3b8" fontSize={11} />
                <Tooltip contentStyle={TOOLTIP_STYLE} />
                <Bar dataKey="score" radius={[6, 6, 0, 0]}>
                  {modelScoresData.map((entry) => (
                    <Cell key={entry.name} fill={entry.fill} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="panel p-4">
          <h3 className="mb-1 text-sm font-semibold text-slate-100">Balance Movement Visualization</h3>
          <p className="mb-3 text-xs text-slate-400">Pre- vs post-transaction balances (sender & receiver)</p>
          <div className="h-56">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={balanceMovementData} margin={{ top: 8, right: 12, left: 4, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" vertical={false} />
                <XAxis dataKey="account" stroke="#94a3b8" fontSize={12} />
                <YAxis stroke="#94a3b8" fontSize={10} />
                <Tooltip contentStyle={TOOLTIP_STYLE} />
                <Bar dataKey="Before" fill="#38bdf8" radius={[4, 4, 0, 0]} />
                <Bar dataKey="After" fill="#a855f7" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* XGBoost TreeSHAP Explainability */}
      {explanation && (
        <div className="panel p-5">
          <div className="mb-4 flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
            <div>
              <h3 className="flex items-center gap-2 text-sm font-semibold text-slate-100">
                <ShieldAlert className="h-4 w-4 text-cyan-400" />
                XGBoost TreeSHAP Feature Contributions
              </h3>
              <p className="mt-0.5 text-xs text-slate-400">
                Base value (log-odds): <span className="font-mono text-slate-200">{explanation.base_value.toFixed(4)}</span>
              </p>
            </div>
            <span className="inline-flex items-center gap-1.5 rounded-lg border border-amber-500/35 bg-amber-500/10 px-3 py-1.5 text-[11px] font-medium text-amber-200">
              <Info className="h-3.5 w-3.5 shrink-0 text-amber-400" />
              Explains XGBoost model only — not the full ensemble
            </span>
          </div>

          <p className="mb-4 rounded-lg border border-slate-800 bg-slate-900/50 px-3 py-2 text-xs text-slate-300">
            {explanation.scope_note}
          </p>

          <div className="grid grid-cols-1 gap-6 xl:grid-cols-2">
            {/* Horizontal SHAP Chart */}
            <div className="h-72">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={shapChartData}
                  layout="vertical"
                  margin={{ top: 4, right: 20, left: 28, bottom: 4 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" horizontal={false} />
                  <XAxis type="number" stroke="#94a3b8" fontSize={11} />
                  <YAxis type="category" dataKey="feature" stroke="#cbd5e1" fontSize={11} width={135} />
                  <Tooltip contentStyle={TOOLTIP_STYLE} />
                  <ReferenceLine x={0} stroke="#475569" />
                  <Bar dataKey="shap" name="SHAP (log-odds)" radius={[0, 4, 4, 0]}>
                    {shapChartData.map((entry) => (
                      <Cell key={entry.feature} fill={entry.shap >= 0 ? "#f43f5e" : "#10b981"} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>

            {/* Factors Table */}
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-slate-800 text-slate-400">
                  <tr>
                    <th className="py-2 pr-3">Feature</th>
                    <th className="py-2 pr-3">Value</th>
                    <th className="py-2 pr-3">SHAP</th>
                    <th className="py-2">Direction</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60">
                  {explanation.top_factors.map((f) => (
                    <tr key={f.feature}>
                      <td className="py-2 pr-3">
                        <p className="font-mono text-slate-200">{f.feature}</p>
                        <p className="text-[11px] text-slate-400">{f.meaning}</p>
                      </td>
                      <td className="py-2 pr-3 font-mono text-slate-200">{f.value}</td>
                      <td
                        className={`py-2 pr-3 font-mono font-semibold ${
                          f.shap >= 0 ? "text-rose-300" : "text-emerald-300"
                        }`}
                      >
                        {f.shap >= 0 ? `+${f.shap.toFixed(4)}` : f.shap.toFixed(4)}
                      </td>
                      <td className="py-2 text-[11px] text-slate-300">{f.pushes}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
