import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { DashboardAnalyticsResponse, DashboardSummaryResponse } from "../../types/api";

const TOOLTIP_STYLE = {
  backgroundColor: "#0b101b",
  borderColor: "rgba(148,163,184,0.22)",
  borderRadius: "8px",
  fontSize: "12px",
  color: "#e2e8f0",
};

export function DashboardCharts({
  summary,
  analytics,
}: {
  summary: DashboardSummaryResponse;
  analytics: DashboardAnalyticsResponse;
}) {
  const riskData = [
    { name: "Low", count: summary.risk_distribution.Low.count, fill: "#10b981" },
    { name: "Medium", count: summary.risk_distribution.Medium.count, fill: "#f59e0b" },
    { name: "High", count: summary.risk_distribution.High.count, fill: "#f43f5e" },
  ];

  const legitCount = Math.max(0, summary.total_transactions - summary.suspicious_transactions);
  const fraudVsLegitData = [
    { name: "Legitimate", value: legitCount, fill: "#38bdf8" },
    { name: "Predicted Fraud", value: summary.suspicious_transactions, fill: "#f43f5e" },
  ];

  return (
    <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
      {/* 1. Risk Distribution */}
      <div className="panel p-4">
        <div className="mb-3 flex items-center justify-between">
          <div>
            <h3 className="text-sm font-semibold text-slate-100">Risk Distribution</h3>
            <p className="text-xs text-slate-400">Low, Medium, and High Fraud Risk Score tiers</p>
          </div>
        </div>
        <div className="h-60">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={riskData} margin={{ top: 10, right: 12, left: -12, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" vertical={false} />
              <XAxis dataKey="name" stroke="#94a3b8" fontSize={12} />
              <YAxis stroke="#94a3b8" fontSize={11} />
              <Tooltip contentStyle={TOOLTIP_STYLE} />
              <Bar dataKey="count" name="Transactions" radius={[6, 6, 0, 0]}>
                {riskData.map((entry) => (
                  <Cell key={entry.name} fill={entry.fill} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* 2. Transaction Volume over Simulation Steps */}
      <div className="panel p-4">
        <div className="mb-3">
          <h3 className="text-sm font-semibold text-slate-100">Transaction Volume by Step</h3>
          <p className="text-xs text-slate-400">Total vs suspicious activity across simulation hours</p>
        </div>
        <div className="h-60">
          <ResponsiveContainer width="100%" height="100%">
            <AreaChart data={analytics.step_volume} margin={{ top: 10, right: 12, left: -12, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" vertical={false} />
              <XAxis dataKey="step" stroke="#94a3b8" fontSize={11} />
              <YAxis stroke="#94a3b8" fontSize={11} />
              <Tooltip contentStyle={TOOLTIP_STYLE} />
              <Legend wrapperStyle={{ fontSize: "12px" }} />
              <Area
                type="monotone"
                dataKey="total_count"
                name="Total Txns"
                stroke="#38bdf8"
                fill="#38bdf8"
                fillOpacity={0.14}
                strokeWidth={2}
              />
              <Area
                type="monotone"
                dataKey="suspicious_count"
                name="Suspicious"
                stroke="#f43f5e"
                fill="#f43f5e"
                fillOpacity={0.22}
                strokeWidth={2}
              />
            </AreaChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* 3. Fraud vs Legitimate Transactions */}
      <div className="panel p-4">
        <div className="mb-3">
          <h3 className="text-sm font-semibold text-slate-100">Predicted Fraud vs Legitimate</h3>
          <p className="text-xs text-slate-400">Flagged ratio based on ensemble decision threshold</p>
        </div>
        <div className="h-60">
          <ResponsiveContainer width="100%" height="100%">
            <PieChart>
              <Pie
                data={fraudVsLegitData}
                dataKey="value"
                nameKey="name"
                cx="50%"
                cy="50%"
                innerRadius={56}
                outerRadius={86}
                paddingAngle={3}
              >
                {fraudVsLegitData.map((entry) => (
                  <Cell key={entry.name} fill={entry.fill} />
                ))}
              </Pie>
              <Tooltip contentStyle={TOOLTIP_STYLE} />
              <Legend wrapperStyle={{ fontSize: "12px" }} />
            </PieChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* 4. Risk Score Distribution */}
      <div className="panel p-4">
        <div className="mb-3">
          <h3 className="text-sm font-semibold text-slate-100">Fraud Risk Score Distribution</h3>
          <p className="text-xs text-slate-400">Transaction count across [0.0, 1.0] ensemble score bins</p>
        </div>
        <div className="h-60">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={analytics.score_distribution} margin={{ top: 10, right: 12, left: -12, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" vertical={false} />
              <XAxis dataKey="bucket" stroke="#94a3b8" fontSize={10} />
              <YAxis stroke="#94a3b8" fontSize={11} />
              <Tooltip contentStyle={TOOLTIP_STYLE} />
              <Bar dataKey="count" name="Transactions" fill="#6366f1" radius={[4, 4, 0, 0]} />
              <Bar dataKey="suspicious_count" name="Flagged" fill="#f43f5e" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  );
}
