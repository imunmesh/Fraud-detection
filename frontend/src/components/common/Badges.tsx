import { AlertTriangle, CheckCircle2, ShieldAlert, type LucideIcon } from "lucide-react";
import type { RiskCategory } from "../../types/api";
import { riskBadgeClasses } from "../../utils/format";

export function RiskBadge({ category }: { category: RiskCategory }) {
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-md border px-2 py-0.5 text-xs font-medium ${riskBadgeClasses(
        category
      )}`}
    >
      <span
        className={`h-1.5 w-1.5 rounded-full ${
          category === "High"
            ? "bg-rose-400"
            : category === "Medium"
            ? "bg-amber-400"
            : "bg-emerald-400"
        }`}
      />
      {category}
    </span>
  );
}

export function PredictionBadge({ flagged }: { flagged: boolean }) {
  return flagged ? (
    <span className="inline-flex items-center gap-1.5 rounded-full bg-rose-600/20 px-2.5 py-0.5 text-xs font-semibold text-rose-200 ring-1 ring-inset ring-rose-500/50">
      <ShieldAlert className="h-3.5 w-3.5 text-rose-400" />
      Predicted Fraud
    </span>
  ) : (
    <span className="inline-flex items-center gap-1.5 rounded-full bg-slate-800/80 px-2.5 py-0.5 text-xs font-medium text-slate-300 ring-1 ring-inset ring-slate-700">
      <CheckCircle2 className="h-3.5 w-3.5 text-slate-400" />
      Not Flagged
    </span>
  );
}

export function ErrorBanner({
  title = "Unable to load data",
  message,
  onRetry,
}: {
  title?: string;
  message: string;
  onRetry?: () => void;
}) {
  return (
    <div className="flex flex-col gap-3 rounded-xl border border-rose-500/30 bg-rose-950/25 p-4 text-sm text-rose-200 sm:flex-row sm:items-center sm:justify-between">
      <div className="flex items-start gap-3">
        <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-rose-400" />
        <div>
          <p className="font-semibold text-rose-100">{title}</p>
          <p className="mt-0.5 text-rose-200/80">{message}</p>
        </div>
      </div>
      {onRetry && (
        <button
          type="button"
          onClick={onRetry}
          className="shrink-0 rounded-lg border border-rose-400/40 bg-rose-500/15 px-3 py-1.5 text-xs font-medium text-rose-100 transition hover:bg-rose-500/25"
        >
          Retry
        </button>
      )}
    </div>
  );
}

export function EmptyState({
  icon: Icon,
  title,
  description,
  action,
}: {
  icon: LucideIcon;
  title: string;
  description: string;
  action?: React.ReactNode;
}) {
  return (
    <div className="panel flex flex-col items-center justify-center px-6 py-12 text-center">
      <div className="mb-3 flex h-11 w-11 items-center justify-center rounded-xl border border-slate-700/70 bg-slate-800/70 text-cyan-400">
        <Icon className="h-5 w-5" />
      </div>
      <h3 className="text-sm font-semibold text-slate-100">{title}</h3>
      <p className="mt-1 max-w-md text-xs leading-relaxed text-slate-400">{description}</p>
      {action && <div className="mt-4">{action}</div>}
    </div>
  );
}
