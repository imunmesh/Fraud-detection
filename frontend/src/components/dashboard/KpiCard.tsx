import type { LucideIcon } from "lucide-react";

interface KpiCardProps {
  label: string;
  value: string;
  sublabel?: string;
  icon: LucideIcon;
  tone?: "default" | "warning" | "danger" | "info";
}

const TONE_MAP = {
  default: "text-cyan-400 bg-cyan-500/10 border-cyan-500/20",
  info: "text-sky-400 bg-sky-500/10 border-sky-500/20",
  warning: "text-amber-400 bg-amber-500/10 border-amber-500/20",
  danger: "text-rose-400 bg-rose-500/10 border-rose-500/20",
};

export function KpiCard({ label, value, sublabel, icon: Icon, tone = "default" }: KpiCardProps) {
  return (
    <div className="panel p-4 transition hover:border-slate-700/80">
      <div className="flex items-start justify-between gap-3">
        <div>
          <p className="text-xs font-medium text-slate-400">{label}</p>
          <p className="mt-1.5 font-mono text-2xl font-semibold tracking-tight text-slate-100">{value}</p>
          {sublabel && <p className="mt-1 text-[11px] text-slate-400">{sublabel}</p>}
        </div>
        <div className={`flex h-9 w-9 shrink-0 items-center justify-center rounded-lg border ${TONE_MAP[tone]}`}>
          <Icon className="h-4 w-4" />
        </div>
      </div>
    </div>
  );
}
