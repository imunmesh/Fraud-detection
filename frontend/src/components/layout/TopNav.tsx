import { useState, type FormEvent } from "react";
import {
  Bell,
  ChevronDown,
  Database,
  Menu,
  RefreshCw,
  Search,
  Settings,
  User,
} from "lucide-react";
import { Link, useLocation, useNavigate } from "react-router-dom";
import { useAppContext } from "../../context/AppContext";

const ROUTE_META: Array<{ match: (path: string) => boolean; title: string; crumbs: string[] }> = [
  { match: (p) => p === "/", title: "Overview", crumbs: ["FraudShield AI", "Overview"] },
  {
    match: (p) => p === "/transactions",
    title: "Transaction Monitoring",
    crumbs: ["FraudShield AI", "Monitoring"],
  },
  {
    match: (p) => p.startsWith("/transactions/"),
    title: "Transaction Details",
    crumbs: ["FraudShield AI", "Monitoring", "Details"],
  },
  { match: (p) => p === "/upload", title: "Upload Dataset", crumbs: ["FraudShield AI", "Upload CSV"] },
  {
    match: (p) => p === "/investigations",
    title: "Investigations",
    crumbs: ["FraudShield AI", "Investigations"],
  },
  {
    match: (p) => p === "/ai-assistant",
    title: "AI Investigation Assistant",
    crumbs: ["FraudShield AI", "AI Assistant"],
  },
  { match: (p) => p === "/reports", title: "Reports", crumbs: ["FraudShield AI", "Reports"] },
  { match: (p) => p === "/settings", title: "Settings", crumbs: ["FraudShield AI", "Settings"] },
];

export function TopNav({ onOpenMobile }: { onOpenMobile: () => void }) {
  const { pathname } = useLocation();
  const navigate = useNavigate();
  const {
    health,
    healthError,
    healthLoading,
    uploads,
    selectedUploadId,
    setSelectedUploadId,
    refreshSystemState,
    preferences,
  } = useAppContext();

  const [query, setQuery] = useState("");
  const [notifOpen, setNotifOpen] = useState(false);
  const [profileOpen, setProfileOpen] = useState(false);

  const meta = ROUTE_META.find((r) => r.match(pathname)) ?? {
    title: "FraudShield AI",
    crumbs: ["FraudShield AI"],
  };

  const handleSearch = (e: FormEvent) => {
    e.preventDefault();
    const trimmed = query.trim();
    navigate(trimmed ? `/transactions?search=${encodeURIComponent(trimmed)}` : "/transactions");
  };

  const statusTone = healthError
    ? "border-rose-500/35 bg-rose-500/10 text-rose-300"
    : health?.status === "ok"
    ? "border-emerald-500/35 bg-emerald-500/10 text-emerald-300"
    : "border-amber-500/35 bg-amber-500/10 text-amber-300";

  const statusText = healthError
    ? "API Offline"
    : health?.status === "ok"
    ? "API Connected"
    : "API Degraded";

  const detectedUploads = uploads.filter((u) => u.detection_status === "detected");

  return (
    <header className="sticky top-0 z-30 border-b border-slate-800/80 bg-[#070b14]/90 backdrop-blur-md">
      <div className="flex h-16 items-center justify-between gap-3 px-4 sm:px-6">
        <div className="flex min-w-0 items-center gap-3">
          <button
            type="button"
            onClick={onOpenMobile}
            className="rounded-lg border border-slate-800 p-2 text-slate-300 hover:bg-slate-800 lg:hidden"
            aria-label="Open menu"
          >
            <Menu className="h-4 w-4" />
          </button>
          <div className="min-w-0">
            <div className="hidden items-center gap-1.5 text-[11px] text-slate-400 sm:flex">
              {meta.crumbs.map((c, idx) => (
                <span key={c} className="flex items-center gap-1.5">
                  {idx > 0 && <span className="text-slate-600">/</span>}
                  <span>{c}</span>
                </span>
              ))}
            </div>
            <h1 className="truncate text-sm font-semibold text-slate-100 sm:text-base">{meta.title}</h1>
          </div>
        </div>

        <div className="flex items-center gap-2.5">
          {/* Active batch selector */}
          {detectedUploads.length > 0 && (
            <div className="hidden items-center gap-1.5 rounded-lg border border-slate-800 bg-slate-900/70 px-2.5 py-1.5 md:flex">
              <Database className="h-3.5 w-3.5 text-cyan-400" />
              <select
                aria-label="Active dataset batch"
                value={selectedUploadId ?? ""}
                onChange={(e) => setSelectedUploadId(e.target.value || null)}
                className="max-w-[165px] bg-transparent text-xs text-slate-200 focus:outline-none"
              >
                {detectedUploads.map((u) => (
                  <option key={u.upload_id} value={u.upload_id} className="bg-[#0b101b] text-slate-200">
                    {u.filename} ({u.row_count} rows)
                  </option>
                ))}
              </select>
            </div>
          )}

          {/* Global search */}
          <form onSubmit={handleSearch} className="relative hidden sm:block">
            <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-slate-400" />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search ID or account..."
              className="w-44 rounded-lg border border-slate-800 bg-slate-900/70 py-1.5 pl-8 pr-3 text-xs text-slate-200 placeholder-slate-500 transition focus:w-56 focus:border-cyan-500/50 focus:outline-none"
            />
          </form>

          {/* Backend status pill */}
          <button
            type="button"
            onClick={() => void refreshSystemState()}
            title="Refresh backend connection status"
            className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-[11px] font-medium transition ${statusTone}`}
          >
            <span
              className={`h-1.5 w-1.5 rounded-full ${
                healthError
                  ? "bg-rose-400"
                  : health?.status === "ok"
                  ? "bg-emerald-400"
                  : "bg-amber-400"
              }`}
            />
            <span className="hidden sm:inline">{statusText}</span>
            <RefreshCw className={`h-3 w-3 ${healthLoading ? "animate-spin" : ""}`} />
          </button>

          {/* Notifications */}
          <div className="relative">
            <button
              type="button"
              onClick={() => {
                setNotifOpen((o) => !o);
                setProfileOpen(false);
              }}
              aria-label="System notifications"
              className="relative rounded-lg border border-slate-800 bg-slate-900/70 p-2 text-slate-300 transition hover:border-slate-700 hover:text-slate-100"
            >
              <Bell className="h-4 w-4" />
              {healthError && (
                <span className="absolute right-1.5 top-1.5 h-1.5 w-1.5 rounded-full bg-rose-400" />
              )}
            </button>
            {notifOpen && (
              <div className="panel absolute right-0 mt-2 w-72 p-3 shadow-xl">
                <p className="text-xs font-semibold text-slate-200">System Status</p>
                <div className="mt-2 space-y-2 text-xs text-slate-400">
                  <p>
                    Models:{" "}
                    <span className="text-slate-200">
                      {health?.models_loaded ? health.loaded_models.join(", ") : "Not loaded"}
                    </span>
                  </p>
                  <p>
                    Database:{" "}
                    <span className="text-slate-200">
                      {health?.database_connected ? `${health.database_backend} connected` : "Unavailable"}
                    </span>
                  </p>
                  {healthError && <p className="text-rose-300">{healthError}</p>}
                </div>
              </div>
            )}
          </div>

          {/* Profile dropdown */}
          <div className="relative">
            <button
              type="button"
              onClick={() => {
                setProfileOpen((o) => !o);
                setNotifOpen(false);
              }}
              className="flex items-center gap-1.5 rounded-lg border border-slate-800 bg-slate-900/70 px-2.5 py-1.5 text-xs text-slate-200 transition hover:border-slate-700"
            >
              <User className="h-3.5 w-3.5 text-cyan-400" />
              <span className="hidden md:inline">{preferences.analystName}</span>
              <ChevronDown className="h-3 w-3 text-slate-400" />
            </button>
            {profileOpen && (
              <div className="panel absolute right-0 mt-2 w-48 p-1.5 shadow-xl">
                <div className="border-b border-slate-800 px-2.5 py-2">
                  <p className="text-xs font-medium text-slate-200">{preferences.analystName}</p>
                  <p className="text-[11px] text-slate-400">{preferences.analystRole}</p>
                </div>
                <Link
                  to="/settings"
                  onClick={() => setProfileOpen(false)}
                  className="mt-1 flex items-center gap-2 rounded-md px-2.5 py-1.5 text-xs text-slate-300 hover:bg-slate-800"
                >
                  <Settings className="h-3.5 w-3.5" />
                  Settings & Provenance
                </Link>
              </div>
            )}
          </div>
        </div>
      </div>
    </header>
  );
}
