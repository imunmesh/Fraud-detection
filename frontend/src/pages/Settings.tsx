import { useState, type FormEvent } from "react";
import { CheckCircle2, Cpu, Database, RefreshCw, Server, Sliders, User } from "lucide-react";
import { API_BASE_URL } from "../api/client";
import { useAppContext } from "../context/AppContext";
import { formatDateTime, formatInteger } from "../utils/format";

export function Settings() {
  const { health, healthError, healthLoading, refreshSystemState, preferences, updatePreferences } =
    useAppContext();

  const [name, setName] = useState(preferences.analystName);
  const [role, setRole] = useState(preferences.analystRole);
  const [pageSize, setPageSize] = useState(preferences.defaultPageSize);
  const [defaultBackend, setDefaultBackend] = useState(preferences.defaultBackend);
  const [compactTables, setCompactTables] = useState(preferences.compactTables);
  const [savedNotice, setSavedNotice] = useState(false);

  const handleSave = (e: FormEvent) => {
    e.preventDefault();
    updatePreferences({
      analystName: name.trim() || "Security Analyst",
      analystRole: role.trim() || "Fraud Investigator",
      defaultPageSize: pageSize,
      defaultBackend,
      compactTables,
    });
    setSavedNotice(true);
    setTimeout(() => setSavedNotice(false), 2500);
  };

  const meta = health?.model_metadata;

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        {/* Profile & Preferences */}
        <form onSubmit={handleSave} className="panel space-y-4 p-5">
          <div className="flex items-center gap-2">
            <User className="h-4 w-4 text-cyan-400" />
            <h2 className="text-sm font-semibold text-slate-100">Analyst Profile &amp; Preferences</h2>
          </div>

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <div>
              <label className="mb-1 block text-xs text-slate-400">Display Name</label>
              <input
                type="text"
                value={name}
                onChange={(e) => setName(e.target.value)}
                className="w-full rounded-lg border border-slate-700/80 bg-slate-900/70 px-3 py-2 text-xs text-slate-100 focus:border-cyan-500/60 focus:outline-none"
              />
            </div>
            <div>
              <label className="mb-1 block text-xs text-slate-400">Role</label>
              <input
                type="text"
                value={role}
                onChange={(e) => setRole(e.target.value)}
                className="w-full rounded-lg border border-slate-700/80 bg-slate-900/70 px-3 py-2 text-xs text-slate-100 focus:border-cyan-500/60 focus:outline-none"
              />
            </div>
            <div>
              <label className="mb-1 block text-xs text-slate-400">Default Table Page Size</label>
              <select
                value={pageSize}
                onChange={(e) => setPageSize(Number(e.target.value))}
                className="w-full rounded-lg border border-slate-700/80 bg-slate-900/70 px-3 py-2 text-xs text-slate-100 focus:border-cyan-500/60 focus:outline-none"
              >
                <option value={15}>15 rows</option>
                <option value={25}>25 rows</option>
                <option value={50}>50 rows</option>
                <option value={100}>100 rows</option>
              </select>
            </div>
            <div>
              <label className="mb-1 block text-xs text-slate-400">Default Investigation Backend</label>
              <select
                value={defaultBackend}
                onChange={(e) => setDefaultBackend(e.target.value as "gemini" | "template")}
                className="w-full rounded-lg border border-slate-700/80 bg-slate-900/70 px-3 py-2 text-xs text-slate-100 focus:border-cyan-500/60 focus:outline-none"
              >
                <option value="gemini">Google Gemini</option>
                <option value="template">Offline Template</option>
              </select>
            </div>
          </div>

          <label className="flex items-center gap-2 text-xs text-slate-300">
            <input
              type="checkbox"
              checked={compactTables}
              onChange={(e) => setCompactTables(e.target.checked)}
              className="rounded border-slate-700 bg-slate-900 text-cyan-500"
            />
            Use compact row density in transaction tables
          </label>

          <div className="flex items-center gap-3">
            <button
              type="submit"
              className="rounded-lg bg-cyan-500 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-cyan-400"
            >
              Save Preferences
            </button>
            {savedNotice && (
              <span className="inline-flex items-center gap-1 text-xs text-emerald-300">
                <CheckCircle2 className="h-3.5 w-3.5" /> Saved
              </span>
            )}
          </div>
        </form>

        {/* Backend Connection Status */}
        <div className="panel space-y-4 p-5">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Server className="h-4 w-4 text-cyan-400" />
              <h2 className="text-sm font-semibold text-slate-100">Backend &amp; Database Status</h2>
            </div>
            <button
              type="button"
              onClick={() => void refreshSystemState()}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 px-2.5 py-1 text-xs text-slate-300 hover:bg-slate-800"
            >
              <RefreshCw className={`h-3 w-3 ${healthLoading ? "animate-spin" : ""}`} />
              Refresh
            </button>
          </div>

          <dl className="space-y-2.5 text-xs">
            <div className="flex justify-between gap-2">
              <dt className="text-slate-400">API Base URL</dt>
              <dd className="font-mono text-slate-200">{API_BASE_URL}</dd>
            </div>
            <div className="flex justify-between">
              <dt className="text-slate-400">Health Status</dt>
              <dd className={`font-mono ${healthError ? "text-rose-300" : "text-emerald-300"}`}>
                {healthError ? "offline" : health?.status ?? "—"}
              </dd>
            </div>
            <div className="flex justify-between">
              <dt className="text-slate-400">Models Loaded</dt>
              <dd className="font-mono text-slate-200">
                {health?.models_loaded ? health.loaded_models.join(", ") : "Not loaded"}
              </dd>
            </div>
            <div className="flex justify-between">
              <dt className="text-slate-400">Database Backend</dt>
              <dd className="inline-flex items-center gap-1 font-mono text-slate-200">
                <Database className="h-3.5 w-3.5 text-cyan-400" />
                {health?.database_backend ?? "—"} ({health?.database_connected ? "connected" : "disconnected"})
              </dd>
            </div>
            <div className="flex justify-between gap-2">
              <dt className="text-slate-400">Artifact Path</dt>
              <dd className="truncate font-mono text-[11px] text-slate-300">{health?.model_path ?? "—"}</dd>
            </div>
          </dl>
        </div>
      </div>

      {/* Thresholds + Model Provenance */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <div className="panel space-y-4 p-5">
          <div className="flex items-center gap-2">
            <Sliders className="h-4 w-4 text-cyan-400" />
            <h2 className="text-sm font-semibold text-slate-100">Model &amp; Risk Thresholds</h2>
          </div>

          <div className="grid grid-cols-2 gap-3 text-xs">
            <div className="rounded-lg border border-slate-800 bg-slate-900/50 p-3">
              <p className="text-[11px] text-slate-400">Validation-Tuned Classification Thresholds</p>
              <dl className="mt-2 space-y-1.5 font-mono">
                {health?.thresholds ? (
                  Object.entries(health.thresholds).map(([k, v]) => (
                    <div key={k} className="flex justify-between">
                      <dt className="text-slate-400">{k}</dt>
                      <dd className="text-slate-100">{v.toFixed(4)}</dd>
                    </div>
                  ))
                ) : (
                  <p className="text-slate-500">Unavailable</p>
                )}
              </dl>
            </div>

            <div className="rounded-lg border border-slate-800 bg-slate-900/50 p-3">
              <p className="text-[11px] text-slate-400">Risk Category Bands (Fraud Risk Score)</p>
              <dl className="mt-2 space-y-1.5 font-mono">
                <div className="flex justify-between">
                  <dt className="text-emerald-300">Low</dt>
                  <dd className="text-slate-100">
                    &lt; {health?.risk_thresholds?.medium?.toFixed(2) ?? "0.30"}
                  </dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-amber-300">Medium</dt>
                  <dd className="text-slate-100">
                    {health?.risk_thresholds?.medium?.toFixed(2) ?? "0.30"} –{" "}
                    {health?.risk_thresholds?.high?.toFixed(2) ?? "0.70"}
                  </dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-rose-300">High</dt>
                  <dd className="text-slate-100">
                    &ge; {health?.risk_thresholds?.high?.toFixed(2) ?? "0.70"}
                  </dd>
                </div>
              </dl>
            </div>
          </div>
        </div>

        <div className="panel space-y-4 p-5">
          <div className="flex items-center gap-2">
            <Cpu className="h-4 w-4 text-cyan-400" />
            <h2 className="text-sm font-semibold text-slate-100">Dataset Provenance &amp; Model Metadata</h2>
          </div>

          {!meta ? (
            <p className="text-xs text-slate-400">No model provenance metadata returned by /health.</p>
          ) : (
            <dl className="space-y-2 text-xs">
              <div className="flex justify-between gap-2">
                <dt className="text-slate-400">Dataset Source</dt>
                <dd className="font-mono text-slate-200">{meta.dataset_source ?? "—"}</dd>
              </div>
              <div className="flex justify-between gap-2">
                <dt className="text-slate-400">Dataset Filename</dt>
                <dd className="truncate font-mono text-slate-200">{meta.dataset_filename ?? "—"}</dd>
              </div>
              <div className="flex justify-between">
                <dt className="text-slate-400">Total Training Dataset Rows</dt>
                <dd className="font-mono text-slate-200">
                  {meta.dataset_row_count ? formatInteger(meta.dataset_row_count) : "—"}
                </dd>
              </div>
              <div className="flex justify-between gap-2">
                <dt className="text-slate-400">Dataset SHA-256</dt>
                <dd className="truncate font-mono text-[11px] text-slate-300" title={meta.dataset_sha256}>
                  {meta.dataset_sha256 ?? "—"}
                </dd>
              </div>
              <div className="flex justify-between">
                <dt className="text-slate-400">Trained At</dt>
                <dd className="text-slate-200">{formatDateTime(meta.trained_at)}</dd>
              </div>
              <div className="flex justify-between gap-2">
                <dt className="text-slate-400">Excluded Columns</dt>
                <dd className="font-mono text-slate-300">{meta.excluded_columns?.join(", ") ?? "—"}</dd>
              </div>
              {meta.splits && (
                <div className="flex justify-between gap-2">
                  <dt className="text-slate-400">Chronological Splits</dt>
                  <dd className="font-mono text-[11px] text-slate-300">
                    Train {formatInteger(meta.splits.train.rows)} · Val {formatInteger(meta.splits.validation.rows)} · Test{" "}
                    {formatInteger(meta.splits.test.rows)}
                  </dd>
                </div>
              )}
            </dl>
          )}
        </div>
      </div>
    </div>
  );
}
