import { createContext, useCallback, useContext, useEffect, useState, type ReactNode } from "react";
import { fetchHealth } from "../api/health";
import { listUploads } from "../api/uploads";
import { getApiErrorMessage } from "../api/client";
import type { HealthResponse, UploadListItem } from "../types/api";

export interface AppPreferences {
  analystName: string;
  analystRole: string;
  defaultPageSize: number;
  defaultBackend: "gemini" | "template";
  compactTables: boolean;
}

const PREFS_KEY = "fraudshield_preferences_v1";

const DEFAULT_PREFS: AppPreferences = {
  analystName: "Security Analyst",
  analystRole: "Senior Fraud Investigator",
  defaultPageSize: 25,
  defaultBackend: "gemini",
  compactTables: false,
};

function loadPreferences(): AppPreferences {
  try {
    const raw = localStorage.getItem(PREFS_KEY);
    if (!raw) return DEFAULT_PREFS;
    return { ...DEFAULT_PREFS, ...JSON.parse(raw) };
  } catch {
    return DEFAULT_PREFS;
  }
}

interface AppContextValue {
  health: HealthResponse | null;
  healthError: string | null;
  healthLoading: boolean;
  uploads: UploadListItem[];
  selectedUploadId: string | null;
  setSelectedUploadId: (id: string | null) => void;
  refreshSystemState: () => Promise<void>;
  preferences: AppPreferences;
  updatePreferences: (next: Partial<AppPreferences>) => void;
}

const AppContext = createContext<AppContextValue | undefined>(undefined);

export function AppProvider({ children }: { children: ReactNode }) {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [healthLoading, setHealthLoading] = useState(true);
  const [uploads, setUploads] = useState<UploadListItem[]>([]);
  const [selectedUploadId, setSelectedUploadId] = useState<string | null>(null);
  const [preferences, setPreferences] = useState<AppPreferences>(loadPreferences);

  const refreshSystemState = useCallback(async () => {
    setHealthLoading(true);
    try {
      const [h, ups] = await Promise.all([fetchHealth(), listUploads(50)]);
      setHealth(h);
      setHealthError(null);
      setUploads(ups);
      setSelectedUploadId((current) => {
        if (current && ups.some((u) => u.upload_id === current)) return current;
        const latestDetected = ups.find((u) => u.detection_status === "detected");
        return latestDetected?.upload_id ?? ups[0]?.upload_id ?? h.active_upload_id ?? null;
      });
    } catch (err) {
      setHealthError(getApiErrorMessage(err, "Backend unavailable"));
    } finally {
      setHealthLoading(false);
    }
  }, []);

  useEffect(() => {
    void refreshSystemState();
  }, [refreshSystemState]);

  const updatePreferences = useCallback((next: Partial<AppPreferences>) => {
    setPreferences((prev) => {
      const updated = { ...prev, ...next };
      try {
        localStorage.setItem(PREFS_KEY, JSON.stringify(updated));
      } catch {
        // Ignore storage quota errors
      }
      return updated;
    });
  }, []);

  return (
    <AppContext.Provider
      value={{
        health,
        healthError,
        healthLoading,
        uploads,
        selectedUploadId,
        setSelectedUploadId,
        refreshSystemState,
        preferences,
        updatePreferences,
      }}
    >
      {children}
    </AppContext.Provider>
  );
}

export function useAppContext(): AppContextValue {
  const ctx = useContext(AppContext);
  if (!ctx) throw new Error("useAppContext must be used inside AppProvider");
  return ctx;
}
