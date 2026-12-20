import axios, { AxiosError } from "axios";
import type { ApiErrorPayload } from "../types/api";

export const API_BASE_URL =
  (import.meta.env.VITE_API_BASE_URL as string | undefined)?.trim().replace(/\/+$/, "") ||
  "http://127.0.0.1:8000";

export const apiClient = axios.create({
  baseURL: API_BASE_URL,
  timeout: 60_000,
});

export function getApiErrorMessage(err: unknown, fallback = "Request failed"): string {
  if (axios.isAxiosError(err)) {
    const axErr = err as AxiosError<ApiErrorPayload>;
    if (axErr.response?.data?.detail) {
      return axErr.response.data.detail;
    }
    if (axErr.code === "ECONNABORTED") {
      return "Request timed out waiting for backend response.";
    }
    if (!axErr.response) {
      return `Cannot reach FraudShield API at ${API_BASE_URL}. Ensure FastAPI is running.`;
    }
    return `${fallback} (HTTP ${axErr.response.status})`;
  }
  if (err instanceof Error) {
    return err.message;
  }
  return fallback;
}

export function getApiErrorCode(err: unknown): string | null {
  if (axios.isAxiosError(err)) {
    const axErr = err as AxiosError<ApiErrorPayload>;
    return axErr.response?.data?.error_code ?? null;
  }
  return null;
}
