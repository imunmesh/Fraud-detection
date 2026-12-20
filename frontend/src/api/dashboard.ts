import { apiClient } from "./client";
import type { DashboardAnalyticsResponse, DashboardSummaryResponse } from "../types/api";

export async function getDashboardSummary(uploadId?: string | null): Promise<DashboardSummaryResponse> {
  const { data } = await apiClient.get<DashboardSummaryResponse>("/api/dashboard/summary", {
    params: uploadId ? { upload_id: uploadId } : undefined,
  });
  return data;
}

export async function getDashboardAnalytics(
  uploadId?: string | null
): Promise<DashboardAnalyticsResponse> {
  const { data } = await apiClient.get<DashboardAnalyticsResponse>("/api/dashboard/analytics", {
    params: uploadId ? { upload_id: uploadId } : undefined,
  });
  return data;
}
