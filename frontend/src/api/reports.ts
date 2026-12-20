import { apiClient } from "./client";
import type { ReportsListResponse, RiskCategory } from "../types/api";

export interface ReportQueryParams {
  upload_id?: string | null;
  risk_category?: RiskCategory | "";
  date_from?: string;
  date_to?: string;
  page?: number;
  page_size?: number;
}

export async function listReports(params: ReportQueryParams = {}): Promise<ReportsListResponse> {
  const clean: Record<string, string | number> = {
    page: params.page ?? 1,
    page_size: params.page_size ?? 25,
  };
  if (params.upload_id) clean.upload_id = params.upload_id;
  if (params.risk_category) clean.risk_category = params.risk_category;
  if (params.date_from) clean.date_from = params.date_from;
  if (params.date_to) clean.date_to = params.date_to;

  const { data } = await apiClient.get<ReportsListResponse>("/api/reports", { params: clean });
  return data;
}
