import { apiClient } from "./client";
import type {
  PaginatedTransactionsResponse,
  RiskCategory,
  TransactionDetailResponse,
  TransactionExplanationResponse,
} from "../types/api";

export interface TransactionQueryParams {
  upload_id?: string | null;
  risk_category?: RiskCategory | "";
  predicted_fraud?: boolean | null;
  tx_type?: string;
  search?: string;
  page?: number;
  page_size?: number;
  sort_by?: "fraud_risk_score" | "amount" | "step" | "transaction_id";
  order?: "asc" | "desc";
}

export async function listTransactions(
  params: TransactionQueryParams = {}
): Promise<PaginatedTransactionsResponse> {
  const clean: Record<string, string | number | boolean> = {
    page: params.page ?? 1,
    page_size: params.page_size ?? 25,
    sort_by: params.sort_by ?? "fraud_risk_score",
    order: params.order ?? "desc",
  };
  if (params.upload_id) clean.upload_id = params.upload_id;
  if (params.risk_category) clean.risk_category = params.risk_category;
  if (params.predicted_fraud !== null && params.predicted_fraud !== undefined) {
    clean.predicted_fraud = params.predicted_fraud;
  }
  if (params.tx_type) clean.tx_type = params.tx_type;
  if (params.search?.trim()) clean.search = params.search.trim();

  const { data } = await apiClient.get<PaginatedTransactionsResponse>("/api/transactions", {
    params: clean,
  });
  return data;
}

export async function getTransactionDetail(
  transactionId: number,
  uploadId?: string | null
): Promise<TransactionDetailResponse> {
  const { data } = await apiClient.get<TransactionDetailResponse>(
    `/api/transactions/${transactionId}`,
    { params: uploadId ? { upload_id: uploadId } : undefined }
  );
  return data;
}

export async function getTransactionExplanation(
  transactionId: number,
  topK = 8,
  uploadId?: string | null
): Promise<TransactionExplanationResponse> {
  const { data } = await apiClient.get<TransactionExplanationResponse>(
    `/api/transactions/${transactionId}/explanation`,
    { params: { top_k: topK, ...(uploadId ? { upload_id: uploadId } : {}) } }
  );
  return data;
}
