import { apiClient } from "./client";
import type { InvestigationResponse, LLMBackend } from "../types/api";

export async function investigateTransaction(
  transactionId: number,
  options: { backend?: LLMBackend; model?: string; top_k?: number; upload_id?: string | null } = {}
): Promise<InvestigationResponse> {
  const { upload_id, ...body } = options;
  const { data } = await apiClient.post<InvestigationResponse>(
    `/api/transactions/${transactionId}/investigate`,
    {
      backend: body.backend ?? "gemini",
      ...(body.model ? { model: body.model } : {}),
      top_k: body.top_k ?? 5,
    },
    {
      params: upload_id ? { upload_id } : undefined,
      timeout: 90_000,
    }
  );
  return data;
}

export async function getSavedInvestigation(
  transactionId: number,
  uploadId?: string | null
): Promise<InvestigationResponse> {
  const { data } = await apiClient.get<InvestigationResponse>(
    `/api/transactions/${transactionId}/investigation`,
    { params: uploadId ? { upload_id: uploadId } : undefined }
  );
  return data;
}
