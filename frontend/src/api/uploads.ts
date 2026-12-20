import { apiClient } from "./client";
import type { DetectResponse, UploadListItem, UploadSummaryResponse } from "../types/api";

export async function uploadCsvFile(
  file: File,
  onProgress?: (percent: number) => void
): Promise<UploadSummaryResponse> {
  const form = new FormData();
  form.append("file", file);

  const { data } = await apiClient.post<UploadSummaryResponse>("/api/upload", form, {
    headers: { "Content-Type": "multipart/form-data" },
    timeout: 180_000,
    onUploadProgress: (evt) => {
      if (evt.total && onProgress) {
        onProgress(Math.round((evt.loaded / evt.total) * 100));
      }
    },
  });
  return data;
}

export async function runFraudDetection(uploadId?: string): Promise<DetectResponse> {
  const { data } = await apiClient.post<DetectResponse>(
    "/api/detect",
    uploadId ? { upload_id: uploadId } : {},
    { timeout: 180_000 }
  );
  return data;
}

export async function listUploads(limit = 50): Promise<UploadListItem[]> {
  const { data } = await apiClient.get<UploadListItem[]>("/api/uploads", {
    params: { limit },
  });
  return data;
}
