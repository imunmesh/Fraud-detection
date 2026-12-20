export type RiskCategory = "Low" | "Medium" | "High";
export type LLMBackend = "gemini" | "template" | "anthropic" | "openai";

export interface ApiErrorPayload {
  detail: string;
  error_code?: string | null;
}

export interface ModelMetadata {
  trained_at?: string;
  dataset_source?: string;
  dataset_filename?: string;
  dataset_row_count?: number;
  raw_row_count?: number;
  dropped_invalid_rows?: number;
  dataset_sha256?: string;
  class_distribution?: Record<string, { rows: number; fraud: number; legitimate: number; fraud_rate: number }>;
  splits?: {
    train_frac: number;
    val_frac: number;
    test_frac: number;
    train: { rows: number; step_min: number; step_max: number };
    validation: { rows: number; step_min: number; step_max: number };
    test: { rows: number; step_min: number; step_max: number };
  };
  feature_columns?: string[];
  excluded_columns?: string[];
  model_versions?: Record<string, string>;
  model_config?: Record<string, unknown>;
}

export interface HealthResponse {
  status: "ok" | "degraded";
  models_loaded: boolean;
  model_path: string;
  loaded_models: string[];
  thresholds: Record<string, number> | null;
  risk_thresholds: {
    medium: number;
    high: number;
  };
  active_upload_id: string | null;
  detection_ready: boolean;
  database_connected: boolean;
  database_backend: string | null;
  model_metadata: ModelMetadata | null;
  detail: string | null;
}

export interface UploadSummaryResponse {
  upload_id: string;
  filename: string;
  size_bytes: number;
  row_count: number;
  columns: string[];
  has_ground_truth_label: boolean;
  transaction_types: Record<string, number>;
  step_range: {
    min_step: number;
    max_step: number;
  };
  total_amount: number;
  uploaded_at: string;
}

export interface UploadListItem extends UploadSummaryResponse {
  detection_status: string;
  detected_at: string | null;
}

export interface TransactionPrediction {
  transaction_id: number;
  step: number;
  type: string;
  amount: number;
  nameOrig: string;
  oldbalanceOrg: number;
  newbalanceOrig: number;
  nameDest: string;
  oldbalanceDest: number;
  newbalanceDest: number;
  xgb_prob: number;
  rf_prob: number;
  anomaly_score: number;
  fraud_risk_score: number;
  risk_category: RiskCategory;
  predicted_fraud: boolean;
  actual_fraud: number | null;
}

export interface DetectResponse {
  upload_id: string;
  total_transactions: number;
  suspicious_transactions: number;
  high_risk_transactions: number;
  thresholds_used: Record<string, number>;
  transactions: TransactionPrediction[];
}

export interface PaginatedTransactionsResponse {
  upload_id: string;
  page: number;
  page_size: number;
  total: number;
  total_pages: number;
  items: TransactionPrediction[];
}

export interface TransactionDetailResponse extends TransactionPrediction {
  engineered_context: Record<string, number>;
}

export interface ShapFactor {
  feature: string;
  meaning: string;
  value: number;
  shap: number;
  pushes: "toward fraud" | "away from fraud";
}

export interface TransactionExplanationResponse {
  transaction_id: number;
  upload_id: string;
  model_explained: "xgboost";
  scale: "log-odds";
  base_value: number;
  scope_note: string;
  top_factors: ShapFactor[];
  all_contributions: Record<string, number>;
}

export interface InvestigationResponse {
  transaction_id: number;
  upload_id: string;
  backend_requested: string;
  backend_used: string;
  fallback_used: boolean;
  fallback_reason: string | null;
  summary: string;
  grounding_warnings: string[];
  case_sent_to_llm: {
    row_id: number;
    transaction: Record<string, string | number>;
    scores: Record<string, number>;
    top_factors: ShapFactor[];
  };
}

export interface RiskBucketSummary {
  count: number;
  percentage: number;
}

export interface DashboardSummaryResponse {
  upload_id: string;
  total_transactions: number;
  suspicious_transactions: number;
  high_risk_transactions: number;
  fraud_detection_percentage: number;
  average_fraud_risk_score: number;
  risk_distribution: Record<RiskCategory, RiskBucketSummary>;
}

export interface StepVolumePoint {
  step: number;
  total_count: number;
  suspicious_count: number;
  total_amount: number;
}

export interface ScoreBinPoint {
  bucket: string;
  min_score: number;
  max_score: number;
  count: number;
  suspicious_count: number;
}

export interface DashboardAnalyticsResponse {
  upload: UploadListItem;
  step_volume: StepVolumePoint[];
  score_distribution: ScoreBinPoint[];
}

export interface ReportListItem {
  id: number;
  transaction_id: number;
  upload_id: string;
  step: number;
  type: string;
  amount: number;
  nameOrig: string;
  nameDest: string;
  fraud_risk_score: number;
  risk_category: RiskCategory;
  predicted_fraud: boolean;
  backend_requested: string | null;
  backend_used: string | null;
  fallback_used: boolean;
  fallback_reason: string | null;
  summary: string;
  grounding_warnings: string[];
  top_factors: ShapFactor[];
  scope_note: string;
  created_at: string;
  updated_at: string;
}

export interface ReportsListResponse {
  total: number;
  page: number;
  page_size: number;
  total_pages: number;
  items: ReportListItem[];
}
