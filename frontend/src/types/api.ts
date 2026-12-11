export type WorkspaceId =
  | "overview"
  | "data"
  | "ask"
  | "analysis"
  | "graph"
  | "ml"
  | "monitoring"
  | "health";

export interface HealthResponse {
  status: "healthy" | "degraded";
  checks: {
    duckdb: string;
    storage: string;
  };
}

export interface DatasetSummary {
  table_name: string;
  version: number;
  rows_clean: number;
  domain: string;
  clean_score: number;
  report: {
    version: number;
    title: string;
  } | null;
}

export interface ColumnProfile {
  name: string;
  type?: string;
  dtype?: string;
  logical_type?: string;
  null_count?: number;
  null_pct?: number;
  unique_count?: number;
  distinct_count?: number;
  min?: number | string | null;
  max?: number | string | null;
  mean?: number | null;
  median?: number | null;
  sample_values?: unknown[];
  is_primary_key_candidate?: boolean;
  is_foreign_key_candidate?: boolean;
  is_kpi_candidate?: boolean;
}

export interface DatasetReport {
  table_name: string;
  version: number;
  rows_raw: number;
  rows_clean: number;
  columns_count: number;
  ingestion?: {
    filename?: string;
    format?: string;
    file_size_bytes?: number;
    encoding?: string;
    delimiter?: string;
    available_sheets?: string[];
    selected_sheet?: string | null;
  };
  quality?: {
    raw_score: number;
    clean_score: number;
    issues?: string[];
    suggestions?: string[];
  };
  domain?: {
    domain: string;
    confidence: number;
    reason?: string;
    likely_kpis?: string[];
    likely_dimensions?: string[];
    suggested_questions?: string[];
  };
  profile?: {
    columns?: ColumnProfile[];
    [key: string]: unknown;
  };
  quality_health?: {
    score?: number;
    missing_pct?: number;
    duplicate_pct?: number;
    duplicate_rows?: number;
    type_issues?: number;
    total_rows?: number;
    total_columns?: number;
  };
  cleaning_summary?: Record<string, unknown>;
  title?: string;
  dataset_type?: string;
  key_entity?: string;
  generated_at?: string;
  key_metrics?: Array<{
    name: string;
    value: string | number;
    unit?: string;
    [key: string]: unknown;
  }>;
  charts?: ChartSpec[];
  executive_summary?: string;
  sections?: Array<{
    title: string;
    summary?: string;
    bullets?: string[];
    findings?: string[];
    [key: string]: unknown;
  }>;
  recommendations?: string[];
  data_limitations?: string[];
}

export interface RemovedColumnInfo {
  column: string;
  reason: string;
}

export interface UploadPreviewResponse {
  preview_id: string;
  table_name: string;
  ingestion: {
    filename: string;
    format: string;
    file_size_bytes: number;
    encoding?: string;
    delimiter?: string;
    available_sheets?: string[];
    selected_sheet?: string | null;
  };
  raw_shape: [number, number];
  clean_shape: [number, number];
  raw_columns?: string[];
  clean_columns?: string[];
  removed_columns?: RemovedColumnInfo[];
  raw_sample: Record<string, unknown>[];
  clean_sample: Record<string, unknown>[];
  cleaning: {
    raw_score?: number;
    clean_score?: number;
    quality_score?: number;
    rows_before?: number;
    rows_after?: number;
    rows_removed?: number;
    duplicates_removed?: number;
    empty_columns_dropped?: string[];
    removed_columns?: RemovedColumnInfo[];
    removed_rows?: Record<string, unknown>[];
    columns_renamed?: Record<string, string> | string[];
    type_conversions?: Record<string, string> | string[];
    audit_trail?: Array<Record<string, unknown>>;
    suggestions?: string[];
    issues?: string[];
    [key: string]: unknown;
  };
  warnings: string[];
}

export interface JobAcceptedResponse {
  job_id: string;
  status: string;
  total_files: number;
  status_url: string;
  result_url: string;
}

export interface JobStatusResponse {
  job_id: string;
  status: "queued" | "running" | "completed" | "failed" | string;
  stage?: string;
  total_files: number;
  completed_files: number;
  created_at?: string;
  started_at?: string;
  finished_at?: string;
  elapsed_seconds?: number;
  error?: string;
  warning?: string;
}

export interface JobResultResponse {
  table?: string;
  rows?: number;
  tables?: string[];
  uploaded?: Array<Record<string, unknown>>;
  cleaning?: Record<string, unknown>;
  report?: DatasetReport;
  relationships?: TableRelationship[];
  detected_relationships?: TableRelationship[];
}

export interface TableRelationship {
  id: string;
  from_table: string;
  from_column: string;
  to_table: string;
  to_column: string;
  confidence: number;
  overlap_ratio: number;
  cardinality: string;
  status: "suggested" | "confirmed" | "rejected" | string;
}

export interface DatasetVersion {
  table_name: string;
  version: number;
  rows_clean: number;
  columns_count: number;
  clean_score: number;
  raw_score: number;
  created_at: string;
}

export interface VersionComparison {
  comparison_id: string;
  table_name: string;
  from_version: number;
  to_version: number;
  added_columns: string[];
  removed_columns: string[];
  type_changes: Array<{
    column: string;
    from_type: string;
    to_type: string;
  }>;
  quality_comparison: {
    from_clean_score: number;
    to_clean_score: number;
    score_delta: number;
    from_rows: number;
    to_rows: number;
    row_delta: number;
  };
  kpi_comparisons: Array<{
    column: string;
    from_mean: number | null;
    to_mean: number | null;
    mean_delta: number | null;
    from_max: number | null;
    to_max: number | null;
  }>;
  record_comparison: {
    status: string;
    key_column?: string;
    added_records?: number;
    removed_records?: number;
    modified_records?: number;
    unchanged_records?: number;
    added_keys_sample?: unknown[];
    removed_keys_sample?: unknown[];
  };
  created_at: string;
}

export interface ChartSpec {
  type?: string;
  chart_type?: string;
  title?: string;
  x?: string;
  y?: string | string[];
  x_col?: string;
  y_col?: string;
  series?: string;
  data?: Record<string, unknown>[];
  [key: string]: unknown;
}

export interface QueryResponse {
  question: string;
  original_question?: string;
  history?: Array<Record<string, string>>;
  dataset_overview?: string;
  plan?: Record<string, unknown>;
  results: Record<string, unknown>[];
  columns: string[];
  answer: string;
  key_insights: string[];
  limitations: string[];
  recommendations: string[];
  follow_up_questions: string[];
  insight?: string;
  sql_explanation?: string | null;
  ambiguity_warnings?: string[];
  chart?: ChartSpec | null;
  anomaly: boolean;
  anomaly_details?: Record<string, unknown> | null;
  anomaly_result?: Record<string, unknown>;
  error?: string | null;
  sql_attempts?: Array<Record<string, unknown>>;
  retry_count?: number;
  final_sql?: string | null;
  schema_context?: string;
  analysis_id?: string | null;
}

export interface SQLResponse {
  sql: string;
  columns: string[];
  results: Record<string, unknown>[];
  row_count: number;
  elapsed_ms: number;
}

export interface AnalysisHistoryItem {
  analysis_id: string;
  table_name: string;
  dataset_version?: number | null;
  question: string;
  generated_sql: string;
  executed_at: string;
  status: string;
  error?: string | null;
  row_count?: number | null;
  columns: string[];
  result_snapshot: Record<string, unknown>[];
  chart?: ChartSpec | null;
  answer: string;
  key_insights: string[];
  recommendations: string[];
  limitations: string[];
  sql_explanation?: string | null;
}

export interface DrilldownResponse {
  table_name: string;
  filters: Record<string, unknown>;
  group_by: string | null;
  sql: string;
  results: Record<string, unknown>[];
  columns: string[];
  chart?: ChartSpec | null;
  kpi_cards: Array<{
    label?: string;
    title?: string;
    name?: string;
    value: string | number;
    unit?: string;
    [key: string]: unknown;
  }>;
  hierarchy: string[];
}

export type MLTaskType =
  | "anomaly"
  | "forecast"
  | "segment"
  | "churn"
  | "root_cause";

export interface MLAnalyzeRequest {
  table_name: string;
  task: MLTaskType;
  date_col?: string | null;
  value_col?: string | null;
  target_col?: string | null;
  horizon?: number;
}

export interface MLAnomalyResponse {
  anomaly_rows: Array<Record<string, unknown> & { _anomaly_score?: number }>;
  anomaly_count: number;
  anomaly_columns: string[];
  affected_metric: string | null;
  has_anomaly: boolean;
  anomaly_scores: number[];
  method: "isolation_forest" | "z_score_fallback" | "skipped" | string;
  severity: "high" | "medium" | "none" | string;
}

export interface MLForecastResponse {
  status: "completed" | "skipped";
  reason?: string;
  date_column?: string;
  value_column?: string;
  frequency?: "weekly" | "monthly" | string;
  historical?: Array<{ period: string; actual: number }>;
  forecast?: Array<{
    period: string;
    forecast: number;
    lower_95: number;
    upper_95: number;
  }>;
  model_performance?: {
    model: string;
    train_periods: number;
    test_periods: number;
    mae: number;
    rmse: number;
    mape_pct: number;
  };
  assumptions?: string[];
  limitations?: string[];
}

export interface MLSegmentResponse {
  status: "completed" | "skipped";
  reason?: string;
  features_used?: string[];
  n_clusters?: number;
  silhouette_score?: number;
  cluster_profiles?: Array<{
    segment_id: number | string;
    size: number;
    share_pct: number;
    feature_means: Record<string, number>;
  }>;
  assumptions?: string[];
  limitations?: string[];
}

export interface MLChurnResponse {
  status: "completed" | "skipped";
  reason?: string;
  target_column?: string;
  features_used?: string[];
  positive_rate_pct?: number;
  model_performance?: {
    model: string;
    train_rows: number;
    test_rows: number;
    accuracy: number;
    precision: number;
    recall: number;
    f1: number;
    roc_auc: number;
  };
  top_risk_factors?: Array<{
    feature: string;
    coefficient: number;
    direction: string;
  }>;
  limitations?: string[];
}

export interface MLRootCauseResponse {
  status: "completed" | "skipped";
  reason?: string;
  affected_metric?: string;
  comparison_mode?: string;
  baseline_period?: string;
  current_period?: string;
  baseline_mean?: number;
  current_mean?: number;
  mean_delta?: number;
  pct_change?: number | null;
  top_contributors?: Array<{
    dimension: string;
    category: string;
    baseline_total: number;
    current_total: number;
    delta: number;
    contribution_pct: number;
  }>;
  related_metrics?: Array<{
    metric: string;
    pearson_correlation: number;
    relationship: string;
  }>;
  explanation?: string;
  limitations?: string[];
}

export interface ActivityEvent {
  event_id: string;
  event_type: string;
  title: string;
  message: string;
  table_name?: string | null;
  severity: "info" | "warning" | "high" | "critical" | string;
  metadata?: Record<string, unknown>;
  created_at: string;
}

export interface KPIMonitor {
  rule_id: string;
  table_name: string;
  metric: string;
  operator: string;
  threshold: number | null;
  pct_change_threshold: number | null;
  date_col: string | null;
  enabled: boolean;
  created_at: string;
}

export interface Investigation {
  investigation_id: string;
  table_name: string;
  metric: string;
  trigger_reason: string;
  severity: string;
  executive_summary: string;
  report?: Record<string, unknown>;
  notification_status: string;
  created_at: string;
}

export interface ScheduledReport {
  schedule_id: string;
  table_name: string;
  frequency: "daily" | "weekly" | "monthly" | string;
  date_col: string | null;
  value_col: string | null;
  recipient: string;
  enabled: boolean;
  next_run_at: string | null;
  last_run_at: string | null;
  created_at: string;
}

export interface ScheduleRun {
  run_id: string;
  schedule_id: string;
  table_name: string;
  status: string;
  executive_summary?: string;
  report?: Record<string, unknown>;
  notification_status: string;
  error?: string | null;
  executed_at: string;
}

export interface CleanTransformationStep {
  step: string;
  action: string;
  rows_before: number;
  rows_after: number;
  columns_affected: number;
  cells_modified?: number;
  detail: string;
}

export interface CleanOptions {
  drop_duplicates?: boolean;
  drop_negative_values?: boolean;
  drop_invalid_dates?: boolean;
  drop_missing_critical?: boolean;
  normalize_casing?: boolean;
  impute_nulls?: boolean;
}

export interface CleanPreviewResponse {
  dry_run: boolean;
  table_name: string;
  rows_before: number;
  rows_after: number;
  columns_before: string[];
  columns_after: string[];
  removed_columns?: RemovedColumnInfo[];
  column_mapping: Record<string, string>;
  transformations: CleanTransformationStep[];
  removed_rows?: Record<string, unknown>[];
  drop_duplicates?: boolean;
  drop_negative_values?: boolean;
  drop_invalid_dates?: boolean;
  drop_missing_critical?: boolean;
  cells_changed?: number;
  has_changes?: boolean;
  report: Record<string, unknown>;
  warnings: string[];
  before_preview: Record<string, unknown>[];
  after_preview: Record<string, unknown>[];
}

export interface ApplyCleanResponse {
  table_name: string;
  version: number;
  rows_before: number;
  rows_after: number;
  columns_before: string[];
  columns_after: string[];
  removed_columns?: RemovedColumnInfo[];
  raw_score: number;
  clean_score: number;
  transformations: CleanTransformationStep[];
  removed_rows?: Record<string, unknown>[];
  warnings: string[];
  report: DatasetReport;
}
