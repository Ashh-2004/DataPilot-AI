import type {
  ActivityEvent,
  AnalysisHistoryItem,
  ApplyCleanResponse,
  CleanOptions,
  CleanPreviewResponse,
  DatasetReport,
  DatasetSummary,
  DatasetVersion,
  DrilldownResponse,
  HealthResponse,
  Investigation,
  JobAcceptedResponse,
  JobResultResponse,
  JobStatusResponse,
  KPIMonitor,
  MLAnalyzeRequest,
  QueryResponse,
  ScheduledReport,
  ScheduleRun,
  SQLResponse,
  TableRelationship,
  UploadPreviewResponse,
  VersionComparison,
} from "../types/api";

const API_BASE = "/api";
const STORAGE_API_KEY = "datapilot_api_key";
const STORAGE_ADMIN_KEY = "datapilot_admin_key";

export class ApiError extends Error {
  status: number;
  detail: string;

  constructor(status: number, detail: string) {
    super(detail);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }
}

export function getStoredKeys(): { apiKey: string; adminKey: string } {
  return {
    apiKey: localStorage.getItem(STORAGE_API_KEY) ?? "",
    adminKey: localStorage.getItem(STORAGE_ADMIN_KEY) ?? "",
  };
}

export function saveStoredKeys(apiKey: string, adminKey: string): void {
  if (apiKey.trim()) {
    localStorage.setItem(STORAGE_API_KEY, apiKey.trim());
  } else {
    localStorage.removeItem(STORAGE_API_KEY);
  }
  if (adminKey.trim()) {
    localStorage.setItem(STORAGE_ADMIN_KEY, adminKey.trim());
  } else {
    localStorage.removeItem(STORAGE_ADMIN_KEY);
  }
}

async function request<T>(
  path: string,
  options: RequestInit & { useAdmin?: boolean } = {}
): Promise<T> {
  const { useAdmin = false, headers: customHeaders, ...rest } = options;
  const { apiKey, adminKey } = getStoredKeys();
  const token = useAdmin ? adminKey || apiKey : apiKey;

  const headers = new Headers(customHeaders);
  if (token) {
    headers.set("X-API-Key", token);
  }
  if (
    rest.body &&
    !(rest.body instanceof FormData) &&
    !headers.has("Content-Type")
  ) {
    headers.set("Content-Type", "application/json");
  }

  const res = await fetch(`${API_BASE}${path}`, {
    ...rest,
    headers,
  });

  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const text = await res.text();
      if (text) {
        try {
          const json = JSON.parse(text);
          detail =
            json.detail || json.error || json.message || JSON.stringify(json);
        } catch {
          detail = text;
        }
      }
    } catch {
      // ignore body read error
    }
    throw new ApiError(res.status, detail);
  }

  const contentType = res.headers.get("content-type") || "";
  if (contentType.includes("application/json")) {
    return (await res.json()) as T;
  }
  return (await res.text()) as unknown as T;
}

export const api = {
  // Health & Metrics
  health: async (): Promise<HealthResponse> => {
    const res = await fetch(`${API_BASE}/health`);
    const data = (await res.json()) as HealthResponse;
    return data;
  },

  metricsText: () => request<string>("/metrics"),

  // Datasets & Reports
  listDatasets: () => request<DatasetSummary[]>("/datasets"),

  deleteDataset: (name: string) =>
    request<{ table_name: string; dropped_tables: string[]; deleted: boolean }>(
      `/datasets/${encodeURIComponent(name)}`,
      { method: "DELETE", useAdmin: true }
    ),

  getDatasetReport: async (name: string, version?: number | null) => {
    const qs = version != null ? `?version=${version}` : "";
    const raw = await request<DatasetReport & { key_metrics?: unknown }>(
      `/datasets/${encodeURIComponent(name)}/report${qs}`
    );
    // Normalize key_metrics whether backend returns a dict or an array
    let normalizedMetrics: DatasetReport["key_metrics"] = [];
    if (Array.isArray(raw.key_metrics)) {
      normalizedMetrics = raw.key_metrics as DatasetReport["key_metrics"];
    } else if (raw.key_metrics && typeof raw.key_metrics === "object") {
      normalizedMetrics = Object.entries(
        raw.key_metrics as Record<string, unknown>
      ).map(([k, v]) => ({
        name: k,
        value: typeof v === "number" || typeof v === "string" ? v : String(v ?? "—"),
      }));
    }
    return {
      ...raw,
      key_metrics: normalizedMetrics,
    } as DatasetReport;
  },

  getDatasetReportHtml: (name: string, version?: number | null) => {
    const qs = version != null ? `?version=${version}` : "";
    return request<string>(
      `/datasets/${encodeURIComponent(name)}/report.html${qs}`
    );
  },

  appendRecords: (name: string, records: Record<string, unknown>[]) =>
    request<{
      table_name: string;
      appended_rows: number;
      events_emitted: ActivityEvent[];
    }>(`/datasets/${encodeURIComponent(name)}/records`, {
      method: "POST",
      body: JSON.stringify({ records }),
    }),

  listVersions: (name: string) =>
    request<DatasetVersion[]>(
      `/datasets/${encodeURIComponent(name)}/versions`
    ),

  compareVersions: (
    name: string,
    fromVersion?: number | null,
    toVersion?: number | null
  ) => {
    const params = new URLSearchParams();
    if (fromVersion != null) params.set("from_version", String(fromVersion));
    if (toVersion != null) params.set("to_version", String(toVersion));
    const qs = params.toString() ? `?${params.toString()}` : "";
    return request<VersionComparison>(
      `/datasets/${encodeURIComponent(name)}/compare${qs}`
    );
  },

  listComparisons: (name: string, limit = 20) =>
    request<VersionComparison[]>(
      `/datasets/${encodeURIComponent(name)}/comparisons?limit=${limit}`
    ),

  previewCleanDataset: (name: string, options?: CleanOptions) =>
    request<CleanPreviewResponse>(
      `/datasets/${encodeURIComponent(name)}/clean/preview`,
      {
        method: "POST",
        body: options ? JSON.stringify(options) : undefined,
      }
    ),

  applyCleanDataset: (name: string, options?: CleanOptions) =>
    request<ApplyCleanResponse>(
      `/datasets/${encodeURIComponent(name)}/clean`,
      {
        method: "POST",
        body: options ? JSON.stringify(options) : undefined,
      }
    ),

  downloadDatasetCsv: (name: string) =>
    request<string>(`/datasets/${encodeURIComponent(name)}/download?format=csv`),

  // Upload & Preview & Jobs
  previewUpload: (file: File, sheetName?: string) => {
    const form = new FormData();
    form.append("file", file);
    if (sheetName) form.append("sheet_name", sheetName);
    return request<UploadPreviewResponse>("/upload/preview", {
      method: "POST",
      body: form,
    });
  },

  approvePreview: (previewId: string) =>
    request<JobAcceptedResponse>(
      `/upload/approve/${encodeURIComponent(previewId)}`,
      { method: "POST" }
    ),

  rejectPreview: (previewId: string) =>
    request<{ message: string }>(
      `/upload/reject/${encodeURIComponent(previewId)}`,
      { method: "POST" }
    ),

  uploadFiles: (
    files: File[],
    options?: { sheetName?: string; tableName?: string }
  ) => {
    const form = new FormData();
    if (files.length === 1) {
      form.append("file", files[0]);
    } else {
      files.forEach((f) => form.append("files", f));
    }
    if (options?.sheetName) form.append("sheet_name", options.sheetName);
    if (options?.tableName) form.append("table_name", options.tableName);
    return request<JobAcceptedResponse>("/upload", {
      method: "POST",
      body: form,
    });
  },

  getJobStatus: (jobId: string) =>
    request<JobStatusResponse>(`/jobs/${encodeURIComponent(jobId)}`),

  getJobResult: (jobId: string) =>
    request<JobResultResponse>(`/jobs/${encodeURIComponent(jobId)}/result`),

  resetWorkspace: () =>
    request<{ message: string }>("/reset", {
      method: "POST",
      useAdmin: true,
    }),

  // Relationships
  listRelationships: (status?: string) => {
    const qs = status ? `?status=${encodeURIComponent(status)}` : "";
    return request<TableRelationship[]>(`/relationships${qs}`);
  },

  detectRelationships: () =>
    request<TableRelationship[]>("/relationships/detect", { method: "POST" }),

  createRelationship: (payload: Omit<TableRelationship, "id"> & { id?: string }) =>
    request<{ message: string; id: string }>("/relationships", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  confirmRelationship: (id: string) =>
    request<{ message: string }>(
      `/relationships/${encodeURIComponent(id)}/confirm`,
      { method: "POST" }
    ),

  rejectRelationship: (id: string) =>
    request<{ message: string }>(
      `/relationships/${encodeURIComponent(id)}/reject`,
      { method: "POST" }
    ),

  deleteRelationship: (id: string) =>
    request<{ message: string }>(`/relationships/${encodeURIComponent(id)}`, {
      method: "DELETE",
      useAdmin: true,
    }),

  // Query, SQL & History
  askQuery: (
    question: string,
    history: Array<Record<string, string>> = [],
    tableName?: string | null
  ) =>
    request<QueryResponse>("/query", {
      method: "POST",
      body: JSON.stringify({
        question,
        history: history.slice(-8),
        ...(tableName ? { table_name: tableName } : {}),
      }),
    }),

  runSql: (sql: string) =>
    request<SQLResponse>("/sql", {
      method: "POST",
      body: JSON.stringify({ sql }),
    }),

  drilldown: (payload: {
    table_name: string;
    filters?: Record<string, unknown>;
    group_by?: string | null;
    metric_col?: string | null;
    limit?: number;
  }) =>
    request<DrilldownResponse>("/query/drilldown", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  listHistory: (params?: {
    limit?: number;
    offset?: number;
    table_name?: string;
    q?: string;
  }) => {
    const sp = new URLSearchParams();
    if (params?.limit != null) sp.set("limit", String(params.limit));
    if (params?.offset != null) sp.set("offset", String(params.offset));
    if (params?.table_name) sp.set("table_name", params.table_name);
    if (params?.q) sp.set("q", params.q);
    const qs = sp.toString() ? `?${sp.toString()}` : "";
    return request<AnalysisHistoryItem[]>(`/history${qs}`);
  },

  searchHistory: (q: string, tableName?: string, limit = 50) => {
    const sp = new URLSearchParams({ q, limit: String(limit) });
    if (tableName) sp.set("table_name", tableName);
    return request<AnalysisHistoryItem[]>(`/history/search?${sp.toString()}`);
  },

  getHistoryItem: (analysisId: string) =>
    request<AnalysisHistoryItem>(
      `/history/${encodeURIComponent(analysisId)}`
    ),

  deleteHistoryItem: (analysisId: string) =>
    request<{ message: string }>(
      `/history/${encodeURIComponent(analysisId)}`,
      { method: "DELETE", useAdmin: true }
    ),

  // ML Intelligence
  analyzeML: <T = Record<string, unknown>>(payload: MLAnalyzeRequest) =>
    request<T>("/ml/analyze", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  // Events & Automation
  listEvents: (params?: {
    limit?: number;
    event_type?: string;
    table_name?: string;
  }) => {
    const sp = new URLSearchParams();
    if (params?.limit != null) sp.set("limit", String(params.limit));
    if (params?.event_type) sp.set("event_type", params.event_type);
    if (params?.table_name) sp.set("table_name", params.table_name);
    const qs = sp.toString() ? `?${sp.toString()}` : "";
    return request<ActivityEvent[]>(`/events${qs}`);
  },

  checkEventUpdates: () =>
    request<{ events_emitted: ActivityEvent[] }>("/events/check-updates", {
      method: "POST",
    }),

  createThresholdRule: (payload: {
    table_name: string;
    metric: string;
    operator: string;
    threshold: number;
  }) =>
    request<{
      table_name: string;
      metric: string;
      operator: string;
      threshold: number;
    }>("/events/thresholds", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  createMonitor: (payload: {
    table_name: string;
    metric: string;
    operator: string;
    threshold?: number | null;
    pct_change_threshold?: number | null;
    date_col?: string | null;
    enabled?: boolean;
  }) =>
    request<KPIMonitor>("/automation/monitors", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  listMonitors: () => request<KPIMonitor[]>("/automation/monitors"),

  evaluateMonitors: () =>
    request<{ triggered: number; investigations: Investigation[] }>(
      "/automation/monitors/evaluate",
      { method: "POST" }
    ),

  listInvestigations: (limit = 50) =>
    request<Investigation[]>(`/automation/investigations?limit=${limit}`),

  createSchedule: (payload: {
    table_name: string;
    frequency: string;
    date_col?: string | null;
    value_col?: string | null;
    recipient?: string;
    enabled?: boolean;
    next_run_at?: string | null;
  }) =>
    request<ScheduledReport>("/automation/schedules", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  listSchedules: () => request<ScheduledReport[]>("/automation/schedules"),

  runScheduleNow: (scheduleId: string) =>
    request<ScheduleRun>(
      `/automation/schedules/${encodeURIComponent(scheduleId)}/run`,
      { method: "POST" }
    ),

  listScheduleRuns: (scheduleId?: string, limit = 50) => {
    const sp = new URLSearchParams({ limit: String(limit) });
    if (scheduleId) sp.set("schedule_id", scheduleId);
    return request<ScheduleRun[]>(
      `/automation/schedules/runs?${sp.toString()}`
    );
  },
};

export function buildWebSocketUrl(): string {
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  return `${proto}//${window.location.host}/ws/events`;
}

export async function buildAuthenticatedWebSocketUrl(): Promise<string> {
  const baseUrl = buildWebSocketUrl();
  try {
    const res = await request<{ ws_token: string; expires_in: number }>("/ws-token", {
      method: "POST",
    });
    if (res?.ws_token) {
      return `${baseUrl}?ws_token=${encodeURIComponent(res.ws_token)}`;
    }
  } catch {
    // Fall back to base URL if backend auth is disabled or /ws-token is unavailable
  }
  return baseUrl;
}
