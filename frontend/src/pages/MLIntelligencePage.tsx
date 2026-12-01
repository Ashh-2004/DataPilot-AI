import { useEffect, useMemo, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import {
  AlertTriangle,
  BrainCircuit,
  Database,
  Play,
  TrendingUp,
} from "lucide-react";
import {
  Area,
  Bar,
  BarChart,
  CartesianGrid,
  ComposedChart,
  Line,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api, ApiError } from "../api/client";
import { useApp } from "../context/AppContext";
import { transitionStandard } from "../lib/motion";
import type {
  DatasetReport,
  MLAnomalyResponse,
  MLChurnResponse,
  MLForecastResponse,
  MLRootCauseResponse,
  MLSegmentResponse,
  MLTaskType,
} from "../types/api";
import { DataTable } from "../components/data/DataTable";
import {
  EmptyState,
  ErrorBanner,
  LoadingSkeleton,
  PageHeader,
  StatusBadge,
} from "../components/ui/StateViews";

interface MLRunRecord {
  id: string;
  table: string;
  task: MLTaskType;
  timestamp: string;
  result: unknown;
}

const TASKS: Array<{
  id: MLTaskType;
  label: string;
  desc: string;
}> = [
  {
    id: "anomaly",
    label: "Anomaly detection",
    desc: "Isolation Forest with Z-score fallback",
  },
  {
    id: "forecast",
    label: "Time-series forecast",
    desc: "Ridge regression with 95% confidence bounds",
  },
  {
    id: "segment",
    label: "Segmentation",
    desc: "K-Means clustering with silhouette score",
  },
  {
    id: "churn",
    label: "Churn prediction",
    desc: "Logistic regression and feature coefficients",
  },
  {
    id: "root_cause",
    label: "Root cause analysis",
    desc: "Period delta and dimensional contributor attribution",
  },
];

const DARK_TOOLTIP = {
  backgroundColor: "#14161A",
  border: "1px solid rgba(242, 246, 249, 0.14)",
  borderRadius: "8px",
  fontSize: "12px",
  color: "#F4F1EA",
};

export function MLIntelligencePage() {
  const { datasets, selectedDataset, setActiveWorkspace } = useApp();

  const [task, setTask] = useState<MLTaskType>("anomaly");
  const [report, setReport] = useState<DatasetReport | null>(null);
  const [dateCol, setDateCol] = useState("");
  const [valueCol, setValueCol] = useState("");
  const [targetCol, setTargetCol] = useState("");
  const [horizon, setHorizon] = useState(6);

  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<unknown>(null);
  const [resultTask, setResultTask] = useState<MLTaskType | null>(null);
  const [runHistory, setRunHistory] = useState<MLRunRecord[]>([]);

  useEffect(() => {
    if (!selectedDataset) {
      setReport(null);
      return;
    }
    let cancelled = false;
    api
      .getDatasetReport(selectedDataset)
      .then((rep) => {
        if (cancelled) return;
        setReport(rep);
        const cols = rep.profile?.columns || [];
        const dates = cols.filter(
          (c) =>
            c.logical_type === "datetime" ||
            /date|time|timestamp/i.test(c.type || "") ||
            /date|time|month|year|day/i.test(c.name)
        );
        const nums = cols.filter(
          (c) =>
            c.logical_type === "numeric" ||
            /int|double|float|decimal|numeric|real|bigint/i.test(c.type || c.dtype || "")
        );
        const churnCols = cols.filter((c) =>
          /churn|status|active|retained|cancel/i.test(c.name)
        );
        setDateCol(dates[0]?.name || "");
        setValueCol(nums[0]?.name || "");
        setTargetCol(churnCols[0]?.name || "");
      })
      .catch(() => {
        if (!cancelled) setReport(null);
      });
    return () => {
      cancelled = true;
    };
  }, [selectedDataset]);

  const columns = useMemo(() => report?.profile?.columns || [], [report]);

  const handleRun = async () => {
    if (!selectedDataset) return;
    setRunning(true);
    setError(null);
    try {
      const res = await api.analyzeML({
        table_name: selectedDataset,
        task,
        date_col: dateCol || null,
        value_col: valueCol || null,
        target_col: targetCol || null,
        horizon,
      });
      setResult(res);
      setResultTask(task);
      setRunHistory((prev) => [
        {
          id: `ml-${Date.now()}`,
          table: selectedDataset,
          task,
          timestamp: new Date().toISOString(),
          result: res,
        },
        ...prev.slice(0, 9),
      ]);
    } catch (err) {
      setError(err instanceof ApiError ? err.detail : "ML execution failed.");
    } finally {
      setRunning(false);
    }
  };

  if (datasets.length === 0) {
    return (
      <div className="space-y-5">
        <PageHeader
          title="ML Intelligence"
          subtitle="Run anomaly detection, forecasting, clustering, churn modeling, and root cause attribution"
        />
        <EmptyState
          icon={<Database className="h-5 w-5" strokeWidth={1.5} />}
          title="No datasets available"
          description="Ingest a dataset in the Data Workspace to run machine learning models."
          action={
            <button
              type="button"
              onClick={() => setActiveWorkspace("data")}
              className="rounded-[7px] bg-[#D4A359] px-4 py-2 text-[13px] font-semibold text-[#0D0E11]"
            >
              Upload dataset
            </button>
          }
        />
      </div>
    );
  }

  const needsDate = task === "forecast";
  const needsValue = task === "forecast" || task === "root_cause";

  return (
    <div className="space-y-6">
      <PageHeader
        title="ML Intelligence"
        subtitle="Execute local scikit-learn and statistical models directly on DuckDB tables"
      />

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        <aside className="space-y-4 lg:col-span-4">
          <div className="dp-panel space-y-4 rounded-[10px] p-4">
            <div>
              <div className="mb-2 text-[12px] font-semibold text-[#F4F1EA]">
                1. Select model task
              </div>
              <div className="space-y-1.5">
                {TASKS.map((t) => {
                  const active = task === t.id;
                  return (
                    <button
                      key={t.id}
                      type="button"
                      onClick={() => setTask(t.id)}
                      className={`w-full rounded-[8px] border px-3 py-2 text-left transition-colors ${
                        active
                          ? "border-[#D4A359]/45 bg-[#1C1F25]"
                          : "border-[#F4F1EA]/[0.06] bg-[#0A0B0E] hover:border-[#F4F1EA]/15"
                      }`}
                    >
                      <div className="text-[12px] font-semibold text-[#F4F1EA]">
                        {t.label}
                      </div>
                      <div className="text-[11px] text-[#B5B0A6]">{t.desc}</div>
                    </button>
                  );
                })}
              </div>
            </div>

            <div className="space-y-3 border-t border-[#F4F1EA]/[0.08] pt-3">
              <div className="text-[12px] font-semibold text-[#F4F1EA]">
                2. Configure inputs ({selectedDataset})
              </div>

              {(task === "forecast" || task === "root_cause") && (
                <div>
                  <label className="block text-[11px] font-medium text-[#B5B0A6]">
                    Date column {needsDate ? "*" : "(optional)"}
                  </label>
                  <select
                    value={dateCol}
                    onChange={(e) => setDateCol(e.target.value)}
                    className="mt-1 h-8 w-full rounded-[6px] border border-[#F4F1EA]/10 bg-[#0A0B0E] px-2.5 text-[12px] text-[#F4F1EA]"
                  >
                    <option value="">Select date column</option>
                    {columns.map((c) => (
                      <option key={c.name} value={c.name}>
                        {c.name}
                      </option>
                    ))}
                  </select>
                </div>
              )}

              {(task === "forecast" || task === "root_cause") && (
                <div>
                  <label className="block text-[11px] font-medium text-[#B5B0A6]">
                    Value / Metric column {needsValue ? "*" : ""}
                  </label>
                  <select
                    value={valueCol}
                    onChange={(e) => setValueCol(e.target.value)}
                    className="mt-1 h-8 w-full rounded-[6px] border border-[#F4F1EA]/10 bg-[#0A0B0E] px-2.5 text-[12px] text-[#F4F1EA]"
                  >
                    <option value="">Select metric column</option>
                    {columns.map((c) => (
                      <option key={c.name} value={c.name}>
                        {c.name}
                      </option>
                    ))}
                  </select>
                </div>
              )}

              {task === "forecast" && (
                <div>
                  <label className="block text-[11px] font-medium text-[#B5B0A6]">
                    Forecast horizon (periods)
                  </label>
                  <input
                    type="number"
                    min={1}
                    max={36}
                    value={horizon}
                    onChange={(e) => setHorizon(Number(e.target.value) || 6)}
                    className="mt-1 h-8 w-full rounded-[6px] border border-[#F4F1EA]/10 bg-[#0A0B0E] px-2.5 font-mono text-[12px] text-[#F4F1EA]"
                  />
                </div>
              )}

              {task === "churn" && (
                <div>
                  <label className="block text-[11px] font-medium text-[#B5B0A6]">
                    Target column (optional)
                  </label>
                  <select
                    value={targetCol}
                    onChange={(e) => setTargetCol(e.target.value)}
                    className="mt-1 h-8 w-full rounded-[6px] border border-[#F4F1EA]/10 bg-[#0A0B0E] px-2.5 text-[12px] text-[#F4F1EA]"
                  >
                    <option value="">Auto-detect target</option>
                    {columns.map((c) => (
                      <option key={c.name} value={c.name}>
                        {c.name}
                      </option>
                    ))}
                  </select>
                </div>
              )}

              <button
                type="button"
                onClick={handleRun}
                disabled={
                  running ||
                  (needsDate && !dateCol) ||
                  (needsValue && !valueCol)
                }
                className="inline-flex h-9 w-full items-center justify-center gap-2 rounded-[7px] bg-[#D4A359] text-[12px] font-semibold text-[#0D0E11] transition-colors hover:bg-[#D4A359]/90 disabled:opacity-45"
              >
                <Play className="h-3.5 w-3.5" strokeWidth={1.5} />
                {running ? "Running model" : "Execute analysis"}
              </button>
            </div>
          </div>

          {runHistory.length > 0 && (
            <div className="dp-panel rounded-[10px] p-4">
              <div className="mb-2 text-[12px] font-semibold text-[#F4F1EA]">
                Session model runs
              </div>
              <div className="space-y-1.5">
                {runHistory.map((r) => (
                  <button
                    key={r.id}
                    type="button"
                    onClick={() => {
                      setResult(r.result);
                      setResultTask(r.task);
                    }}
                    className="flex w-full items-center justify-between rounded-[6px] border border-[#F4F1EA]/[0.06] bg-[#0A0B0E] px-2.5 py-2 text-left text-[11px] transition-colors hover:border-[#F4F1EA]/18"
                  >
                    <span className="font-mono text-[#F4F1EA]">
                      {r.task} · {r.table}
                    </span>
                    <span className="text-[#7C7870]">
                      {new Date(r.timestamp).toLocaleTimeString([], {
                        hour: "2-digit",
                        minute: "2-digit",
                      })}
                    </span>
                  </button>
                ))}
              </div>
            </div>
          )}
        </aside>

        <div className="space-y-4 lg:col-span-8">
          {error && <ErrorBanner message={error} />}

          <AnimatePresence mode="wait">
            {running ? (
              <motion.div
                key="loading"
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                exit={{ opacity: 0 }}
                className="dp-panel rounded-[10px] p-6"
              >
                <LoadingSkeleton rows={6} />
              </motion.div>
            ) : !result ? (
              <motion.div
                key="empty"
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                exit={{ opacity: 0 }}
              >
                <EmptyState
                  icon={<BrainCircuit className="h-5 w-5" strokeWidth={1.5} />}
                  title="Ready to run ML analysis"
                  description="Choose a model task and configure your columns on the left, then execute to inspect genuine model outputs and explanations."
                />
              </motion.div>
            ) : (
              <motion.div
                key={`result-${resultTask}`}
                initial={{ opacity: 0, y: 8 }}
                animate={{ opacity: 1, y: 0 }}
                transition={transitionStandard}
              >
                <MLResultView task={resultTask || task} data={result} />
              </motion.div>
            )}
          </AnimatePresence>
        </div>
      </div>
    </div>
  );
}

function MLResultView({ task, data }: { task: MLTaskType; data: unknown }) {
  if (task === "anomaly") {
    const r = data as MLAnomalyResponse;
    return (
      <div className="space-y-4">
        <div className="dp-panel flex flex-wrap items-center justify-between gap-3 rounded-[10px] p-4">
          <div className="flex items-center gap-3">
            <AlertTriangle
              className={`h-5 w-5 ${
                r.has_anomaly ? "text-[#D49A45]" : "text-[#4CA87A]"
              }`}
              strokeWidth={1.5}
            />
            <div>
              <div className="text-[14px] font-semibold text-[#F4F1EA]">
                {r.has_anomaly
                  ? `${r.anomaly_count} anomalous record(s) detected`
                  : "No significant anomalies detected"}
              </div>
              <div className="text-[12px] text-[#B5B0A6]">
                Method: <span className="font-mono">{r.method}</span>
                {r.affected_metric ? ` · Metric: ${r.affected_metric}` : ""}
              </div>
            </div>
          </div>
          <StatusBadge
            tone={
              r.severity === "high"
                ? "danger"
                : r.severity === "medium"
                ? "warning"
                : "success"
            }
          >
            Severity: {r.severity}
          </StatusBadge>
        </div>

        {r.anomaly_rows && r.anomaly_rows.length > 0 && (
          <DataTable
            rows={r.anomaly_rows}
            pageSize={10}
            exportFilename="datapilot-anomalies.csv"
          />
        )}
      </div>
    );
  }

  if (task === "forecast") {
    const r = data as MLForecastResponse;
    if (r.status === "skipped") {
      return <ErrorBanner message={r.reason || "Forecast skipped."} />;
    }
    const combined = [
      ...(r.historical || []).map((h) => ({
        period: h.period,
        actual: h.actual,
        forecast: null as number | null,
        upper_95: null as number | null,
      })),
      ...(r.forecast || []).map((f) => ({
        period: f.period,
        actual: null as number | null,
        forecast: f.forecast,
        upper_95: f.upper_95,
      })),
    ];

    return (
      <div className="space-y-4">
        {r.model_performance && (
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            <div className="dp-panel rounded-[10px] p-3.5">
              <div className="text-[11px] text-[#7C7870]">Model</div>
              <div className="mt-1 font-mono text-[13px] font-semibold text-[#F4F1EA]">
                {r.model_performance.model}
              </div>
            </div>
            <div className="dp-panel rounded-[10px] p-3.5">
              <div className="text-[11px] text-[#7C7870]">MAE</div>
              <div className="mt-1 tabular-nums font-mono text-[15px] font-semibold text-[#F4F1EA]">
                {r.model_performance.mae.toFixed(2)}
              </div>
            </div>
            <div className="dp-panel rounded-[10px] p-3.5">
              <div className="text-[11px] text-[#7C7870]">RMSE</div>
              <div className="mt-1 tabular-nums font-mono text-[15px] font-semibold text-[#F4F1EA]">
                {r.model_performance.rmse.toFixed(2)}
              </div>
            </div>
            <div className="dp-panel rounded-[10px] p-3.5">
              <div className="text-[11px] text-[#7C7870]">MAPE</div>
              <div className="mt-1 tabular-nums font-mono text-[15px] font-semibold text-[#F4F1EA]">
                {r.model_performance.mape_pct.toFixed(1)}%
              </div>
            </div>
          </div>
        )}

        <div className="dp-panel rounded-[10px] p-4">
          <div className="mb-3 flex items-center gap-2 text-[13px] font-medium text-[#F4F1EA]">
            <TrendingUp className="h-4 w-4 text-[#4CA87A]" strokeWidth={1.5} />
            Historical vs. forecast ({r.value_column})
          </div>
          <div style={{ width: "100%", height: 300 }}>
            <ResponsiveContainer width="100%" height="100%">
              <ComposedChart data={combined}>
                <CartesianGrid strokeDasharray="3 3" stroke="#F4F1EA" strokeOpacity={0.07} />
                <XAxis dataKey="period" tick={{ fontSize: 11, fill: "#B5B0A6" }} />
                <YAxis tick={{ fontSize: 11, fill: "#B5B0A6" }} />
                <Tooltip contentStyle={DARK_TOOLTIP} />
                <Area
                  type="monotone"
                  dataKey="upper_95"
                  fill="#D4A359"
                  fillOpacity={0.14}
                  stroke="none"
                />
                <Line
                  type="monotone"
                  dataKey="actual"
                  stroke="#4CA87A"
                  strokeWidth={2}
                  dot={false}
                />
                <Line
                  type="monotone"
                  dataKey="forecast"
                  stroke="#D4A359"
                  strokeDasharray="5 5"
                  strokeWidth={2}
                />
              </ComposedChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>
    );
  }

  if (task === "segment") {
    const r = data as MLSegmentResponse;
    if (r.status === "skipped") {
      return <ErrorBanner message={r.reason || "Segmentation skipped."} />;
    }
    return (
      <div className="space-y-4">
        <div className="dp-panel flex flex-wrap items-center justify-between gap-3 rounded-[10px] p-4">
          <div>
            <div className="text-[14px] font-semibold text-[#F4F1EA]">
              {r.n_clusters} clusters discovered
            </div>
            <div className="text-[12px] text-[#B5B0A6]">
              Features: {r.features_used?.join(", ")}
            </div>
          </div>
          {r.silhouette_score != null && (
            <StatusBadge tone="neutral">
              Silhouette: {r.silhouette_score.toFixed(3)}
            </StatusBadge>
          )}
        </div>

        {r.cluster_profiles && (
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            {r.cluster_profiles.map((cp) => (
              <div
                key={String(cp.segment_id)}
                className="dp-panel rounded-[10px] p-4"
              >
                <div className="flex items-center justify-between">
                  <span className="font-mono text-[13px] font-semibold text-[#F4F1EA]">
                    Segment {cp.segment_id}
                  </span>
                  <StatusBadge tone="neutral">
                    {cp.size.toLocaleString()} ({cp.share_pct.toFixed(1)}%)
                  </StatusBadge>
                </div>
                <div className="mt-2.5 space-y-1 text-[12px]">
                  {Object.entries(cp.feature_means).map(([k, v]) => (
                    <div key={k} className="flex justify-between">
                      <span className="text-[#B5B0A6]">{k}</span>
                      <span className="tabular-nums font-mono text-[#F4F1EA]">
                        {v.toLocaleString(undefined, {
                          maximumFractionDigits: 2,
                        })}
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    );
  }

  if (task === "churn") {
    const r = data as MLChurnResponse;
    if (r.status === "skipped") {
      return <ErrorBanner message={r.reason || "Churn modeling skipped."} />;
    }
    return (
      <div className="space-y-4">
        {r.model_performance && (
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            <div className="dp-panel rounded-[10px] p-3.5">
              <div className="text-[11px] text-[#7C7870]">ROC AUC</div>
              <div className="mt-1 tabular-nums font-mono text-[16px] font-semibold text-[#4CA87A]">
                {r.model_performance.roc_auc.toFixed(3)}
              </div>
            </div>
            <div className="dp-panel rounded-[10px] p-3.5">
              <div className="text-[11px] text-[#7C7870]">Accuracy</div>
              <div className="mt-1 tabular-nums font-mono text-[16px] font-semibold text-[#F4F1EA]">
                {(r.model_performance.accuracy * 100).toFixed(1)}%
              </div>
            </div>
            <div className="dp-panel rounded-[10px] p-3.5">
              <div className="text-[11px] text-[#7C7870]">F1 Score</div>
              <div className="mt-1 tabular-nums font-mono text-[16px] font-semibold text-[#F4F1EA]">
                {r.model_performance.f1.toFixed(3)}
              </div>
            </div>
            <div className="dp-panel rounded-[10px] p-3.5">
              <div className="text-[11px] text-[#7C7870]">Positive rate</div>
              <div className="mt-1 tabular-nums font-mono text-[16px] font-semibold text-[#D49A45]">
                {(r.positive_rate_pct ?? 0).toFixed(1)}%
              </div>
            </div>
          </div>
        )}

        {r.top_risk_factors && r.top_risk_factors.length > 0 && (
          <div className="dp-panel rounded-[10px] p-4">
            <div className="mb-3 text-[13px] font-medium text-[#F4F1EA]">
              Top risk factors (Logistic regression coefficients)
            </div>
            <div style={{ width: "100%", height: 260 }}>
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={r.top_risk_factors} layout="vertical">
                  <CartesianGrid strokeDasharray="3 3" stroke="#F4F1EA" strokeOpacity={0.07} />
                  <XAxis type="number" tick={{ fontSize: 11, fill: "#B5B0A6" }} />
                  <YAxis
                    type="category"
                    dataKey="feature"
                    width={140}
                    tick={{ fontSize: 11, fill: "#F4F1EA" }}
                  />
                  <Tooltip contentStyle={DARK_TOOLTIP} />
                  <Bar dataKey="coefficient" fill="#D4A359" radius={[0, 4, 4, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        )}
      </div>
    );
  }

  const rc = data as MLRootCauseResponse;
  if (rc.status === "skipped") {
    return <ErrorBanner message={rc.reason || "Root cause analysis skipped."} />;
  }
  return (
    <div className="space-y-4">
      {rc.explanation && (
        <div className="dp-panel rounded-[10px] p-4 text-[13px] text-[#F4F1EA]">
          <div className="mb-1 text-[12px] font-semibold text-[#B5B0A6]">
            Attribution summary
          </div>
          {rc.explanation}
        </div>
      )}
      {rc.top_contributors && rc.top_contributors.length > 0 && (
        <DataTable
          rows={rc.top_contributors}
          pageSize={8}
          exportFilename="datapilot-root-cause.csv"
        />
      )}
    </div>
  );
}
