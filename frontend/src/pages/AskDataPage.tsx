import { useCallback, useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  ArrowUp,
  BarChart2,
  Check,
  ChevronDown,
  ChevronRight,
  Code2,
  Copy,
  History,
  Lightbulb,
  Search,
  Sparkles,
  Trash2,
} from "lucide-react";
import { api, ApiError } from "../api/client";
import { useApp } from "../context/AppContext";
import type {
  AnalysisHistoryItem,
  DatasetReport,
  QueryResponse,
} from "../types/api";
import { SmartChart } from "../components/charts/SmartChart";
import { DataTable } from "../components/data/DataTable";
import { DataPilotCore, type CoreState } from "../components/ui/DataPilotCore";
import { FormattedAnswer } from "../components/ui/FormattedAnswer";
import {
  ErrorBanner,
  LoadingSkeleton,
  StatusBadge,
} from "../components/ui/StateViews";

interface TurnItem {
  id: string;
  question: string;
  response?: QueryResponse;
  error?: string;
  timestamp: string;
}

export function AskDataPage() {
  const {
    datasets,
    selectedDataset,
    pendingQuestion,
    clearPendingQuestion,
    restoredAnalysis,
    clearRestoredAnalysis,
    openInAnalysis,
  } = useApp();

  const [turns, setTurns] = useState<TurnItem[]>([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [coreStage, setCoreStage] = useState<CoreState>("idle");
  const [report, setReport] = useState<DatasetReport | null>(null);

  // History sidebar
  const [historyOpen, setHistoryOpen] = useState(true);
  const [historyItems, setHistoryItems] = useState<AnalysisHistoryItem[]>([]);
  const [historyLoading, setHistoryLoading] = useState(false);
  const [historyQuery, setHistoryQuery] = useState("");

  // Per-turn UI toggles
  const [expandedSql, setExpandedSql] = useState<Record<string, boolean>>({});
  const [viewMode, setViewMode] = useState<Record<string, "split" | "table" | "chart">>({});
  const [copiedId, setCopiedId] = useState<string | null>(null);

  const loadHistory = useCallback(async (q = "") => {
    setHistoryLoading(true);
    try {
      const list = q.trim()
        ? await api.searchHistory(q.trim(), undefined, 30)
        : await api.listHistory({ limit: 30 });
      setHistoryItems(list);
    } catch {
      setHistoryItems([]);
    } finally {
      setHistoryLoading(false);
    }
  }, []);

  useEffect(() => {
    loadHistory();
  }, [loadHistory]);

  useEffect(() => {
    const clearSessionHistory = () => {
      setTurns([]);
      setHistoryItems([]);
      try {
        sessionStorage.clear();
      } catch {
        // Ignore storage errors in restricted environments
      }
    };
    window.addEventListener("pagehide", clearSessionHistory);
    window.addEventListener("beforeunload", clearSessionHistory);
    return () => {
      window.removeEventListener("pagehide", clearSessionHistory);
      window.removeEventListener("beforeunload", clearSessionHistory);
    };
  }, []);

  useEffect(() => {
    if (!selectedDataset) {
      setReport(null);
      return;
    }
    let cancelled = false;
    api
      .getDatasetReport(selectedDataset)
      .then((r) => {
        if (!cancelled) setReport(r);
      })
      .catch(() => {
        if (!cancelled) setReport(null);
      });
    return () => {
      cancelled = true;
    };
  }, [selectedDataset]);

  const submitQuestion = useCallback(
    async (questionText: string) => {
      const q = questionText.trim();
      if (!q || loading) return;

      const turnId = `turn-${Date.now()}`;
      setTurns((prev) => [
        ...prev,
        { id: turnId, question: q, timestamp: new Date().toISOString() },
      ]);
      setInput("");
      setLoading(true);
      setCoreStage("planning");

      const chatHistory = turns
        .filter((t) => t.response)
        .slice(-6)
        .flatMap((t) => [
          { role: "user", content: t.question },
          { role: "assistant", content: t.response?.answer || "" },
        ]);

      try {
        // Honest pipeline progression while awaiting /query
        const execTimer = window.setTimeout(() => {
          setCoreStage((prev) => (prev === "planning" ? "executing" : prev));
        }, 1200);
        const analyzeTimer = window.setTimeout(() => {
          setCoreStage((prev) => (prev === "executing" ? "analyzing" : prev));
        }, 3000);

        const res = await api.askQuery(q, chatHistory, selectedDataset);
        window.clearTimeout(execTimer);
        window.clearTimeout(analyzeTimer);

        setTurns((prev) =>
          prev.map((t) =>
            t.id === turnId ? { ...t, response: res } : t
          )
        );
        setCoreStage(res.error ? "failed" : "completed");
        loadHistory(historyQuery);
      } catch (err) {
        const msg =
          err instanceof ApiError ? err.detail : "Query execution failed.";
        setTurns((prev) =>
          prev.map((t) => (t.id === turnId ? { ...t, error: msg } : t))
        );
        setCoreStage("failed");
      } finally {
        setLoading(false);
      }
    },
    [loading, turns, loadHistory, historyQuery, selectedDataset]
  );

  // Handle cross-workspace pendingQuestion
  useEffect(() => {
    if (pendingQuestion) {
      const q = pendingQuestion;
      clearPendingQuestion();
      submitQuestion(q);
    }
  }, [pendingQuestion, clearPendingQuestion, submitQuestion]);

  // Handle restored analysis from Overview / History
  useEffect(() => {
    if (restoredAnalysis) {
      const item = restoredAnalysis;
      clearRestoredAnalysis();
      const restoredTurn: TurnItem = {
        id: `restored-${item.analysis_id}`,
        question: item.question,
        timestamp: item.executed_at,
        response: {
          question: item.question,
          results: item.result_snapshot || [],
          columns: item.columns || [],
          answer: item.answer || "",
          key_insights: item.key_insights || [],
          recommendations: item.recommendations || [],
          limitations: item.limitations || [],
          follow_up_questions: [],
          sql_explanation: item.sql_explanation,
          chart: item.chart,
          anomaly: false,
          final_sql: item.generated_sql,
          error: item.error,
          analysis_id: item.analysis_id,
        },
      };
      setTurns([restoredTurn]);
      setCoreStage("completed");
    }
  }, [restoredAnalysis, clearRestoredAnalysis]);

  const suggestedQuestions = useMemo(() => {
    if (report?.domain?.suggested_questions?.length) {
      return report.domain.suggested_questions.slice(0, 4);
    }
    if (selectedDataset) {
      return [
        `What are the top drivers and trends in ${selectedDataset}?`,
        `Show summary statistics across key categories in ${selectedDataset}`,
        `Are there any unusual outliers or anomalies in ${selectedDataset}?`,
      ];
    }
    return [];
  }, [report, selectedDataset]);

  const handleClearChat = useCallback(() => {
    setTurns([]);
    setExpandedSql({});
    setViewMode({});
    setCoreStage("idle");
  }, []);

  const handleClearHistory = useCallback(async () => {
    const ids = historyItems.map((h) => h.analysis_id);
    setHistoryItems([]);
    setHistoryQuery("");
    for (const id of ids) {
      try {
        await api.deleteHistoryItem(id);
      } catch {
        // Ignore if admin key is required or item already removed
      }
    }
  }, [historyItems]);

  const handleCopySql = (id: string, sql: string) => {
    navigator.clipboard.writeText(sql);
    setCopiedId(id);
    window.setTimeout(() => setCopiedId(null), 1500);
  };

  return (
    <div className="flex min-h-[calc(100vh-8.5rem)] flex-col gap-4 lg:flex-row">
      {/* Left History Rail */}
      {historyOpen && (
        <aside className="dp-panel flex w-full shrink-0 flex-col rounded-[12px] p-3.5 lg:w-72">
          <div className="mb-3 flex items-center justify-between">
            <div className="flex items-center gap-2">
              <History className="h-4 w-4 text-[#438BEF]" />
              <span className="font-display text-[13px] font-semibold text-[#F2F6F9]">
                Analysis History
              </span>
            </div>
            <div className="flex items-center gap-1">
              <button
                type="button"
                onClick={handleClearChat}
                disabled={loading || turns.length === 0}
                title="Clear current chat and reset LLM context"
                className="rounded px-2 py-0.5 text-[11px] font-medium text-[#438BEF] hover:bg-[#438BEF]/10 disabled:opacity-45"
              >
                Clear Chat
              </button>
              <button
                type="button"
                onClick={handleClearHistory}
                disabled={historyItems.length === 0}
                title="Clear analysis history list"
                className="rounded px-2 py-0.5 text-[11px] font-medium text-[#F87171] hover:bg-[#F87171]/10 disabled:opacity-45"
              >
                Clear
              </button>
            </div>
          </div>

          <div className="relative mb-3">
            <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[#6B7D92]" />
            <input
              type="text"
              value={historyQuery}
              onChange={(e) => {
                setHistoryQuery(e.target.value);
                loadHistory(e.target.value);
              }}
              placeholder="Search past queries..."
              className="h-8 w-full rounded-[6px] border border-[#F2F6F9]/12 bg-[#0E1319] pl-8 pr-2.5 text-[12px] text-[#F2F6F9] placeholder-[#6B7D92] focus:border-[#438BEF] focus:outline-none"
            />
          </div>

          <div className="flex-1 space-y-1.5 overflow-y-auto pr-1">
            {historyLoading ? (
              <LoadingSkeleton rows={4} />
            ) : historyItems.length === 0 ? (
              <p className="py-6 text-center text-[12px] text-[#6B7D92]">
                No saved analyses found.
              </p>
            ) : (
              historyItems.map((item) => (
                <div
                  key={item.analysis_id}
                  className="group flex items-start justify-between gap-1 rounded-[8px] border border-[#F2F6F9]/[0.06] bg-[#0E1319] p-2.5 hover:border-[#438BEF]/35 hover:bg-[#151A21]"
                >
                  <button
                    type="button"
                    onClick={() => {
                      setTurns([
                        {
                          id: `hist-${item.analysis_id}`,
                          question: item.question,
                          timestamp: item.executed_at,
                          response: {
                            question: item.question,
                            results: item.result_snapshot || [],
                            columns: item.columns || [],
                            answer: item.answer || "",
                            key_insights: item.key_insights || [],
                            recommendations: item.recommendations || [],
                            limitations: item.limitations || [],
                            follow_up_questions: [],
                            sql_explanation: item.sql_explanation,
                            chart: item.chart,
                            anomaly: false,
                            final_sql: item.generated_sql,
                            error: item.error,
                            analysis_id: item.analysis_id,
                          },
                        },
                      ]);
                      setCoreStage("completed");
                    }}
                    className="min-w-0 flex-1 text-left"
                  >
                    <div className="line-clamp-2 text-[12px] font-medium text-[#F2F6F9]">
                      {item.question}
                    </div>
                    <div className="mt-1 flex items-center gap-2 font-mono text-[10px] text-[#6B7D92]">
                      <span>{item.table_name || "query"}</span>
                      {item.row_count != null && (
                        <span>· {item.row_count} rows</span>
                      )}
                    </div>
                  </button>
                  <button
                    type="button"
                    title="Delete history item (Admin)"
                    onClick={async () => {
                      try {
                        await api.deleteHistoryItem(item.analysis_id);
                        loadHistory(historyQuery);
                      } catch {
                        // ignore if admin key required
                      }
                    }}
                    className="opacity-0 transition-opacity group-hover:opacity-100 text-[#6B7D92] hover:text-[#F87171]"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </div>
              ))
            )}
          </div>
        </aside>
      )}

      {/* Main Analytical Assistant Canvas */}
      <div className="dp-panel relative flex min-w-0 flex-1 flex-col overflow-hidden rounded-[12px]">
        {/* Top Context Bar */}
        <div className="flex items-center justify-between border-b border-[#F2F6F9]/[0.08] bg-[#0E1319]/80 px-4 py-2.5">
          <div className="flex items-center gap-2.5">
            <button
              type="button"
              onClick={() => setHistoryOpen((v) => !v)}
              className="inline-flex h-7 items-center gap-1.5 rounded-[6px] border border-[#F2F6F9]/12 bg-[#151A21] px-2.5 text-[11px] font-medium text-[#9FB0C3] hover:text-[#F2F6F9]"
            >
              <History className="h-3.5 w-3.5 text-[#438BEF]" />
              {historyOpen ? "Hide History" : "History"}
            </button>
            <span className="text-[12px] text-[#9FB0C3]">
              Planner → Executor → Analyzer
            </span>
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={handleClearChat}
              disabled={loading || turns.length === 0}
              title="Clear conversation and reset LLM context"
              className="inline-flex h-7 items-center gap-1.5 rounded-[6px] border border-[#F2F6F9]/12 bg-[#151A21] px-2.5 text-[11px] font-medium text-[#9FB0C3] hover:border-[#F87171]/40 hover:text-[#F87171] disabled:cursor-not-allowed disabled:opacity-45"
            >
              <Trash2 className="h-3.5 w-3.5" />
              {turns.length > 0 ? `Clear Chat (${turns.length})` : "Clear Chat"}
            </button>
            {selectedDataset && (
              <StatusBadge tone="primary">{selectedDataset}</StatusBadge>
            )}
            <StatusBadge
              tone={
                coreStage === "failed"
                  ? "danger"
                  : coreStage === "completed"
                    ? "success"
                    : loading
                      ? "info"
                      : "neutral"
              }
              dot
            >
              {loading ? coreStage : coreStage === "idle" ? "Ready" : coreStage}
            </StatusBadge>
          </div>
        </div>

        {/* Workspace Body */}
        <div className="flex-1 overflow-y-auto p-5 lg:p-6">
          {turns.length === 0 ? (
            /* Initial Iris-inspired Flagship Welcome State */
            <div className="mx-auto flex max-w-2xl flex-col items-center justify-center py-10 text-center">
              <DataPilotCore
                size="lg"
                state={coreStage}
                label={
                  selectedDataset
                    ? `Connected to ${selectedDataset}`
                    : datasets.length > 0
                      ? `${datasets.length} datasets available`
                      : "No datasets loaded"
                }
              />

              <h1 className="mt-6 font-display text-[26px] font-semibold tracking-tight text-[#F2F6F9]">
                Ask anything about your business data
              </h1>
              <p className="mt-2 max-w-lg text-[13px] text-[#9FB0C3]">
                DataPilot plans your analytical query, generates read-only DuckDB SQL, executes it against your tables, and synthesizes insights with interactive visualizations.
              </p>

              {suggestedQuestions.length > 0 && (
                <div className="mt-7 grid w-full grid-cols-1 gap-2.5 text-left sm:grid-cols-2">
                  {suggestedQuestions.map((q) => (
                    <button
                      key={q}
                      type="button"
                      onClick={() => submitQuestion(q)}
                      className="group flex items-start gap-2.5 rounded-[10px] border border-[#F2F6F9]/[0.08] bg-[#0E1319] p-3.5 transition-all hover:border-[#438BEF]/45 hover:bg-[#1B222C]"
                    >
                      <Sparkles className="mt-0.5 h-4 w-4 shrink-0 text-[#438BEF]" />
                      <span className="text-[12px] leading-snug text-[#9FB0C3] group-hover:text-[#F2F6F9]">
                        {q}
                      </span>
                    </button>
                  ))}
                </div>
              )}
            </div>
          ) : (
            /* Analytical Investigation Turns */
            <div className="mx-auto max-w-4xl space-y-8">
              {turns.map((turn, idx) => {
                const isLast = idx === turns.length - 1;
                const res = turn.response;
                const sqlOpen = expandedSql[turn.id] ?? false;
                const mode = viewMode[turn.id] ?? "split";

                return (
                  <div key={turn.id} className="space-y-4">
                    {/* User Question */}
                    <div className="flex items-start justify-between gap-3 border-b border-[#F2F6F9]/[0.08] pb-3">
                      <h2 className="font-display text-[18px] font-semibold text-[#F2F6F9]">
                        {turn.question}
                      </h2>
                      <span className="shrink-0 font-mono text-[11px] text-[#6B7D92]">
                        {new Date(turn.timestamp).toLocaleTimeString([], {
                          hour: "2-digit",
                          minute: "2-digit",
                        })}
                      </span>
                    </div>

                    {/* Loading / Processing State */}
                    {!res && !turn.error && isLast && loading && (
                      <div className="dp-glass flex items-center gap-4 rounded-[10px] p-4">
                        <DataPilotCore size="sm" state={coreStage} />
                        <div>
                          <div className="text-[13px] font-medium text-[#F2F6F9]">
                            {coreStage === "planning"
                              ? "Planner is analyzing schema & intent..."
                              : coreStage === "executing"
                                ? "Executor is validating & running DuckDB SQL..."
                                : "Analyzer is synthesizing insights & anomalies..."}
                          </div>
                          <div className="mt-0.5 text-[11px] text-[#9FB0C3]">
                            Read-only SQL validation active
                          </div>
                        </div>
                      </div>
                    )}

                    {/* Error */}
                    {turn.error && <ErrorBanner message={turn.error} />}

                    {/* Response */}
                    {res && (
                      <div className="space-y-4">
                        {res.error && <ErrorBanner message={res.error} />}

                        {/* Pipeline Metadata Strip */}
                        <div className="flex flex-wrap items-center gap-2">
                          {res.final_sql && (
                            <button
                              type="button"
                              onClick={() =>
                                setExpandedSql((p) => ({
                                  ...p,
                                  [turn.id]: !sqlOpen,
                                }))
                              }
                              className="inline-flex items-center gap-1.5 rounded-[6px] border border-[#F2F6F9]/12 bg-[#0E1319] px-2.5 py-1 text-[11px] font-medium text-[#9FB0C3] hover:border-[#438BEF]/40 hover:text-[#F2F6F9]"
                            >
                              <Code2 className="h-3.5 w-3.5 text-[#438BEF]" />
                              <span>Inspect SQL</span>
                              {sqlOpen ? (
                                <ChevronDown className="h-3 w-3" />
                              ) : (
                                <ChevronRight className="h-3 w-3" />
                              )}
                            </button>
                          )}

                          {res.results && res.results.length > 0 && (
                            <StatusBadge tone="neutral">
                              {res.results.length.toLocaleString()} rows
                            </StatusBadge>
                          )}

                          {res.retry_count != null && res.retry_count > 0 && (
                            <StatusBadge tone="info">
                              {res.retry_count} SQL self-correction
                            </StatusBadge>
                          )}

                          {res.anomaly && (
                            <StatusBadge tone="warning" dot>
                              Anomaly flagged
                            </StatusBadge>
                          )}

                          {selectedDataset && res.results.length > 0 && (
                            <button
                              type="button"
                              onClick={() => openInAnalysis(selectedDataset)}
                              className="ml-auto inline-flex items-center gap-1 text-[11px] font-medium text-[#438BEF] hover:underline"
                            >
                              <BarChart2 className="h-3 w-3" />
                              Explore in Analysis
                            </button>
                          )}
                        </div>

                        {/* Expandable SQL Inspection Panel */}
                        {sqlOpen && res.final_sql && (
                          <div className="dp-sunken overflow-hidden rounded-[8px]">
                            <div className="flex items-center justify-between border-b border-[#F2F6F9]/[0.08] px-3 py-1.5 text-[11px] text-[#9FB0C3]">
                              <span>Generated DuckDB SQL (Read-Only)</span>
                              <button
                                type="button"
                                onClick={() =>
                                  handleCopySql(turn.id, res.final_sql || "")
                                }
                                className="inline-flex items-center gap-1 text-[#9FB0C3] hover:text-[#F2F6F9]"
                              >
                                {copiedId === turn.id ? (
                                  <>
                                    <Check className="h-3 w-3 text-[#34D399]" />
                                    Copied
                                  </>
                                ) : (
                                  <>
                                    <Copy className="h-3 w-3" />
                                    Copy
                                  </>
                                )}
                              </button>
                            </div>
                            <pre className="overflow-x-auto p-3 font-mono text-[12px] leading-relaxed text-[#60A5FA]">
                              {res.final_sql}
                            </pre>
                            {res.sql_explanation && (
                              <div className="border-t border-[#F2F6F9]/[0.06] bg-[#151A21]/60 px-3 py-2 text-[12px] text-[#9FB0C3]">
                                {res.sql_explanation}
                              </div>
                            )}
                          </div>
                        )}

                        {res.ambiguity_warnings &&
                          res.ambiguity_warnings.length > 0 && (
                            <div className="rounded-[8px] border border-[#D49A45]/25 bg-[#D49A45]/[0.08] px-3.5 py-2 text-[12px] text-[#D49A45]">
                              {res.ambiguity_warnings.map((w, i) => (
                                <div key={i} className="flex items-center gap-2">
                                  <AlertTriangle
                                    className="h-3.5 w-3.5 shrink-0"
                                    strokeWidth={1.5}
                                  />
                                  <span>{w}</span>
                                </div>
                              ))}
                            </div>
                          )}

                        {res.answer && (
                          <div className="rounded-[8px] border border-[#F4F1EA]/[0.08] bg-[#0A0B0E] p-4">
                            <FormattedAnswer text={res.answer} />
                          </div>
                        )}

                        {/* Key Insights & Recommendations */}
                        {(res.key_insights?.length > 0 ||
                          res.recommendations?.length > 0) && (
                            <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
                              {res.key_insights?.length > 0 && (
                                <div className="dp-sunken rounded-[8px] p-3.5">
                                  <div className="mb-2 flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-[#438BEF]">
                                    <Lightbulb className="h-3.5 w-3.5" />
                                    Key Insights
                                  </div>
                                  <ul className="list-disc space-y-1 pl-4 text-[12px] text-[#9FB0C3]">
                                    {res.key_insights.map((ins, i) => (
                                      <li key={i}>{ins}</li>
                                    ))}
                                  </ul>
                                </div>
                              )}
                              {res.recommendations?.length > 0 && (
                                <div className="dp-sunken rounded-[8px] p-3.5">
                                  <div className="mb-2 text-[11px] font-semibold uppercase tracking-wider text-[#34D399]">
                                    Recommendations
                                  </div>
                                  <ul className="list-disc space-y-1 pl-4 text-[12px] text-[#9FB0C3]">
                                    {res.recommendations.map((rec, i) => (
                                      <li key={i}>{rec}</li>
                                    ))}
                                  </ul>
                                </div>
                              )}
                            </div>
                          )}

                        {/* Visualization & Data Table */}
                        {res.results && res.results.length > 0 && (
                          <div className="space-y-3">
                            <div className="flex items-center justify-between">
                              <span className="text-[12px] font-semibold text-[#9FB0C3]">
                                Query Results
                              </span>
                              <div className="inline-flex rounded-[6px] border border-[#F2F6F9]/10 bg-[#0E1319] p-0.5 text-[11px]">
                                {(["split", "chart", "table"] as const).map(
                                  (m) => (
                                    <button
                                      key={m}
                                      type="button"
                                      onClick={() =>
                                        setViewMode((p) => ({
                                          ...p,
                                          [turn.id]: m,
                                        }))
                                      }
                                      className={`rounded-[4px] px-2.5 py-1 capitalize ${mode === m
                                        ? "bg-[#438BEF]/20 font-medium text-[#60A5FA]"
                                        : "text-[#9FB0C3] hover:text-[#F2F6F9]"
                                        }`}
                                    >
                                      {m}
                                    </button>
                                  )
                                )}
                              </div>
                            </div>

                            {(mode === "split" || mode === "chart") && (
                              <SmartChart
                                spec={res.chart}
                                rows={res.results}
                                columns={res.columns}
                                height={280}
                              />
                            )}

                            {(mode === "split" || mode === "table") && (
                              <DataTable
                                rows={res.results}
                                columns={res.columns}
                                pageSize={8}
                                exportFilename={`datapilot-query-${turn.id}.csv`}
                              />
                            )}
                          </div>
                        )}

                        {/* Follow-up Questions */}
                        {res.follow_up_questions &&
                          res.follow_up_questions.length > 0 && (
                            <div className="flex flex-wrap items-center gap-2 pt-1">
                              <span className="text-[11px] text-[#6B7D92]">
                                Follow up:
                              </span>
                              {res.follow_up_questions.slice(0, 3).map((fq) => (
                                <button
                                  key={fq}
                                  type="button"
                                  disabled={loading}
                                  onClick={() => submitQuestion(fq)}
                                  className="rounded-full border border-[#F2F6F9]/12 bg-[#0E1319] px-3 py-1 text-[11px] text-[#9FB0C3] hover:border-[#438BEF]/45 hover:text-[#F2F6F9]"
                                >
                                  {fq}
                                </button>
                              ))}
                            </div>
                          )}
                      </div>
                    )
                    }
                  </div>
                );
              })}
            </div>
          )}
        </div>

        {/* Bottom Composer */}
        <form
          onSubmit={(e) => {
            e.preventDefault();
            submitQuestion(input);
          }}
          className="border-t border-[#F2F6F9]/[0.08] bg-[#0E1319]/90 p-3.5"
        >
          <div className="mx-auto flex max-w-4xl items-end gap-2">
            <textarea
              rows={1}
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  submitQuestion(input);
                }
              }}
              placeholder={
                selectedDataset
                  ? `Ask a question about ${selectedDataset}... (Enter to send)`
                  : "Ask a natural-language question... (Enter to send)"
              }
              className="max-h-32 min-h-[42px] flex-1 resize-none rounded-[8px] border border-[#F2F6F9]/12 bg-[#151A21] px-3.5 py-2.5 text-[13px] text-[#F2F6F9] placeholder-[#6B7D92] focus:border-[#438BEF] focus:outline-none"
            />
            <button
              type="submit"
              disabled={!input.trim() || loading}
              aria-label="Send question"
              className="inline-flex h-[42px] w-[42px] shrink-0 items-center justify-center rounded-[8px] bg-[#438BEF] text-white transition-colors hover:bg-[#438BEF]/90 disabled:opacity-45"
            >
              <ArrowUp className="h-4 w-4" />
            </button>
          </div>
        </form>
      </div>
    </div >
  );
}
