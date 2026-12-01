import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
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
  Trash2,
} from "lucide-react";
import { api, ApiError } from "../api/client";
import { useApp } from "../context/AppContext";
import {
  expandCollapseVariants,
  staggerContainerVariants,
  staggerItemVariants,
  transitionFast,
  transitionStandard,
} from "../lib/motion";
import type {
  AnalysisHistoryItem,
  DatasetReport,
  QueryResponse,
} from "../types/api";
import { SmartChart } from "../components/charts/SmartChart";
import { DataTable } from "../components/data/DataTable";
import { DataPilotCore, type CoreState } from "../components/ui/DataPilotCore";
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

  const [historyOpen, setHistoryOpen] = useState(true);
  const [historyItems, setHistoryItems] = useState<AnalysisHistoryItem[]>([]);
  const [historyLoading, setHistoryLoading] = useState(false);
  const [historyQuery, setHistoryQuery] = useState("");

  const [expandedSql, setExpandedSql] = useState<Record<string, boolean>>({});
  const [viewMode, setViewMode] = useState<
    Record<string, "split" | "table" | "chart">
  >({});
  const [copiedId, setCopiedId] = useState<string | null>(null);

  const scrollContainerRef = useRef<HTMLDivElement | null>(null);
  const messagesEndRef = useRef<HTMLDivElement | null>(null);
  const shouldAutoScrollRef = useRef(false);

  const scrollToLatest = useCallback((behavior: ScrollBehavior = "smooth") => {
    messagesEndRef.current?.scrollIntoView({ behavior, block: "end" });
  }, []);

  useEffect(() => {
    if (shouldAutoScrollRef.current) {
      shouldAutoScrollRef.current = false;
      scrollToLatest("smooth");
    }
  }, [turns, loading, scrollToLatest]);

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
      shouldAutoScrollRef.current = true;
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
        const execTimer = window.setTimeout(() => {
          setCoreStage((prev) => (prev === "planning" ? "executing" : prev));
        }, 1200);
        const analyzeTimer = window.setTimeout(() => {
          setCoreStage((prev) => (prev === "executing" ? "analyzing" : prev));
        }, 3000);

        const res = await api.askQuery(q, chatHistory);
        window.clearTimeout(execTimer);
        window.clearTimeout(analyzeTimer);

        shouldAutoScrollRef.current = true;
        setTurns((prev) =>
          prev.map((t) => (t.id === turnId ? { ...t, response: res } : t))
        );
        setCoreStage(res.error ? "failed" : "completed");
        loadHistory(historyQuery);
      } catch (err) {
        const msg =
          err instanceof ApiError ? err.detail : "Query execution failed.";
        shouldAutoScrollRef.current = true;
        setTurns((prev) =>
          prev.map((t) => (t.id === turnId ? { ...t, error: msg } : t))
        );
        setCoreStage("failed");
      } finally {
        setLoading(false);
      }
    },
    [loading, turns, loadHistory, historyQuery]
  );

  useEffect(() => {
    if (pendingQuestion) {
      const q = pendingQuestion;
      clearPendingQuestion();
      submitQuestion(q);
    }
  }, [pendingQuestion, clearPendingQuestion, submitQuestion]);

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

  const handleCopySql = (id: string, sql: string) => {
    navigator.clipboard.writeText(sql);
    setCopiedId(id);
    window.setTimeout(() => setCopiedId(null), 1500);
  };

  return (
    <div className="flex h-full min-h-0 flex-1 flex-col gap-4 lg:flex-row">
      {/* Left History Rail (independently scrollable) */}
      <AnimatePresence initial={false}>
        {historyOpen && (
          <motion.aside
            initial={{ opacity: 0, width: 0 }}
            animate={{ opacity: 1, width: "auto" }}
            exit={{ opacity: 0, width: 0 }}
            transition={transitionStandard}
            className="dp-panel hidden min-h-0 w-full shrink-0 flex-col overflow-hidden rounded-[12px] p-3.5 lg:flex lg:w-72"
          >
            <div className="mb-3 flex shrink-0 items-center justify-between">
              <div className="flex items-center gap-2">
                <History className="h-4 w-4 text-[#7C7870]" strokeWidth={1.5} />
                <span className="font-display text-[13px] font-semibold text-[#F4F1EA]">
                  Analysis history
                </span>
              </div>
              <button
                type="button"
                onClick={() => {
                  setTurns([]);
                  setCoreStage("idle");
                }}
                className="rounded-[6px] px-2 py-0.5 text-[11px] font-medium text-[#D4A359] transition-colors hover:bg-[#D4A359]/10"
              >
                New session
              </button>
            </div>

            <div className="relative mb-3 shrink-0">
              <Search
                className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[#7C7870]"
                strokeWidth={1.5}
              />
              <input
                type="text"
                value={historyQuery}
                onChange={(e) => {
                  setHistoryQuery(e.target.value);
                  loadHistory(e.target.value);
                }}
                placeholder="Search past queries"
                className="h-8 w-full rounded-[6px] border border-[#F4F1EA]/10 bg-[#0A0B0E] pl-8 pr-2.5 text-[12px] text-[#F4F1EA] placeholder-[#7C7870] focus:border-[#D4A359] focus:outline-none"
              />
            </div>

            <div className="min-h-0 flex-1 space-y-1.5 overflow-y-auto pr-1">
              {historyLoading ? (
                <LoadingSkeleton rows={4} />
              ) : historyItems.length === 0 ? (
                <p className="py-6 text-center text-[12px] text-[#7C7870]">
                  No saved analyses found
                </p>
              ) : (
                historyItems.map((item) => (
                  <div
                    key={item.analysis_id}
                    className="group flex items-start justify-between gap-1 rounded-[7px] border border-[#F4F1EA]/[0.06] bg-[#0A0B0E] p-2.5 transition-colors hover:border-[#F4F1EA]/18 hover:bg-[#1C1F25]"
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
                      <div className="line-clamp-2 text-[12px] font-medium text-[#F4F1EA]">
                        {item.question}
                      </div>
                      <div className="mt-1 flex items-center gap-2 font-mono text-[10px] text-[#7C7870]">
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
                      className="text-[#7C7870] opacity-0 transition-opacity group-hover:opacity-100 hover:text-[#D96B6B]"
                    >
                      <Trash2 className="h-3.5 w-3.5" strokeWidth={1.5} />
                    </button>
                  </div>
                ))
              )}
            </div>
          </motion.aside>
        )}
      </AnimatePresence>

      {/* Main 3-Part Chat Shell: Header (shrink-0) -> Scrollable Conversation (flex-1 min-h-0) -> Bottom Composer (shrink-0) */}
      <div className="dp-panel relative flex min-h-0 min-w-0 flex-1 flex-col overflow-hidden rounded-[12px]">
        {/* 1. Chat Header (pinned) */}
        <div className="flex shrink-0 items-center justify-between border-b border-[#F4F1EA]/[0.08] bg-[#0A0B0E] px-4 py-2.5">
          <div className="flex items-center gap-2.5">
            <button
              type="button"
              onClick={() => setHistoryOpen((v) => !v)}
              className="hidden h-7 items-center gap-1.5 rounded-[6px] border border-[#F4F1EA]/10 bg-[#14161A] px-2.5 text-[11px] font-medium text-[#B5B0A6] transition-colors hover:text-[#F4F1EA] lg:inline-flex"
            >
              <History className="h-3.5 w-3.5" strokeWidth={1.5} />
              {historyOpen ? "Hide history" : "History"}
            </button>
            <span className="text-[12px] text-[#7C7870]">
              Planner → Executor → Analyzer
            </span>
          </div>

          <div className="flex items-center gap-2">
            {selectedDataset && (
              <StatusBadge tone="neutral">{selectedDataset}</StatusBadge>
            )}
            <StatusBadge
              tone={
                coreStage === "failed"
                  ? "danger"
                  : coreStage === "completed"
                  ? "success"
                  : loading
                  ? "primary"
                  : "neutral"
              }
              dot
            >
              {loading ? coreStage : coreStage === "idle" ? "Ready" : coreStage}
            </StatusBadge>
          </div>
        </div>

        {/* 2. Independently Scrollable Conversation Area */}
        <div
          ref={scrollContainerRef}
          className="min-h-0 flex-1 overflow-y-auto px-4 py-6 sm:px-6 lg:px-8"
        >
          <AnimatePresence mode="wait">
            {turns.length === 0 ? (
              <motion.div
                key="welcome"
                variants={staggerContainerVariants}
                initial="initial"
                animate="animate"
                exit={{ opacity: 0, y: -8, transition: transitionFast }}
                className="mx-auto flex min-h-full max-w-2xl flex-col items-center justify-center py-6 text-center"
              >
                <motion.div variants={staggerItemVariants}>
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
                </motion.div>

                <motion.h1
                  variants={staggerItemVariants}
                  className="mt-6 font-display text-[26px] font-semibold tracking-tight text-[#F4F1EA]"
                >
                  Ask anything about your business data
                </motion.h1>
                <motion.p
                  variants={staggerItemVariants}
                  className="mt-2 max-w-lg text-[13px] text-[#B5B0A6]"
                >
                  DataPilot plans your analytical query, generates read-only DuckDB SQL, executes it against your tables, and synthesizes insights with interactive visualizations.
                </motion.p>

                {suggestedQuestions.length > 0 && (
                  <motion.div
                    variants={staggerItemVariants}
                    className="mt-7 grid w-full grid-cols-1 gap-2.5 text-left sm:grid-cols-2"
                  >
                    {suggestedQuestions.map((q) => (
                      <button
                        key={q}
                        type="button"
                        onClick={() => submitQuestion(q)}
                        className="group flex items-start gap-2.5 rounded-[8px] border border-[#F4F1EA]/[0.08] bg-[#0A0B0E] p-3.5 transition-colors hover:border-[#D4A359]/45 hover:bg-[#1C1F25]"
                      >
                        <ArrowUp
                          className="mt-0.5 h-3.5 w-3.5 shrink-0 rotate-45 text-[#7C7870] transition-colors group-hover:text-[#D4A359]"
                          strokeWidth={1.5}
                        />
                        <span className="text-[12px] leading-snug text-[#B5B0A6] group-hover:text-[#F4F1EA]">
                          {q}
                        </span>
                      </button>
                    ))}
                  </motion.div>
                )}
              </motion.div>
            ) : (
              <motion.div
                key="conversation"
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                transition={transitionStandard}
                className="mx-auto max-w-4xl space-y-8 pb-4"
              >
                {turns.map((turn, idx) => {
                  const isLast = idx === turns.length - 1;
                  const res = turn.response;
                  const sqlOpen = expandedSql[turn.id] ?? false;
                  const mode = viewMode[turn.id] ?? "split";

                  return (
                    <motion.div
                      key={turn.id}
                      initial={{ opacity: 0, y: 10 }}
                      animate={{ opacity: 1, y: 0 }}
                      transition={transitionStandard}
                      className="space-y-4"
                    >
                      <div className="flex items-start justify-between gap-3 border-b border-[#F4F1EA]/[0.08] pb-3">
                        <h2 className="font-display text-[17px] font-semibold text-[#F4F1EA] break-words">
                          {turn.question}
                        </h2>
                        <span className="shrink-0 font-mono text-[11px] text-[#7C7870]">
                          {new Date(turn.timestamp).toLocaleTimeString([], {
                            hour: "2-digit",
                            minute: "2-digit",
                          })}
                        </span>
                      </div>

                      {!res && !turn.error && isLast && loading && (
                        <motion.div
                          initial={{ opacity: 0, y: 6 }}
                          animate={{ opacity: 1, y: 0 }}
                          className="dp-glass flex items-center gap-4 rounded-[10px] p-4"
                        >
                          <DataPilotCore size="sm" state={coreStage} />
                          <div>
                            <div className="text-[13px] font-medium text-[#F4F1EA]">
                              {coreStage === "planning"
                                ? "Planner is analyzing schema and intent"
                                : coreStage === "executing"
                                ? "Executor is validating and running DuckDB SQL"
                                : "Analyzer is synthesizing insights and anomalies"}
                            </div>
                            <div className="mt-0.5 text-[11px] text-[#B5B0A6]">
                              Read-only SQL validation active
                            </div>
                          </div>
                        </motion.div>
                      )}

                      {turn.error && <ErrorBanner message={turn.error} />}

                      {res && (
                        <motion.div
                          initial={{ opacity: 0, y: 6 }}
                          animate={{ opacity: 1, y: 0 }}
                          transition={transitionStandard}
                          className="space-y-4"
                        >
                          {res.error && <ErrorBanner message={res.error} />}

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
                                className="inline-flex items-center gap-1.5 rounded-[6px] border border-[#F4F1EA]/10 bg-[#0A0B0E] px-2.5 py-1 text-[11px] font-medium text-[#B5B0A6] transition-colors hover:border-[#F4F1EA]/25 hover:text-[#F4F1EA]"
                              >
                                <Code2
                                  className="h-3.5 w-3.5 text-[#D4A359]"
                                  strokeWidth={1.5}
                                />
                                <span>Inspect SQL</span>
                                {sqlOpen ? (
                                  <ChevronDown
                                    className="h-3 w-3"
                                    strokeWidth={1.5}
                                  />
                                ) : (
                                  <ChevronRight
                                    className="h-3 w-3"
                                    strokeWidth={1.5}
                                  />
                                )}
                              </button>
                            )}

                            {res.results && res.results.length > 0 && (
                              <span className="font-mono text-[11px] text-[#7C7870]">
                                {res.results.length.toLocaleString()} rows
                              </span>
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
                                className="ml-auto inline-flex items-center gap-1 text-[11px] font-medium text-[#D4A359] hover:underline"
                              >
                                <BarChart2 className="h-3 w-3" strokeWidth={1.5} />
                                Explore in Analysis
                              </button>
                            )}
                          </div>

                          <AnimatePresence initial={false}>
                            {sqlOpen && res.final_sql && (
                              <motion.div
                                variants={expandCollapseVariants}
                                initial="initial"
                                animate="animate"
                                exit="exit"
                                className="dp-sunken overflow-hidden rounded-[8px]"
                              >
                                <div className="flex items-center justify-between border-b border-[#F4F1EA]/[0.08] px-3 py-1.5 text-[11px] text-[#B5B0A6]">
                                  <span>Generated DuckDB SQL (Read-only)</span>
                                  <button
                                    type="button"
                                    onClick={() =>
                                      handleCopySql(turn.id, res.final_sql || "")
                                    }
                                    className="inline-flex items-center gap-1 text-[#B5B0A6] hover:text-[#F4F1EA]"
                                  >
                                    {copiedId === turn.id ? (
                                      <>
                                        <Check
                                          className="h-3 w-3 text-[#4CA87A]"
                                          strokeWidth={1.5}
                                        />
                                        Copied
                                      </>
                                    ) : (
                                      <>
                                        <Copy
                                          className="h-3 w-3"
                                          strokeWidth={1.5}
                                        />
                                        Copy
                                      </>
                                    )}
                                  </button>
                                </div>
                                <pre className="overflow-x-auto p-3 font-mono text-[12px] leading-relaxed text-[#E8C991]">
                                  {res.final_sql}
                                </pre>
                                {res.sql_explanation && (
                                  <div className="border-t border-[#F4F1EA]/[0.06] bg-[#14161A]/60 px-3 py-2 text-[12px] text-[#B5B0A6]">
                                    {res.sql_explanation}
                                  </div>
                                )}
                              </motion.div>
                            )}
                          </AnimatePresence>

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
                            <div className="rounded-[8px] border border-[#F4F1EA]/[0.08] bg-[#0A0B0E] p-4 text-[13px] leading-relaxed text-[#F4F1EA] whitespace-pre-wrap break-words">
                              {res.answer}
                            </div>
                          )}

                          {(res.key_insights?.length > 0 ||
                            res.recommendations?.length > 0) && (
                            <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
                              {res.key_insights?.length > 0 && (
                                <div className="dp-sunken rounded-[8px] p-3.5">
                                  <div className="mb-2 flex items-center gap-1.5 text-[12px] font-medium text-[#F4F1EA]">
                                    <Lightbulb
                                      className="h-3.5 w-3.5 text-[#D4A359]"
                                      strokeWidth={1.5}
                                    />
                                    Key insights
                                  </div>
                                  <ul className="list-disc space-y-1 pl-4 text-[12px] text-[#B5B0A6]">
                                    {res.key_insights.map((ins, i) => (
                                      <li key={i}>{ins}</li>
                                    ))}
                                  </ul>
                                </div>
                              )}
                              {res.recommendations?.length > 0 && (
                                <div className="dp-sunken rounded-[8px] p-3.5">
                                  <div className="mb-2 text-[12px] font-medium text-[#4CA87A]">
                                    Recommendations
                                  </div>
                                  <ul className="list-disc space-y-1 pl-4 text-[12px] text-[#B5B0A6]">
                                    {res.recommendations.map((rec, i) => (
                                      <li key={i}>{rec}</li>
                                    ))}
                                  </ul>
                                </div>
                              )}
                            </div>
                          )}

                          {res.results && res.results.length > 0 && (
                            <div className="space-y-3">
                              <div className="flex items-center justify-between">
                                <span className="text-[12px] font-medium text-[#B5B0A6]">
                                  Query results
                                </span>
                                <div className="inline-flex rounded-[6px] border border-[#F4F1EA]/10 bg-[#0A0B0E] p-0.5 text-[11px]">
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
                                        className={`rounded-[4px] px-2.5 py-1 capitalize transition-colors ${
                                          mode === m
                                            ? "bg-[#1C1F25] font-medium text-[#F4F1EA]"
                                            : "text-[#7C7870] hover:text-[#F4F1EA]"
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

                          {res.follow_up_questions &&
                            res.follow_up_questions.length > 0 && (
                              <div className="flex flex-wrap items-center gap-2 pt-1">
                                <span className="text-[11px] text-[#7C7870]">
                                  Follow up:
                                </span>
                                {res.follow_up_questions.slice(0, 3).map((fq) => (
                                  <button
                                    key={fq}
                                    type="button"
                                    disabled={loading}
                                    onClick={() => submitQuestion(fq)}
                                    className="rounded-[6px] border border-[#F4F1EA]/10 bg-[#0A0B0E] px-3 py-1 text-[11px] text-[#B5B0A6] transition-colors hover:border-[#D4A359]/45 hover:text-[#F4F1EA]"
                                  >
                                    {fq}
                                  </button>
                                ))}
                              </div>
                            )}
                        </motion.div>
                      )}
                    </motion.div>
                  );
                })}
                <div ref={messagesEndRef} className="h-2" />
              </motion.div>
            )}
          </AnimatePresence>
        </div>

        {/* 3. Permanently Anchored Bottom Message Composer */}
        <form
          onSubmit={(e) => {
            e.preventDefault();
            submitQuestion(input);
          }}
          className="shrink-0 border-t border-[#F4F1EA]/[0.08] bg-[#0A0B0E] px-4 py-3.5 lg:px-6"
        >
          <div className="mx-auto max-w-4xl">
            <div className="flex items-end gap-2.5">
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
                    ? `Ask a question about ${selectedDataset}`
                    : "Ask a natural-language question"
                }
                className="max-h-32 min-h-[42px] flex-1 resize-none rounded-[8px] border border-[#F4F1EA]/12 bg-[#14161A] px-3.5 py-2.5 text-[13px] text-[#F4F1EA] placeholder-[#7C7870] transition-colors focus:border-[#D4A359] focus:outline-none"
              />
              <button
                type="submit"
                disabled={!input.trim() || loading}
                aria-label="Send question"
                className="inline-flex h-[42px] shrink-0 items-center justify-center gap-1.5 rounded-[8px] bg-[#D4A359] px-3.5 text-[12px] font-semibold text-[#0D0E11] transition-colors hover:bg-[#D4A359]/90 disabled:opacity-45"
              >
                <ArrowUp className="h-4 w-4" strokeWidth={1.5} />
                <span className="hidden sm:inline">
                  {loading ? "Running" : "Send"}
                </span>
              </button>
            </div>
            <div className="mt-1.5 flex items-center justify-between text-[11px] text-[#7C7870]">
              <span>Enter to send · Shift+Enter for new line</span>
              {loading && (
                <span className="font-mono text-[#D4A359]">
                  Generating response ({coreStage})...
                </span>
              )}
            </div>
          </div>
        </form>
      </div>
    </div>
  );
}
