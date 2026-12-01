import { useCallback, useEffect, useMemo, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import {
  Check,
  Database,
  GitBranch,
  ListTree,
  Maximize2,
  Network,
  RefreshCw,
  Search,
  X,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import { api, ApiError } from "../api/client";
import { useApp } from "../context/AppContext";
import { springNav, transitionFast } from "../lib/motion";
import type { DatasetReport, TableRelationship } from "../types/api";
import {
  EmptyState,
  ErrorBanner,
  LoadingSkeleton,
  PageHeader,
  StatusBadge,
} from "../components/ui/StateViews";

interface GraphNode {
  id: string;
  label: string;
  kind: "table" | "domain" | "kpi";
  x: number;
  y: number;
  meta: Record<string, unknown>;
}

export function KnowledgeGraphPage() {
  const { datasets, setSelectedDataset, setActiveWorkspace } = useApp();

  const [relationships, setRelationships] = useState<TableRelationship[]>([]);
  const [reports, setReports] = useState<Record<string, DatasetReport>>({});
  const [loading, setLoading] = useState(true);
  const [detecting, setDetecting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [viewMode, setViewMode] = useState<"graph" | "tree">("graph");
  const [searchTerm, setSearchTerm] = useState("");
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null);

  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [dragging, setDragging] = useState(false);
  const [dragStart, setDragStart] = useState({ x: 0, y: 0 });

  const loadGraphData = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const rels = await api.listRelationships();
      setRelationships(rels);

      const repEntries = await Promise.allSettled(
        datasets.slice(0, 16).map(async (d) => {
          const rep = await api.getDatasetReport(d.table_name);
          return [d.table_name, rep] as const;
        })
      );
      const repMap: Record<string, DatasetReport> = {};
      for (const r of repEntries) {
        if (r.status === "fulfilled") {
          repMap[r.value[0]] = r.value[1];
        }
      }
      setReports(repMap);
    } catch (err) {
      setError(
        err instanceof ApiError
          ? err.detail
          : "Failed to load Knowledge Graph data."
      );
    } finally {
      setLoading(false);
    }
  }, [datasets]);

  useEffect(() => {
    loadGraphData();
  }, [loadGraphData]);

  const handleDetect = async () => {
    setDetecting(true);
    setError(null);
    try {
      await api.detectRelationships();
      await loadGraphData();
    } catch (err) {
      setError(
        err instanceof ApiError
          ? err.detail
          : "Relationship detection failed."
      );
    } finally {
      setDetecting(false);
    }
  };

  const { nodes, edges } = useMemo(() => {
    const builtNodes: GraphNode[] = [];
    const width = 900;
    const height = 560;
    const cx = width / 2;
    const cy = height / 2;

    const filteredDs = datasets.filter(
      (d) =>
        !searchTerm.trim() ||
        d.table_name.toLowerCase().includes(searchTerm.toLowerCase()) ||
        (d.domain || "").toLowerCase().includes(searchTerm.toLowerCase())
    );

    const count = Math.max(1, filteredDs.length);
    const radius = count === 1 ? 0 : Math.min(155, 85 + count * 14);

    filteredDs.forEach((ds, idx) => {
      const angle = (idx / count) * Math.PI * 2 - Math.PI / 2;
      const x = cx + Math.cos(angle) * radius;
      const y = cy + Math.sin(angle) * radius;
      const rep = reports[ds.table_name];
      builtNodes.push({
        id: `table:${ds.table_name}`,
        label: ds.table_name,
        kind: "table",
        x,
        y,
        meta: {
          table_name: ds.table_name,
          version: ds.version,
          rows_clean: ds.rows_clean,
          clean_score: ds.clean_score,
          domain: ds.domain,
          columns: rep?.profile?.columns || [],
          likely_kpis: rep?.domain?.likely_kpis || [],
          key_entity: rep?.key_entity,
        },
      });

      const kpis = rep?.domain?.likely_kpis?.slice(0, 2) || [];
      kpis.forEach((kpi, kIdx) => {
        const kAngle = angle + (kIdx === 0 ? -0.26 : 0.26);
        const kRadius = radius + 72;
        builtNodes.push({
          id: `kpi:${ds.table_name}:${kpi}`,
          label: kpi,
          kind: "kpi",
          x: cx + Math.cos(kAngle) * kRadius,
          y: cy + Math.sin(kAngle) * kRadius,
          meta: { table_name: ds.table_name, kpi },
        });
      });
    });

    const nodeSet = new Set(builtNodes.map((n) => n.id));
    const relEdges = relationships
      .filter(
        (r) =>
          nodeSet.has(`table:${r.from_table}`) &&
          nodeSet.has(`table:${r.to_table}`)
      )
      .map((r) => ({
        id: r.id,
        source: `table:${r.from_table}`,
        target: `table:${r.to_table}`,
        label: `${r.from_column} → ${r.to_column}`,
        rel: r,
      }));

    const kpiEdges = builtNodes
      .filter((n) => n.kind === "kpi")
      .map((n) => ({
        id: `edge-${n.id}`,
        source: `table:${String(n.meta.table_name)}`,
        target: n.id,
        label: "HAS_KPI",
        rel: null as TableRelationship | null,
      }));

    return { nodes: builtNodes, edges: [...relEdges, ...kpiEdges] };
  }, [datasets, reports, relationships, searchTerm]);

  const selectedNode = useMemo(
    () => nodes.find((n) => n.id === selectedNodeId) ?? null,
    [nodes, selectedNodeId]
  );

  const connectedEdges = useMemo(() => {
    if (!selectedNodeId) return [];
    return edges.filter(
      (e) => e.source === selectedNodeId || e.target === selectedNodeId
    );
  }, [edges, selectedNodeId]);

  if (datasets.length === 0) {
    return (
      <div className="space-y-5">
        <PageHeader
          title="Knowledge Graph"
          subtitle="Explore Neo4j-synced tables, columns, KPIs, and JOINABLE_WITH relationships"
        />
        <EmptyState
          icon={<Network className="h-5 w-5" strokeWidth={1.5} />}
          title="Knowledge Graph is empty"
          description="Ingest at least one dataset to populate table entities, column schemas, and cross-table join relationships."
          action={
            <button
              type="button"
              onClick={() => setActiveWorkspace("data")}
              className="rounded-[7px] bg-[#D4A359] px-4 py-2 text-[13px] font-semibold text-[#0D0E11] hover:bg-[#D4A359]/90"
            >
              Upload dataset
            </button>
          }
        />
      </div>
    );
  }

  return (
    <div className="space-y-6">
      <PageHeader
        title="Knowledge Graph"
        subtitle="Interactive Neo4j-backed schema topology, JOINABLE_WITH relationships, and business KPIs"
        actions={
          <>
            <div className="inline-flex rounded-[8px] border border-[#F4F1EA]/10 bg-[#0A0B0E] p-1">
              {(
                [
                  { id: "graph", label: "Graph", icon: Network },
                  { id: "tree", label: "Structured list", icon: ListTree },
                ] as const
              ).map((item) => {
                const Icon = item.icon;
                const active = viewMode === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => setViewMode(item.id)}
                    className={`relative inline-flex items-center gap-1.5 rounded-[6px] px-2.5 py-1 text-[12px] font-medium transition-colors ${
                      active ? "text-[#F4F1EA]" : "text-[#7C7870] hover:text-[#F4F1EA]"
                    }`}
                  >
                    {active && (
                      <motion.span
                        layoutId="graph-view-pill"
                        transition={springNav}
                        className="absolute inset-0 rounded-[6px] bg-[#1C1F25]"
                      />
                    )}
                    <Icon
                      className={`relative z-10 h-3.5 w-3.5 ${active ? "text-[#D4A359]" : ""}`}
                      strokeWidth={1.5}
                    />
                    <span className="relative z-10">{item.label}</span>
                  </button>
                );
              })}
            </div>

            <button
              type="button"
              onClick={handleDetect}
              disabled={detecting}
              className="inline-flex h-9 items-center gap-1.5 rounded-[7px] bg-[#D4A359] px-3.5 text-[12px] font-semibold text-[#0D0E11] transition-colors hover:bg-[#D4A359]/90 disabled:opacity-50"
            >
              <RefreshCw
                className={`h-3.5 w-3.5 ${detecting ? "animate-spin" : ""}`}
                strokeWidth={1.5}
              />
              {detecting ? "Detecting" : "Detect joins"}
            </button>
          </>
        }
      />

      {error && <ErrorBanner message={error} onRetry={loadGraphData} />}

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        <div className="dp-panel relative overflow-hidden rounded-[10px] lg:col-span-8">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#F4F1EA]/[0.08] bg-[#0A0B0E] px-4 py-2.5">
            <div className="relative w-64">
              <Search
                className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[#7C7870]"
                strokeWidth={1.5}
              />
              <input
                type="text"
                value={searchTerm}
                onChange={(e) => setSearchTerm(e.target.value)}
                placeholder="Search tables or domains"
                className="h-8 w-full rounded-[6px] border border-[#F4F1EA]/10 bg-[#14161A] pl-8 pr-2.5 text-[12px] text-[#F4F1EA] placeholder-[#7C7870] focus:border-[#D4A359] focus:outline-none"
              />
            </div>

            {viewMode === "graph" && (
              <div className="flex items-center gap-1">
                <button
                  type="button"
                  onClick={() => setZoom((z) => Math.max(0.5, z - 0.15))}
                  title="Zoom out"
                  className="rounded-[6px] border border-[#F4F1EA]/10 bg-[#14161A] p-1.5 text-[#B5B0A6] hover:text-[#F4F1EA]"
                >
                  <ZoomOut className="h-3.5 w-3.5" strokeWidth={1.5} />
                </button>
                <span className="w-12 text-center font-mono text-[11px] text-[#B5B0A6]">
                  {Math.round(zoom * 100)}%
                </span>
                <button
                  type="button"
                  onClick={() => setZoom((z) => Math.min(2, z + 0.15))}
                  title="Zoom in"
                  className="rounded-[6px] border border-[#F4F1EA]/10 bg-[#14161A] p-1.5 text-[#B5B0A6] hover:text-[#F4F1EA]"
                >
                  <ZoomIn className="h-3.5 w-3.5" strokeWidth={1.5} />
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setZoom(1);
                    setPan({ x: 0, y: 0 });
                  }}
                  title="Reset view"
                  className="rounded-[6px] border border-[#F4F1EA]/10 bg-[#14161A] p-1.5 text-[#B5B0A6] hover:text-[#F4F1EA]"
                >
                  <Maximize2 className="h-3.5 w-3.5" strokeWidth={1.5} />
                </button>
              </div>
            )}
          </div>

          {loading ? (
            <div className="p-6">
              <LoadingSkeleton rows={6} />
            </div>
          ) : viewMode === "graph" ? (
            <div
              className="relative h-[520px] w-full cursor-grab overflow-hidden bg-[#0D0E11] active:cursor-grabbing"
              onMouseDown={(e) => {
                setDragging(true);
                setDragStart({ x: e.clientX - pan.x, y: e.clientY - pan.y });
              }}
              onMouseMove={(e) => {
                if (!dragging) return;
                setPan({ x: e.clientX - dragStart.x, y: e.clientY - dragStart.y });
              }}
              onMouseUp={() => setDragging(false)}
              onMouseLeave={() => setDragging(false)}
            >
              <svg viewBox="0 0 900 560" className="h-full w-full select-none">
                <g
                  transform={`translate(${450 + pan.x}, ${280 + pan.y}) scale(${zoom}) translate(-450, -280)`}
                >
                  {edges.map((edge) => {
                    const src = nodes.find((n) => n.id === edge.source);
                    const tgt = nodes.find((n) => n.id === edge.target);
                    if (!src || !tgt) return null;

                    const isHighlighted =
                      selectedNodeId === edge.source ||
                      selectedNodeId === edge.target;
                    const isJoin = edge.rel !== null;
                    const strokeColor = !isJoin
                      ? "rgba(244, 241, 234, 0.14)"
                      : edge.rel?.status === "confirmed"
                      ? "#4CA87A"
                      : edge.rel?.status === "rejected"
                      ? "#D96B6B"
                      : "#D4A359";

                    const midX = (src.x + tgt.x) / 2;
                    const midY = (src.y + tgt.y) / 2;
                    const edgeOpacity =
                      selectedNodeId && !isHighlighted ? 0.16 : isJoin ? 0.85 : 0.65;

                    return (
                      <g key={edge.id} opacity={edgeOpacity}>
                        <line
                          x1={src.x}
                          y1={src.y}
                          x2={tgt.x}
                          y2={tgt.y}
                          stroke={strokeColor}
                          strokeWidth={isHighlighted ? 2.4 : isJoin ? 1.6 : 1}
                          strokeDasharray={isJoin ? undefined : "4 4"}
                        />
                        {isJoin && (
                          <text
                            x={midX}
                            y={midY - 6}
                            textAnchor="middle"
                            fill="#B5B0A6"
                            stroke="#0D0E11"
                            strokeWidth={4}
                            paintOrder="stroke"
                            fontSize="10"
                            fontFamily="JetBrains Mono, monospace"
                          >
                            {edge.label}
                          </text>
                        )}
                      </g>
                    );
                  })}

                  {nodes.map((node, idx) => {
                    const isSelected = selectedNodeId === node.id;
                    const isTable = node.kind === "table";
                    return (
                      <g
                        key={node.id}
                        transform={`translate(${node.x}, ${node.y})`}
                        onClick={(e) => {
                          e.stopPropagation();
                          setSelectedNodeId(node.id);
                        }}
                        className="cursor-pointer"
                      >
                        <motion.g
                          initial={{ opacity: 0, scale: 0.88 }}
                          animate={{ opacity: 1, scale: 1 }}
                          transition={{
                            duration: 0.24,
                            delay: Math.min(idx * 0.02, 0.2),
                          }}
                        >
                          <circle
                            r={isTable ? 24 : 12}
                            fill={isSelected ? "#1C1F25" : isTable ? "#14161A" : "#0A0B0E"}
                            stroke={
                              isSelected
                                ? "#D4A359"
                                : isTable
                                ? "rgba(244, 241, 234, 0.26)"
                                : "rgba(244, 241, 234, 0.16)"
                            }
                            strokeWidth={isSelected ? 2.5 : 1.5}
                          />
                          <text
                            y={isTable ? 39 : 25}
                            textAnchor="middle"
                            fill="#F4F1EA"
                            stroke="#0D0E11"
                            strokeWidth={3.5}
                            paintOrder="stroke"
                            fontSize={isTable ? "12" : "10"}
                            fontWeight={isTable ? "500" : "400"}
                            fontFamily="JetBrains Mono, monospace"
                          >
                            {node.label}
                          </text>
                        </motion.g>
                      </g>
                    );
                  })}
                </g>
              </svg>
            </div>
          ) : (
            <div className="max-h-[520px] space-y-3 overflow-y-auto p-4">
              {datasets.map((ds) => {
                const tableRels = relationships.filter(
                  (r) =>
                    r.from_table === ds.table_name ||
                    r.to_table === ds.table_name
                );
                return (
                  <div
                    key={ds.table_name}
                    className="rounded-[8px] border border-[#F4F1EA]/[0.08] bg-[#0A0B0E] p-3.5"
                  >
                    <div className="flex items-center justify-between">
                      <button
                        type="button"
                        onClick={() =>
                          setSelectedNodeId(`table:${ds.table_name}`)
                        }
                        className="flex items-center gap-2 font-mono text-[13px] font-semibold text-[#F4F1EA] hover:text-[#D4A359]"
                      >
                        <Database className="h-4 w-4 text-[#B5B0A6]" strokeWidth={1.5} />
                        {ds.table_name}
                      </button>
                      <StatusBadge tone="neutral">
                        {ds.rows_clean.toLocaleString()} rows
                      </StatusBadge>
                    </div>
                    {tableRels.length > 0 && (
                      <div className="mt-2.5 space-y-1.5 border-l border-[#F4F1EA]/15 pl-3">
                        {tableRels.map((r) => (
                          <div
                            key={r.id}
                            className="flex items-center justify-between text-[12px] text-[#B5B0A6]"
                          >
                            <span className="font-mono">
                              {r.from_table}.{r.from_column} → {r.to_table}.
                              {r.to_column}
                            </span>
                            <StatusBadge
                              tone={
                                r.status === "confirmed" ? "success" : "warning"
                              }
                            >
                              {r.status}
                            </StatusBadge>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </div>

        <aside className="dp-panel rounded-[10px] p-4 lg:col-span-4">
          <AnimatePresence mode="wait">
            {!selectedNode ? (
              <motion.div
                key="empty"
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                exit={{ opacity: 0 }}
                transition={transitionFast}
                className="flex h-full flex-col items-center justify-center py-12 text-center"
              >
                <GitBranch className="h-6 w-6 text-[#7C7870]" strokeWidth={1.5} />
                <h3 className="mt-3 font-display text-[15px] font-semibold text-[#F4F1EA]">
                  Select a graph entity
                </h3>
                <p className="mt-1 text-[12px] text-[#B5B0A6]">
                  Click any table or KPI node to inspect its schema, columns, and JOINABLE_WITH relationships.
                </p>
              </motion.div>
            ) : (
              <motion.div
                key={selectedNode.id}
                initial={{ opacity: 0, x: 6 }}
                animate={{ opacity: 1, x: 0 }}
                exit={{ opacity: 0, x: -6 }}
                transition={transitionFast}
                className="space-y-4"
              >
                <div className="flex items-start justify-between gap-2 border-b border-[#F4F1EA]/[0.08] pb-3">
                  <div>
                    <StatusBadge tone="neutral">
                      {selectedNode.kind === "table" ? "Table entity" : "KPI"}
                    </StatusBadge>
                    <h3 className="mt-1.5 font-mono text-[16px] font-semibold text-[#F4F1EA]">
                      {selectedNode.label}
                    </h3>
                  </div>
                  <button
                    type="button"
                    onClick={() => setSelectedNodeId(null)}
                    className="rounded p-1 text-[#7C7870] hover:text-[#F4F1EA]"
                  >
                    <X className="h-4 w-4" strokeWidth={1.5} />
                  </button>
                </div>

                {selectedNode.kind === "table" && (
                  <>
                    <div className="grid grid-cols-2 gap-2 text-[12px]">
                      <div className="dp-sunken rounded-[6px] p-2.5">
                        <div className="text-[#7C7870]">Rows</div>
                        <div className="mt-0.5 tabular-nums font-mono font-semibold text-[#F4F1EA]">
                          {Number(
                            selectedNode.meta.rows_clean || 0
                          ).toLocaleString()}
                        </div>
                      </div>
                      <div className="dp-sunken rounded-[6px] p-2.5">
                        <div className="text-[#7C7870]">Domain</div>
                        <div className="mt-0.5 font-medium text-[#F4F1EA]">
                          {String(selectedNode.meta.domain || "general")}
                        </div>
                      </div>
                    </div>

                    <div>
                      <div className="mb-2 text-[12px] font-medium text-[#B5B0A6]">
                        Connections ({connectedEdges.length})
                      </div>
                      {connectedEdges.length === 0 ? (
                        <p className="text-[12px] text-[#7C7870]">
                          No detected relationships yet
                        </p>
                      ) : (
                        <div className="space-y-2">
                          {connectedEdges.map((edge) => (
                            <div
                              key={edge.id}
                              className="dp-sunken rounded-[6px] p-2.5 text-[12px]"
                            >
                              <div className="font-mono text-[#F4F1EA]">
                                {edge.label}
                              </div>
                              {edge.rel && (
                                <div className="mt-1.5 flex items-center justify-between gap-2">
                                  <span className="text-[11px] text-[#B5B0A6]">
                                    {edge.rel.cardinality} ·{" "}
                                    {Math.round(edge.rel.confidence * 100)}% conf
                                  </span>
                                  <div className="flex items-center gap-1">
                                    {edge.rel.status !== "confirmed" && (
                                      <button
                                        type="button"
                                        onClick={async () => {
                                          try {
                                            await api.confirmRelationship(
                                              edge.rel!.id
                                            );
                                            await loadGraphData();
                                          } catch (err) {
                                            setError(
                                              err instanceof ApiError
                                                ? err.detail
                                                : "Failed to confirm relationship."
                                            );
                                          }
                                        }}
                                        className="inline-flex items-center gap-1 rounded-[4px] bg-[#4CA87A]/15 px-2 py-0.5 text-[11px] text-[#4CA87A] hover:bg-[#4CA87A]/25"
                                      >
                                        <Check className="h-3 w-3" strokeWidth={1.5} />
                                        Confirm
                                      </button>
                                    )}
                                    {edge.rel.status !== "rejected" && (
                                      <button
                                        type="button"
                                        onClick={async () => {
                                          try {
                                            await api.rejectRelationship(
                                              edge.rel!.id
                                            );
                                            await loadGraphData();
                                          } catch (err) {
                                            setError(
                                              err instanceof ApiError
                                                ? err.detail
                                                : "Failed to reject relationship."
                                            );
                                          }
                                        }}
                                        className="inline-flex items-center gap-1 rounded-[4px] bg-[#D49A45]/15 px-2 py-0.5 text-[11px] text-[#D49A45] hover:bg-[#D49A45]/25"
                                      >
                                        Reject
                                      </button>
                                    )}
                                  </div>
                                </div>
                              )}
                            </div>
                          ))}
                        </div>
                      )}
                    </div>

                    <button
                      type="button"
                      onClick={() => {
                        setSelectedDataset(selectedNode.label);
                        setActiveWorkspace("data");
                      }}
                      className="w-full rounded-[7px] bg-[#D4A359] py-2 text-[12px] font-semibold text-[#0D0E11] transition-colors hover:bg-[#D4A359]/90"
                    >
                      Open in Data Workspace
                    </button>
                  </>
                )}
              </motion.div>
            )}
          </AnimatePresence>
        </aside>
      </div>
    </div>
  );
}
