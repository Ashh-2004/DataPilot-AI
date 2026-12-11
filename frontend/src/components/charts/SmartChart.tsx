import { useMemo, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  Pie,
  PieChart,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { BarChart3, Table2 } from "lucide-react";
import { transitionFast } from "../../lib/motion";
import type { ChartSpec } from "../../types/api";
import { DataTable } from "../data/DataTable";

export const CHART_SERIES_COLORS = [
  "#D4A359",
  "#6BA38A",
  "#C97A63",
  "#8D99AE",
  "#B895C4",
];

function inferChartConfig(
  spec: ChartSpec | null | undefined,
  rows: Record<string, unknown>[],
  columns: string[]
) {
  const data =
    spec?.data && Array.isArray(spec.data) && spec.data.length > 0
      ? spec.data
      : rows;
  if (!data || data.length === 0) return null;

  const sample = data[0];
  const keys = columns.length > 0 ? columns : Object.keys(sample);
  const numericKeys = keys.filter((k) => typeof sample[k] === "number");
  const nonNumericKeys = keys.filter((k) => typeof sample[k] !== "number");

  const rawType = (spec?.chart_type || spec?.type || "").toLowerCase();
  let chartType: "bar" | "line" | "area" | "pie" | "scatter" = "bar";
  if (rawType.includes("line")) chartType = "line";
  else if (rawType.includes("area")) chartType = "area";
  else if (rawType.includes("pie") || rawType.includes("donut"))
    chartType = "pie";
  else if (rawType.includes("scatter")) chartType = "scatter";
  else if (rawType.includes("bar")) chartType = "bar";
  else if (
    nonNumericKeys.some((k) => /date|month|year|week|day|time|period/i.test(k))
  ) {
    chartType = "line";
  }

  const xKey =
    spec?.x ||
    spec?.x_col ||
    (typeof spec?.x_axis === "string" ? spec.x_axis : undefined) ||
    nonNumericKeys[0] ||
    keys[0];

  let yKeys: string[];
  if (Array.isArray(spec?.y)) {
    yKeys = spec.y.filter((k) => keys.includes(k));
  } else if (typeof spec?.y === "string" && keys.includes(spec.y)) {
    yKeys = [spec.y];
  } else if (typeof spec?.y_col === "string" && keys.includes(spec.y_col)) {
    yKeys = [spec.y_col];
  } else if (
    typeof spec?.y_axis === "string" &&
    keys.includes(spec.y_axis)
  ) {
    yKeys = [spec.y_axis];
  } else {
    yKeys = numericKeys.filter((k) => k !== xKey).slice(0, 3);
  }

  if (yKeys.length === 0 && numericKeys.length > 0) {
    yKeys = [numericKeys[0]];
  }
  if (!xKey || yKeys.length === 0) return null;

  const isScalarKpi =
    data.length === 1 && keys.length === 1 && numericKeys.length === 1;

  return {
    chartType,
    xKey,
    yKeys,
    data: data.slice(0, 100),
    title: spec?.title,
    isScalarKpi,
  };
}

const DARK_TOOLTIP_STYLE = {
  backgroundColor: "#14161A",
  border: "1px solid rgba(244, 241, 234, 0.14)",
  borderRadius: "8px",
  fontSize: "12px",
  color: "#F4F1EA",
  boxShadow: "0 12px 28px rgba(0, 0, 0, 0.5)",
};

const DARK_TOOLTIP_ITEM_STYLE = {
  color: "#F4F1EA",
};

const DARK_TOOLTIP_LABEL_STYLE = {
  color: "#A7B4C4",
  fontWeight: 600,
};

export function SmartChart({
  spec,
  rows,
  columns,
  height = 260,
  embedded = false,
  onMarkClick,
}: {
  spec?: ChartSpec | null;
  rows: Record<string, unknown>[];
  columns: string[];
  height?: number;
  embedded?: boolean;
  onMarkClick?: (xValue: unknown, row: Record<string, unknown>) => void;
}) {
  const [showTableFallback, setShowTableFallback] = useState(false);

  const config = useMemo(
    () => inferChartConfig(spec, rows, columns),
    [spec, rows, columns]
  );

  if (!config) {
    return null;
  }

  const { chartType, xKey, yKeys, data, title, isScalarKpi } = config;

  if (isScalarKpi) {
    const metricKey = yKeys[0];
    const rawVal = data[0]?.[metricKey];
    const formattedVal =
      typeof rawVal === "number"
        ? Number.isInteger(rawVal)
          ? rawVal.toLocaleString()
          : rawVal.toLocaleString(undefined, { maximumFractionDigits: 2 })
        : String(rawVal ?? "—");
    return (
      <div className={embedded ? "py-1" : "dp-panel rounded-[10px] p-4"}>
        <div className="text-[11px] font-medium uppercase tracking-wider text-[#A7B4C4]">
          {title || metricKey}
        </div>
        <div className="mt-1 font-mono text-[26px] font-semibold tabular-nums text-[#F2F6F9]">
          {formattedVal}
        </div>
      </div>
    );
  }

  const formatTick = (v: unknown) => {
    if (typeof v === "number") {
      if (Math.abs(v) >= 1_000_000) return `${(v / 1_000_000).toFixed(1)}M`;
      if (Math.abs(v) >= 1_000) return `${(v / 1_000).toFixed(1)}k`;
      return String(v);
    }
    const s = String(v ?? "");
    const isoMatch = s.match(/^(\d{4})-(\d{2})(?:-(\d{2}))?(?:[T ].*)?$/);
    if (isoMatch) {
      const months = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun",
        "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
      ];
      const yr = isoMatch[1];
      const mo = Number.parseInt(isoMatch[2], 10);
      if (mo >= 1 && mo <= 12) {
        return `${months[mo - 1]} ${yr}`;
      }
    }
    return s.length > 16 ? `${s.slice(0, 14)}…` : s;
  };

  const xAxisInterval = data.length <= 15 ? 0 : ("preserveStartEnd" as const);
  const rotateTicks = data.length > 5;
  const chartMargin = {
    top: 8,
    right: 16,
    left: 12,
    bottom: rotateTicks ? 22 : 8,
  };

  return (
    <div className={embedded ? "py-1" : "dp-panel rounded-[10px] p-4"}>
      <div className="mb-3 flex items-center justify-between gap-2">
        <div className="text-[13px] font-medium text-[#F2F6F9]">
          {title || `${yKeys.join(", ")} by ${xKey}`}
        </div>
        <button
          type="button"
          onClick={() => setShowTableFallback((v) => !v)}
          className="inline-flex items-center gap-1.5 rounded-[6px] border border-[#F2F6F9]/12 bg-[#0E1319] px-2.5 py-1 text-[11px] font-medium text-[#A7B4C4] transition-colors hover:border-[#F2F6F9]/25 hover:text-[#F2F6F9]"
          aria-pressed={showTableFallback}
        >
          {showTableFallback ? (
            <>
              <BarChart3 className="h-3.5 w-3.5" strokeWidth={1.5} />
              Chart view
            </>
          ) : (
            <>
              <Table2 className="h-3.5 w-3.5" strokeWidth={1.5} />
              Data view
            </>
          )}
        </button>
      </div>

      <AnimatePresence mode="wait">
        {showTableFallback ? (
          <motion.div
            key="table"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            transition={transitionFast}
          >
            <DataTable rows={data} columns={[xKey, ...yKeys]} pageSize={6} compact />
          </motion.div>
        ) : (
          <motion.div
            key="chart"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            transition={transitionFast}
            style={{ width: "100%", height }}
          >
            <ResponsiveContainer width="100%" height="100%">
              {chartType === "line" ? (
                <LineChart
                  data={data}
                  margin={chartMargin}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#F2F6F9" strokeOpacity={0.07} />
                  <XAxis
                    dataKey={xKey}
                    interval={xAxisInterval}
                    tickFormatter={formatTick}
                    tick={{ fontSize: 11, fill: "#A7B4C4" }}
                    tickMargin={8}
                    angle={rotateTicks ? -30 : 0}
                    textAnchor={rotateTicks ? "end" : "middle"}
                    height={rotateTicks ? 56 : 30}
                    stroke="#F2F6F9"
                    strokeOpacity={0.14}
                  />
                  <YAxis
                    width={56}
                    tickFormatter={formatTick}
                    tick={{ fontSize: 11, fill: "#A7B4C4" }}
                    stroke="#F2F6F9"
                    strokeOpacity={0.14}
                  />
                  <Tooltip
                    contentStyle={DARK_TOOLTIP_STYLE}
                    itemStyle={DARK_TOOLTIP_ITEM_STYLE}
                    labelStyle={DARK_TOOLTIP_LABEL_STYLE}
                  />
                  <Legend wrapperStyle={{ fontSize: "12px", color: "#A7B4C4" }} />
                  {yKeys.map((yk, idx) => (
                    <Line
                      key={yk}
                      type="monotone"
                      dataKey={yk}
                      stroke={CHART_SERIES_COLORS[idx % CHART_SERIES_COLORS.length]}
                      strokeWidth={2}
                      dot={{ r: 3, strokeWidth: 1.5 }}
                      activeDot={{
                        r: 5,
                        onClick: onMarkClick
                          ? (_e, payload) => {
                              const row = (payload as unknown as { payload?: Record<string, unknown> })?.payload;
                              if (row) onMarkClick(row[xKey], row);
                            }
                          : undefined,
                      }}
                    />
                  ))}
                </LineChart>
              ) : chartType === "area" ? (
                <AreaChart
                  data={data}
                  margin={chartMargin}
                >
                  <defs>
                    {yKeys.map((yk, idx) => {
                      const color =
                        CHART_SERIES_COLORS[idx % CHART_SERIES_COLORS.length];
                      return (
                        <linearGradient
                          key={yk}
                          id={`dp-area-${idx}`}
                          x1="0"
                          y1="0"
                          x2="0"
                          y2="1"
                        >
                          <stop offset="5%" stopColor={color} stopOpacity={0.28} />
                          <stop offset="95%" stopColor={color} stopOpacity={0.02} />
                        </linearGradient>
                      );
                    })}
                  </defs>
                  <CartesianGrid strokeDasharray="3 3" stroke="#F2F6F9" strokeOpacity={0.07} />
                  <XAxis
                    dataKey={xKey}
                    interval={xAxisInterval}
                    tickFormatter={formatTick}
                    tick={{ fontSize: 11, fill: "#A7B4C4" }}
                    tickMargin={8}
                    angle={rotateTicks ? -30 : 0}
                    textAnchor={rotateTicks ? "end" : "middle"}
                    height={rotateTicks ? 56 : 30}
                    stroke="#F2F6F9"
                    strokeOpacity={0.14}
                  />
                  <YAxis
                    width={56}
                    tickFormatter={formatTick}
                    tick={{ fontSize: 11, fill: "#A7B4C4" }}
                    stroke="#F2F6F9"
                    strokeOpacity={0.14}
                  />
                  <Tooltip
                    contentStyle={DARK_TOOLTIP_STYLE}
                    itemStyle={DARK_TOOLTIP_ITEM_STYLE}
                    labelStyle={DARK_TOOLTIP_LABEL_STYLE}
                  />
                  <Legend wrapperStyle={{ fontSize: "12px", color: "#A7B4C4" }} />
                  {yKeys.map((yk, idx) => {
                    const color =
                      CHART_SERIES_COLORS[idx % CHART_SERIES_COLORS.length];
                    return (
                      <Area
                        key={yk}
                        type="monotone"
                        dataKey={yk}
                        stroke={color}
                        fill={`url(#dp-area-${idx})`}
                        strokeWidth={2}
                      />
                    );
                  })}
                </AreaChart>
              ) : chartType === "pie" ? (
                <PieChart>
                  <Tooltip
                    contentStyle={DARK_TOOLTIP_STYLE}
                    itemStyle={DARK_TOOLTIP_ITEM_STYLE}
                    labelStyle={DARK_TOOLTIP_LABEL_STYLE}
                  />
                  <Legend wrapperStyle={{ fontSize: "12px", color: "#A7B4C4" }} />
                  <Pie
                    data={data.slice(0, 10)}
                    dataKey={yKeys[0]}
                    nameKey={xKey}
                    cx="50%"
                    cy="50%"
                    innerRadius={Math.floor(height * 0.16)}
                    outerRadius={Math.floor(height * 0.34)}
                    paddingAngle={2}
                    onClick={
                      onMarkClick
                        ? (entry) => {
                            if (entry) onMarkClick(entry[xKey], entry);
                          }
                        : undefined
                    }
                  >
                    {data.slice(0, 10).map((_, idx) => (
                      <Cell
                        key={idx}
                        fill={CHART_SERIES_COLORS[idx % CHART_SERIES_COLORS.length]}
                        stroke="#151A21"
                        strokeWidth={1.5}
                      />
                    ))}
                  </Pie>
                </PieChart>
              ) : chartType === "scatter" ? (
                <ScatterChart margin={{ top: 8, right: 16, left: 4, bottom: 8 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#F2F6F9" strokeOpacity={0.07} />
                  <XAxis
                    dataKey={xKey}
                    name={xKey}
                    tick={{ fontSize: 11, fill: "#A7B4C4" }}
                    stroke="#F2F6F9"
                    strokeOpacity={0.14}
                  />
                  <YAxis
                    dataKey={yKeys[0]}
                    name={yKeys[0]}
                    tick={{ fontSize: 11, fill: "#A7B4C4" }}
                    stroke="#F2F6F9"
                    strokeOpacity={0.14}
                  />
                  <Tooltip
                    cursor={{ strokeDasharray: "3 3", stroke: "#D4A359" }}
                    contentStyle={DARK_TOOLTIP_STYLE}
                    itemStyle={DARK_TOOLTIP_ITEM_STYLE}
                    labelStyle={DARK_TOOLTIP_LABEL_STYLE}
                  />
                  <Scatter data={data} fill="#D4A359" />
                </ScatterChart>
              ) : (
                <BarChart
                  data={data}
                  margin={chartMargin}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#F2F6F9" strokeOpacity={0.07} />
                  <XAxis
                    dataKey={xKey}
                    interval={xAxisInterval}
                    tickFormatter={formatTick}
                    tick={{ fontSize: 11, fill: "#A7B4C4" }}
                    tickMargin={8}
                    angle={rotateTicks ? -30 : 0}
                    textAnchor={rotateTicks ? "end" : "middle"}
                    height={rotateTicks ? 56 : 30}
                    stroke="#F2F6F9"
                    strokeOpacity={0.14}
                  />
                  <YAxis
                    width={56}
                    tickFormatter={formatTick}
                    tick={{ fontSize: 11, fill: "#A7B4C4" }}
                    stroke="#F2F6F9"
                    strokeOpacity={0.14}
                  />
                  <Tooltip
                    contentStyle={DARK_TOOLTIP_STYLE}
                    itemStyle={DARK_TOOLTIP_ITEM_STYLE}
                    labelStyle={DARK_TOOLTIP_LABEL_STYLE}
                    cursor={{ fill: "rgba(242, 246, 249, 0.04)" }}
                  />
                  <Legend wrapperStyle={{ fontSize: "12px", color: "#A7B4C4" }} />
                  {yKeys.map((yk, idx) => (
                    <Bar
                      key={yk}
                      dataKey={yk}
                      fill={CHART_SERIES_COLORS[idx % CHART_SERIES_COLORS.length]}
                      radius={[4, 4, 0, 0]}
                      cursor={onMarkClick ? "pointer" : undefined}
                      onClick={
                        onMarkClick
                          ? (entry) => {
                              if (entry) onMarkClick(entry[xKey], entry);
                            }
                          : undefined
                      }
                    />
                  ))}
                </BarChart>
              )}
            </ResponsiveContainer>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
