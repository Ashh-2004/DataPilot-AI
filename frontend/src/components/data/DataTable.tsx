import { useMemo, useState } from "react";
import { ArrowDown, ArrowUp, ArrowUpDown, Download } from "lucide-react";

export function exportRowsToCsv(
  rows: Record<string, unknown>[],
  columns: string[],
  filename = "datapilot-export.csv"
) {
  const escape = (val: unknown) => {
    if (val === null || val === undefined) return "";
    const str = typeof val === "object" ? JSON.stringify(val) : String(val);
    if (str.includes(",") || str.includes('"') || str.includes("\n")) {
      return `"${str.replace(/"/g, '""')}"`;
    }
    return str;
  };
  const header = columns.map(escape).join(",");
  const body = rows.map((r) => columns.map((c) => escape(r[c])).join(","));
  const csv = [header, ...body].join("\n");
  const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

export function formatCellValue(val: unknown): string {
  if (val === null || val === undefined || val === "") return "—";
  if (typeof val === "number") {
    if (Number.isNaN(val)) return "—";
    if (Number.isInteger(val)) return val.toLocaleString();
    return val.toLocaleString(undefined, { maximumFractionDigits: 4 });
  }
  if (typeof val === "boolean") return val ? "true" : "false";
  if (typeof val === "object") return JSON.stringify(val);
  return String(val);
}

export function DataTable({
  rows,
  columns,
  pageSize = 10,
  compact = false,
  exportFilename,
  onRowClick,
  emptyMessage = "No rows returned",
}: {
  rows: Record<string, unknown>[];
  columns?: string[];
  pageSize?: number;
  compact?: boolean;
  exportFilename?: string;
  onRowClick?: (row: Record<string, unknown>) => void;
  emptyMessage?: string;
}) {
  const [sortCol, setSortCol] = useState<string | null>(null);
  const [sortDir, setSortDir] = useState<"asc" | "desc">("asc");
  const [page, setPage] = useState(0);

  const resolvedColumns = useMemo(() => {
    if (columns && columns.length > 0) return columns;
    if (rows.length === 0) return [];
    const keySet = new Set<string>();
    for (const r of rows) {
      if (r && typeof r === "object") {
        for (const k of Object.keys(r)) keySet.add(k);
      }
    }
    return Array.from(keySet);
  }, [columns, rows]);

  const sortedRows = useMemo(() => {
    if (!sortCol) return rows;
    return [...rows].sort((a, b) => {
      const av = a[sortCol];
      const bv = b[sortCol];
      if (av == null && bv == null) return 0;
      if (av == null) return 1;
      if (bv == null) return -1;
      if (typeof av === "number" && typeof bv === "number") {
        return sortDir === "asc" ? av - bv : bv - av;
      }
      const cmp = String(av).localeCompare(String(bv), undefined, {
        numeric: true,
      });
      return sortDir === "asc" ? cmp : -cmp;
    });
  }, [rows, sortCol, sortDir]);

  const totalPages = Math.max(1, Math.ceil(sortedRows.length / pageSize));
  const safePage = Math.min(page, totalPages - 1);
  const pageRows = sortedRows.slice(
    safePage * pageSize,
    safePage * pageSize + pageSize
  );

  const toggleSort = (col: string) => {
    if (sortCol === col) {
      if (sortDir === "asc") setSortDir("desc");
      else setSortCol(null);
    } else {
      setSortCol(col);
      setSortDir("asc");
    }
    setPage(0);
  };

  if (rows.length === 0) {
    return (
      <div className="dp-sunken rounded-[8px] px-4 py-6 text-center text-[13px] text-[#B5B0A6]">
        {emptyMessage}
      </div>
    );
  }

  return (
    <div className="flex flex-col overflow-hidden rounded-[8px] border border-[#F4F1EA]/[0.08] bg-[#14161A]">
      <div className="overflow-x-auto">
        <table className="w-full border-collapse text-left text-[13px]">
          <thead>
            <tr className="h-9 border-b border-[#F4F1EA]/[0.08] bg-[#0A0B0E]">
              {resolvedColumns.map((col) => {
                const isSorted = sortCol === col;
                return (
                  <th
                    key={col}
                    scope="col"
                    aria-sort={
                      isSorted
                        ? sortDir === "asc"
                          ? "ascending"
                          : "descending"
                        : "none"
                    }
                    className="whitespace-nowrap px-3.5 py-2 text-[12px] font-medium text-[#B5B0A6]"
                  >
                    <button
                      type="button"
                      onClick={() => toggleSort(col)}
                      className="inline-flex items-center gap-1.5 transition-colors hover:text-[#F4F1EA] focus:outline-none focus:underline"
                    >
                      <span>{col}</span>
                      {isSorted ? (
                        sortDir === "asc" ? (
                          <ArrowUp className="h-3 w-3 text-[#D4A359]" strokeWidth={1.5} />
                        ) : (
                          <ArrowDown className="h-3 w-3 text-[#D4A359]" strokeWidth={1.5} />
                        )
                      ) : (
                        <ArrowUpDown className="h-3 w-3 opacity-35" strokeWidth={1.5} />
                      )}
                    </button>
                  </th>
                );
              })}
            </tr>
          </thead>
          <tbody className="divide-y divide-[#F4F1EA]/[0.05]">
            {pageRows.map((row, idx) => (
              <tr
                key={idx}
                onClick={onRowClick ? () => onRowClick(row) : undefined}
                className={`transition-colors duration-100 ${compact ? "h-8" : "h-9"} ${
                  onRowClick
                    ? "cursor-pointer hover:bg-[#1C1F25]"
                    : "hover:bg-[#F4F1EA]/[0.025]"
                }`}
              >
                {resolvedColumns.map((col) => {
                  const val = row[col];
                  const isEmpty =
                    val === null ||
                    val === undefined ||
                    val === "" ||
                    (typeof val === "number" && Number.isNaN(val));
                  const isNumeric = typeof val === "number" && !Number.isNaN(val);
                  return (
                    <td
                      key={col}
                      className={`min-w-[48px] max-w-[260px] truncate whitespace-nowrap px-3.5 py-1.5 ${
                        isEmpty
                          ? "text-[#7A8699]"
                          : isNumeric
                          ? "tabular-nums text-right font-mono text-[12px] text-[#F4F1EA]"
                          : "text-[#F4F1EA]"
                      }`}
                      title={formatCellValue(val)}
                    >
                      {formatCellValue(val)}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[#F4F1EA]/[0.08] bg-[#0A0B0E] px-3.5 py-2 text-[12px] text-[#B5B0A6]">
        <span className="tabular-nums font-mono text-[11px]">
          Showing {safePage * pageSize + 1}–
          {Math.min((safePage + 1) * pageSize, sortedRows.length)} of{" "}
          {sortedRows.length.toLocaleString()} rows
        </span>

        <div className="flex items-center gap-2">
          {exportFilename && (
            <button
              type="button"
              onClick={() =>
                exportRowsToCsv(sortedRows, resolvedColumns, exportFilename)
              }
              className="inline-flex items-center gap-1.5 rounded-[6px] border border-[#F4F1EA]/12 bg-[#14161A] px-2.5 py-1 text-[12px] font-medium text-[#F4F1EA] transition-colors hover:bg-[#1C1F25]"
            >
              <Download className="h-3 w-3 text-[#B5B0A6]" strokeWidth={1.5} />
              Export CSV
            </button>
          )}

          {totalPages > 1 && (
            <div className="flex items-center gap-1">
              <button
                type="button"
                disabled={safePage === 0}
                onClick={() => setPage((p) => Math.max(0, p - 1))}
                className="rounded-[6px] border border-[#F4F1EA]/12 bg-[#14161A] px-2.5 py-1 text-[12px] text-[#F4F1EA] transition-colors hover:bg-[#1C1F25] disabled:opacity-40"
              >
                Prev
              </button>
              <span className="tabular-nums px-1.5 font-mono text-[11px] text-[#B5B0A6]">
                {safePage + 1} / {totalPages}
              </span>
              <button
                type="button"
                disabled={safePage >= totalPages - 1}
                onClick={() => setPage((p) => Math.min(totalPages - 1, p + 1))}
                className="rounded-[6px] border border-[#F4F1EA]/12 bg-[#14161A] px-2.5 py-1 text-[12px] text-[#F4F1EA] transition-colors hover:bg-[#1C1F25] disabled:opacity-40"
              >
                Next
              </button>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
