import React, { useCallback, useEffect, useMemo, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import {
  AlertTriangle,
  Check,
  Database,
  Download,
  ExternalLink,
  FileSpreadsheet,
  GitBranch,
  KeyRound,
  Link2,
  Plus,
  RefreshCw,
  Search,
  Sparkles,
  Trash2,
  Upload,
  X,
} from "lucide-react";
import { api, ApiError } from "../api/client";
import { useApp } from "../context/AppContext";
import { transitionFast } from "../lib/motion";
import type {
  CleanOptions,
  CleanPreviewResponse,
  DatasetReport,
  DatasetVersion,
  JobStatusResponse,
  TableRelationship,
  UploadPreviewResponse,
  VersionComparison,
} from "../types/api";
import { DataTable } from "../components/data/DataTable";
import {
  ConfirmDeleteDatasetModal,
  EmptyState,
  ErrorBanner,
  LoadingSkeleton,
  PageHeader,
  StatusBadge,
} from "../components/ui/StateViews";

type DetailTab = "schema" | "report" | "relationships" | "versions" | "append";

function formatBytes(bytes?: number) {
  if (!bytes) return "—";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function DataWorkspacePage() {
  const {
    datasets,
    datasetsLoading,
    selectedDataset,
    setSelectedDataset,
    refreshDatasets,
    askQuestionInWorkspace,
  } = useApp();

  const [searchTerm, setSearchTerm] = useState("");
  const [sortBy, setSortBy] = useState<"name" | "rows" | "quality">("name");
  const [activeTab, setActiveTab] = useState<DetailTab>("schema");

  // Upload state
  const [uploadPanelOpen, setUploadPanelOpen] = useState(false);
  const [dragActive, setDragActive] = useState(false);
  const [selectedFiles, setSelectedFiles] = useState<File[]>([]);
  const [sheetName, setSheetName] = useState("");
  const [tableNameOverride, setTableNameOverride] = useState("");
  const [uploading, setUploading] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [previewData, setPreviewData] = useState<UploadPreviewResponse | null>(
    null
  );
  const [activeJob, setActiveJob] = useState<JobStatusResponse | null>(null);
  const [jobMessage, setJobMessage] = useState<string | null>(null);

  // Selected dataset details
  const [report, setReport] = useState<DatasetReport | null>(null);
  const [reportLoading, setReportLoading] = useState(false);
  const [reportError, setReportError] = useState<string | null>(null);
  const [colFilter, setColFilter] = useState("");

  // Relationships
  const [relationships, setRelationships] = useState<TableRelationship[]>([]);
  const [relLoading, setRelLoading] = useState(false);

  // Versions
  const [versions, setVersions] = useState<DatasetVersion[]>([]);
  const [fromVer, setFromVer] = useState<number | "">("");
  const [toVer, setToVer] = useState<number | "">("");
  const [comparison, setComparison] = useState<VersionComparison | null>(null);
  const [comparing, setComparing] = useState(false);

  // Append records
  const [appendJson, setAppendJson] = useState(
    '[\n  { "example_col": "value" }\n]'
  );
  const [appending, setAppending] = useState(false);
  const [appendMsg, setAppendMsg] = useState<string | null>(null);

  // Dataset deletion state
  const [deleteTarget, setDeleteTarget] = useState<string | null>(null);
  const [deletingDataset, setDeletingDataset] = useState(false);
  const [deleteError, setDeleteError] = useState<string | null>(null);

  // Dataset cleaning preview & apply state
  const [cleanModalOpen, setCleanModalOpen] = useState(false);
  const [cleanPreview, setCleanPreview] = useState<CleanPreviewResponse | null>(null);
  const [cleanPreviewLoading, setCleanPreviewLoading] = useState(false);
  const [cleanApplying, setCleanApplying] = useState(false);
  const [cleanError, setCleanError] = useState<string | null>(null);
  const [cleanPreviewTab, setCleanPreviewTab] = useState<"after" | "before" | "removed">("after");
  const [cleanToast, setCleanToast] = useState<string | null>(null);
  const [cleanToastTable, setCleanToastTable] = useState<string | null>(null);
  const [downloadingDataset, setDownloadingDataset] = useState(false);
  const [cleanOptions, setCleanOptions] = useState<CleanOptions>({
    drop_duplicates: true,
    drop_negative_values: true,
    drop_invalid_dates: true,
    drop_missing_critical: true,
  });

  const loadDatasetDetails = useCallback(async (name: string) => {
    if (!name) {
      setReport(null);
      setVersions([]);
      return;
    }
    setReportLoading(true);
    setReportError(null);
    try {
      const [rep, vers] = await Promise.all([
        api.getDatasetReport(name),
        api.listVersions(name).catch(() => [] as DatasetVersion[]),
      ]);
      setReport(rep);
      setVersions(vers);
      if (vers.length >= 2) {
        setFromVer(vers[vers.length - 1].version);
        setToVer(vers[0].version);
      } else {
        setFromVer("");
        setToVer("");
      }
      setComparison(null);
    } catch (err) {
      setReportError(
        err instanceof ApiError ? err.detail : "Failed to load dataset profile."
      );
    } finally {
      setReportLoading(false);
    }
  }, []);

  const loadRelationships = useCallback(async () => {
    setRelLoading(true);
    try {
      const rels = await api.listRelationships();
      setRelationships(rels);
    } catch {
      setRelationships([]);
    } finally {
      setRelLoading(false);
    }
  }, []);

  useEffect(() => {
    loadDatasetDetails(selectedDataset);
  }, [selectedDataset, loadDatasetDetails]);

  useEffect(() => {
    loadRelationships();
  }, [loadRelationships]);

  const pollJobUntilDone = useCallback(
    async (jobId: string) => {
      for (let i = 0; i < 60; i++) {
        await new Promise((r) => setTimeout(r, 1200));
        const status = await api.getJobStatus(jobId);
        setActiveJob(status);
        if (status.status === "completed") {
          const result = await api.getJobResult(jobId);
          setJobMessage(
            result.table
              ? `Ingested "${result.table}" (${(result.rows ?? 0).toLocaleString()} rows).`
              : `Ingestion completed (${status.completed_files} file(s)).`
          );
          await refreshDatasets();
          if (result.table) setSelectedDataset(result.table);
          await loadRelationships();
          setPreviewData(null);
          setSelectedFiles([]);
          return;
        }
        if (status.status === "failed") {
          throw new Error(status.error || "Ingestion job failed.");
        }
      }
      throw new Error("Upload job timed out while polling.");
    },
    [refreshDatasets, setSelectedDataset, loadRelationships]
  );

  const handlePreviewUpload = async () => {
    if (selectedFiles.length === 0) return;
    setUploading(true);
    setUploadError(null);
    setJobMessage(null);
    try {
      if (selectedFiles.length === 1) {
        const prev = await api.previewUpload(
          selectedFiles[0],
          sheetName.trim() || undefined
        );
        setPreviewData(prev);
      } else {
        const job = await api.uploadFiles(selectedFiles, {
          sheetName: sheetName.trim() || undefined,
          tableName: tableNameOverride.trim() || undefined,
        });
        await pollJobUntilDone(job.job_id);
      }
    } catch (err) {
      setUploadError(
        err instanceof ApiError
          ? err.detail
          : err instanceof Error
            ? err.message
            : "Upload preview failed."
      );
    } finally {
      setUploading(false);
    }
  };

  const handleDirectUpload = async () => {
    if (selectedFiles.length === 0) return;
    setUploading(true);
    setUploadError(null);
    setJobMessage(null);
    try {
      const job = await api.uploadFiles(selectedFiles, {
        sheetName: sheetName.trim() || undefined,
        tableName: tableNameOverride.trim() || undefined,
      });
      await pollJobUntilDone(job.job_id);
    } catch (err) {
      setUploadError(
        err instanceof ApiError
          ? err.detail
          : err instanceof Error
            ? err.message
            : "Upload failed."
      );
    } finally {
      setUploading(false);
    }
  };

  const handleApprovePreview = async () => {
    if (!previewData) return;
    setUploading(true);
    setUploadError(null);
    try {
      const job = await api.approvePreview(previewData.preview_id);
      await pollJobUntilDone(job.job_id);
    } catch (err) {
      setUploadError(
        err instanceof ApiError
          ? err.detail
          : err instanceof Error
            ? err.message
            : "Failed to approve upload."
      );
    } finally {
      setUploading(false);
    }
  };

  const handleRejectPreview = async () => {
    if (!previewData) return;
    try {
      await api.rejectPreview(previewData.preview_id);
    } catch {
      // ignore
    }
    setPreviewData(null);
  };

  const handleDownloadDataset = async (targetName?: string) => {
    const name = targetName || selectedDataset;
    if (!name) return;
    setDownloadingDataset(true);
    try {
      const csv = await api.downloadDatasetCsv(name);
      const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = `${name}_cleaned.csv`;
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
      URL.revokeObjectURL(url);
    } catch (err) {
      setReportError(
        err instanceof ApiError ? err.detail : "Failed to download dataset."
      );
    } finally {
      setDownloadingDataset(false);
    }
  };

  const handleOpenHtmlReport = async () => {
    if (!selectedDataset) return;
    try {
      const html = await api.getDatasetReportHtml(selectedDataset);
      const blob = new Blob([html], { type: "text/html" });
      const url = URL.createObjectURL(blob);
      window.open(url, "_blank", "noopener,noreferrer");
    } catch (err) {
      setReportError(
        err instanceof ApiError ? err.detail : "Failed to open HTML report."
      );
    }
  };

  const handleCompareVersions = async () => {
    if (!selectedDataset || fromVer === "" || toVer === "") return;
    setComparing(true);
    try {
      const diff = await api.compareVersions(
        selectedDataset,
        Number(fromVer),
        Number(toVer)
      );
      setComparison(diff);
    } catch (err) {
      setReportError(
        err instanceof ApiError ? err.detail : "Version comparison failed."
      );
    } finally {
      setComparing(false);
    }
  };

  const handleAppendRecords = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedDataset) return;
    setAppending(true);
    setAppendMsg(null);
    setReportError(null);
    try {
      const parsed = JSON.parse(appendJson);
      if (!Array.isArray(parsed)) {
        throw new Error("Input must be a JSON array of record objects.");
      }
      const res = await api.appendRecords(selectedDataset, parsed);
      setAppendMsg(
        `Appended ${res.appended_rows} row(s) to ${res.table_name}.`
      );
      await refreshDatasets();
      await loadDatasetDetails(selectedDataset);
    } catch (err) {
      setReportError(
        err instanceof ApiError
          ? err.detail
          : err instanceof Error
            ? err.message
            : "Append failed."
      );
    } finally {
      setAppending(false);
    }
  };

  const handleConfirmDeleteDataset = async () => {
    if (!deleteTarget) return;
    setDeletingDataset(true);
    setDeleteError(null);
    try {
      await api.deleteDataset(deleteTarget);
      const deletedName = deleteTarget;
      setDeleteTarget(null);
      if (selectedDataset === deletedName) {
        setReport(null);
        setVersions([]);
      }
      await refreshDatasets();
      await loadRelationships();
    } catch (err) {
      setDeleteError(
        err instanceof ApiError
          ? err.status === 403
            ? "Admin privileges required. Configure Admin API Key in Auth settings."
            : err.detail
          : "Failed to delete dataset."
      );
    } finally {
      setDeletingDataset(false);
    }
  };

  const fetchCleanPreview = async (name: string, opts: CleanOptions) => {
    setCleanPreviewLoading(true);
    setCleanError(null);
    try {
      const res = await api.previewCleanDataset(name, opts);
      setCleanPreview(res);
    } catch (err) {
      setCleanError(
        err instanceof ApiError
          ? err.detail
          : "Failed to generate cleaning preview."
      );
    } finally {
      setCleanPreviewLoading(false);
    }
  };

  const handleOpenCleanPreview = async () => {
    if (!selectedDataset) return;
    const defaultOpts: CleanOptions = {
      drop_duplicates: true,
      drop_negative_values: true,
      drop_invalid_dates: true,
      drop_missing_critical: true,
    };
    setCleanOptions(defaultOpts);
    setCleanModalOpen(true);
    setCleanPreview(null);
    setCleanPreviewTab("after");
    await fetchCleanPreview(selectedDataset, defaultOpts);
  };

  const handleToggleCleanOption = async (key: keyof CleanOptions) => {
    if (!selectedDataset) return;
    const nextOpts: CleanOptions = {
      ...cleanOptions,
      [key]: !cleanOptions[key],
    };
    setCleanOptions(nextOpts);
    await fetchCleanPreview(selectedDataset, nextOpts);
  };

  const handleApplyCleaning = async () => {
    if (!selectedDataset) return;
    setCleanApplying(true);
    setCleanError(null);
    try {
      const res = await api.applyCleanDataset(selectedDataset, cleanOptions);
      setCleanModalOpen(false);
      setCleanPreview(null);
      await Promise.all([
        refreshDatasets(),
        loadDatasetDetails(selectedDataset),
      ]);
      setCleanToast(
        `Cleaned '${res.table_name}' (v${res.version}): ${res.rows_before.toLocaleString()} → ${res.rows_after.toLocaleString()} rows · Quality ${Math.round(res.clean_score)}%`
      );
      setCleanToastTable(res.table_name);
      window.setTimeout(() => {
        setCleanToast(null);
        setCleanToastTable(null);
      }, 10000);
    } catch (err) {
      setCleanError(
        err instanceof ApiError
          ? err.detail
          : "Failed to apply dataset cleaning."
      );
    } finally {
      setCleanApplying(false);
    }
  };

  const filteredDatasets = useMemo(() => {
    const list = datasets.filter(
      (d) =>
        d.table_name.toLowerCase().includes(searchTerm.toLowerCase()) ||
        (d.domain || "").toLowerCase().includes(searchTerm.toLowerCase())
    );
    return [...list].sort((a, b) => {
      if (sortBy === "rows") return b.rows_clean - a.rows_clean;
      if (sortBy === "quality") return b.clean_score - a.clean_score;
      return a.table_name.localeCompare(b.table_name);
    });
  }, [datasets, searchTerm, sortBy]);

  const datasetRelationships = useMemo(
    () =>
      relationships.filter(
        (r) =>
          r.from_table === selectedDataset || r.to_table === selectedDataset
      ),
    [relationships, selectedDataset]
  );

  const filteredColumns = useMemo(() => {
    const cols = report?.profile?.columns || [];
    if (!colFilter.trim()) return cols;
    const q = colFilter.toLowerCase();
    return cols.filter(
      (c) =>
        c.name.toLowerCase().includes(q) ||
        (c.type || "").toLowerCase().includes(q) ||
        (c.dtype || "").toLowerCase().includes(q) ||
        (c.logical_type || "").toLowerCase().includes(q)
    );
  }, [report, colFilter]);

  return (
    <div className="space-y-5">
      <PageHeader
        title="Data Workspace"
        subtitle="Ingest datasets, inspect profiled schemas, manage cross-table relationships, and compare versions."
        actions={
          <>
            <button
              type="button"
              onClick={() => setUploadPanelOpen((v) => !v)}
              className="inline-flex h-9 items-center gap-2 rounded-[8px] bg-[#438BEF] px-3.5 text-[13px] font-semibold text-white hover:bg-[#438BEF]/90"
            >
              <Upload className="h-4 w-4" />
              {uploadPanelOpen ? "Hide Upload" : "Upload Dataset"}
            </button>
            {selectedDataset && (
              <button
                type="button"
                onClick={() =>
                  askQuestionInWorkspace(
                    `Analyze key trends and anomalies in ${selectedDataset}`,
                    selectedDataset
                  )
                }
                className="inline-flex h-9 items-center gap-2 rounded-[8px] border border-[#F2F6F9]/12 bg-[#151A21] px-3.5 text-[13px] font-medium text-[#F2F6F9] hover:border-[#438BEF]/40 hover:bg-[#1B222C]"
              >
                <Sparkles className="h-4 w-4 text-[#438BEF]" />
                Ask Data
              </button>
            )}
          </>
        }
      />

      {/* Upload & Preview Workflow */}
      {uploadPanelOpen && (
        <section className="dp-panel rounded-[12px] p-5">
          <div className="mb-3 flex items-center justify-between">
            <div>
              <h2 className="font-display text-[15px] font-semibold text-[#F2F6F9]">
                Dataset Ingestion &amp; Cleansing
              </h2>
              <p className="text-[12px] text-[#9FB0C3]">
                Supports CSV, Excel (.xlsx/.xls), JSON, and Parquet. Preview cleaning diffs before committing or ingest directly.
              </p>
            </div>
            <button
              type="button"
              onClick={() => setUploadPanelOpen(false)}
              className="rounded p-1 text-[#6B7D92] hover:text-[#F2F6F9]"
            >
              <X className="h-4 w-4" />
            </button>
          </div>

          {uploadError && (
            <div className="mb-3">
              <ErrorBanner
                message={uploadError}
                onDismiss={() => setUploadError(null)}
              />
            </div>
          )}

          {jobMessage && (
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2 rounded-[8px] border border-[#34D399]/30 bg-[#34D399]/10 px-3.5 py-2.5 text-[13px] text-[#34D399]">
              <span>{jobMessage}</span>
              <div className="flex items-center gap-2">
                {selectedDataset && (
                  <button
                    type="button"
                    disabled={downloadingDataset}
                    onClick={() => handleDownloadDataset(selectedDataset)}
                    className="inline-flex items-center gap-1 rounded-[5px] border border-[#34D399]/40 bg-[#0E1319]/70 px-2.5 py-1 text-[11px] font-medium text-[#34D399] hover:bg-[#34D399]/15 disabled:opacity-50"
                  >
                    <Download className="h-3 w-3" />
                    {downloadingDataset ? "Downloading..." : "Download CSV"}
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => setJobMessage(null)}
                  className="text-[#34D399]/75 hover:text-[#34D399]"
                >
                  <X className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>
          )}

          {!previewData ? (
            <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
              <div
                onDragOver={(e) => {
                  e.preventDefault();
                  setDragActive(true);
                }}
                onDragLeave={() => setDragActive(false)}
                onDrop={(e) => {
                  e.preventDefault();
                  setDragActive(false);
                  const files = Array.from(e.dataTransfer.files);
                  if (files.length > 0) setSelectedFiles(files);
                }}
                className={`flex flex-col items-center justify-center rounded-[10px] border-2 border-dashed px-6 py-8 text-center transition-colors lg:col-span-7 ${dragActive
                  ? "border-[#438BEF] bg-[#438BEF]/10"
                  : "border-[#F2F6F9]/14 bg-[#0E1319]"
                  }`}
              >
                <FileSpreadsheet className="h-8 w-8 text-[#438BEF]" />
                <p className="mt-2.5 text-[13px] font-medium text-[#F2F6F9]">
                  Drag and drop dataset files here, or browse
                </p>
                <p className="mt-1 text-[11px] text-[#6B7D92]">
                  CSV, XLSX, XLS, JSON, or Parquet
                </p>
                <label className="mt-4 inline-flex cursor-pointer items-center gap-2 rounded-[6px] border border-[#F2F6F9]/14 bg-[#151A21] px-3.5 py-1.5 text-[12px] font-medium text-[#F2F6F9] hover:border-[#438BEF]/40">
                  <Upload className="h-3.5 w-3.5 text-[#438BEF]" />
                  Choose file(s)
                  <input
                    type="file"
                    multiple
                    accept=".csv,.xlsx,.xls,.json,.parquet"
                    className="hidden"
                    onChange={(e) => {
                      const files = Array.from(e.target.files || []);
                      setSelectedFiles(files);
                    }}
                  />
                </label>

                {selectedFiles.length > 0 && (
                  <div className="mt-3 flex flex-wrap justify-center gap-1.5">
                    {selectedFiles.map((f) => (
                      <span
                        key={f.name}
                        className="rounded-full border border-[#438BEF]/30 bg-[#438BEF]/12 px-2.5 py-0.5 font-mono text-[11px] text-[#60A5FA]"
                      >
                        {f.name} ({formatBytes(f.size)})
                      </span>
                    ))}
                  </div>
                )}
              </div>

              <div className="flex flex-col justify-between space-y-3 rounded-[10px] border border-[#F2F6F9]/[0.08] bg-[#0E1319] p-4 lg:col-span-5">
                <div className="space-y-3">
                  <div>
                    <label className="block text-[11px] font-medium text-[#9FB0C3]">
                      Table Name Override (optional)
                    </label>
                    <input
                      type="text"
                      value={tableNameOverride}
                      onChange={(e) => setTableNameOverride(e.target.value)}
                      placeholder="Auto-derived from filename"
                      className="mt-1 h-8 w-full rounded-[6px] border border-[#F2F6F9]/12 bg-[#151A21] px-2.5 text-[12px] text-[#F2F6F9] placeholder-[#6B7D92] focus:border-[#438BEF] focus:outline-none"
                    />
                  </div>
                  <div>
                    <label className="block text-[11px] font-medium text-[#9FB0C3]">
                      Excel Sheet Name (optional)
                    </label>
                    <input
                      type="text"
                      value={sheetName}
                      onChange={(e) => setSheetName(e.target.value)}
                      placeholder="First sheet by default"
                      className="mt-1 h-8 w-full rounded-[6px] border border-[#F2F6F9]/12 bg-[#151A21] px-2.5 text-[12px] text-[#F2F6F9] placeholder-[#6B7D92] focus:border-[#438BEF] focus:outline-none"
                    />
                  </div>
                </div>

                {activeJob && (
                  <div className="rounded-[6px] border border-[#438BEF]/25 bg-[#438BEF]/10 px-3 py-2 text-[12px] text-[#60A5FA]">
                    Status: <span className="font-mono">{activeJob.status}</span>
                    {activeJob.stage ? ` · ${activeJob.stage}` : ""}
                  </div>
                )}

                <div className="flex flex-wrap gap-2 pt-2">
                  <button
                    type="button"
                    disabled={selectedFiles.length === 0 || uploading}
                    onClick={handlePreviewUpload}
                    className="flex-1 rounded-[6px] bg-[#438BEF] px-3 py-2 text-[12px] font-semibold text-white hover:bg-[#438BEF]/90 disabled:opacity-45"
                  >
                    {uploading ? "Processing..." : "Preview & Cleanse"}
                  </button>
                  <button
                    type="button"
                    disabled={selectedFiles.length === 0 || uploading}
                    onClick={handleDirectUpload}
                    className="rounded-[6px] border border-[#F2F6F9]/12 bg-[#151A21] px-3 py-2 text-[12px] font-medium text-[#F2F6F9] hover:border-[#438BEF]/40 disabled:opacity-45"
                  >
                    Direct Ingest
                  </button>
                </div>
                <p className="text-[11px] leading-relaxed text-[#6B7D92]">
                  <strong className="font-medium text-[#9FB0C3]">Preview &amp; Cleanse</strong>{" "}
                  inspects schema, lists any columns or rows to be removed, and normalizes types before committing.{" "}
                  <strong className="font-medium text-[#9FB0C3]">Direct Ingest</strong> cleans and commits immediately.
                </p>
              </div>
            </div>
          ) : (() => {
            const previewRemovedColumns =
              previewData.removed_columns && previewData.removed_columns.length > 0
                ? previewData.removed_columns
                : (previewData.cleaning?.removed_columns ?? []);
            const previewAuditTrail = Array.isArray(previewData.cleaning?.audit_trail)
              ? previewData.cleaning.audit_trail
              : [];
            const renamedEntries =
              previewData.cleaning?.columns_renamed &&
              !Array.isArray(previewData.cleaning.columns_renamed)
                ? Object.entries(previewData.cleaning.columns_renamed)
                : [];
            const rawScore = previewData.cleaning?.raw_score;
            const cleanScore = previewData.cleaning?.clean_score;

            return (
            <div className="space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-3 rounded-[8px] border border-[#438BEF]/30 bg-[#438BEF]/10 p-3.5">
                <div>
                  <div className="text-[13px] font-semibold text-[#F2F6F9]">
                    Cleaning Preview: {previewData.table_name}
                  </div>
                  <div className="mt-0.5 font-mono text-[11px] text-[#9FB0C3]">
                    Raw: {previewData.raw_shape[0]}×{previewData.raw_shape[1]} → Clean:{" "}
                    {previewData.clean_shape[0]}×{previewData.clean_shape[1]} · Format:{" "}
                    {previewData.ingestion.format}
                    {rawScore != null && cleanScore != null
                      ? ` · Quality: ${Math.round(rawScore)}% → ${Math.round(cleanScore)}%`
                      : ""}
                  </div>
                </div>
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={handleRejectPreview}
                    disabled={uploading}
                    className="rounded-[6px] border border-[#F2F6F9]/15 bg-[#151A21] px-3 py-1.5 text-[12px] font-medium text-[#9FB0C3] hover:text-[#F2F6F9]"
                  >
                    Reject
                  </button>
                  <button
                    type="button"
                    onClick={handleApprovePreview}
                    disabled={uploading}
                    className="inline-flex items-center gap-1.5 rounded-[6px] bg-[#34D399] px-3.5 py-1.5 text-[12px] font-semibold text-[#0B0F14] hover:bg-[#34D399]/90"
                  >
                    <Check className="h-3.5 w-3.5" />
                    {uploading ? "Ingesting..." : "Approve & Commit"}
                  </button>
                </div>
              </div>

              {previewRemovedColumns.length > 0 && (
                <div className="rounded-[8px] border border-[#F87171]/30 bg-[#F87171]/10 p-3 text-[12px]">
                  <div className="mb-1.5 font-semibold text-[#FCA5A5]">
                    Columns Being Removed ({previewRemovedColumns.length})
                  </div>
                  <div className="space-y-1">
                    {previewRemovedColumns.map((rc, idx) => (
                      <div key={idx} className="flex flex-wrap items-center gap-2 text-[#FECACA]">
                        <code className="rounded bg-[#0E1319]/80 px-1.5 py-0.5 font-mono text-[11px] text-[#FCA5A5]">
                          {rc.column}
                        </code>
                        <span className="text-[11px] text-[#E5A9A9]">— {rc.reason}</span>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {renamedEntries.length > 0 && (
                <div className="rounded-[8px] border border-[#F2F6F9]/10 bg-[#0E1319] p-3 text-[12px]">
                  <div className="mb-1.5 font-semibold text-[#9FB0C3]">
                    Normalized Column Names ({renamedEntries.length})
                  </div>
                  <div className="flex flex-wrap gap-1.5">
                    {renamedEntries.map(([orig, next]) => (
                      <span
                        key={orig}
                        className="rounded border border-[#F2F6F9]/10 bg-[#151A21] px-2 py-0.5 font-mono text-[11px] text-[#9FB0C3]"
                      >
                        {orig} → <span className="text-[#F2F6F9]">{next}</span>
                      </span>
                    ))}
                  </div>
                </div>
              )}

              {previewAuditTrail.length > 0 && (
                <div className="rounded-[8px] border border-[#F2F6F9]/10 bg-[#0E1319] p-3 text-[12px]">
                  <div className="mb-1.5 font-semibold text-[#9FB0C3]">
                    Cleaning Operations ({previewAuditTrail.length})
                  </div>
                  <div className="space-y-1">
                    {previewAuditTrail.map((step, idx) => (
                      <div
                        key={idx}
                        className="flex flex-wrap items-baseline justify-between gap-2 text-[11px]"
                      >
                        <div className="text-[#F2F6F9]">
                          <span className="font-medium">{String(step.action ?? step.step ?? "Step")}</span>
                          {step.detail ? (
                            <span className="ml-2 font-mono text-[#9FB0C3]">
                              ({String(step.detail)})
                            </span>
                          ) : null}
                        </div>
                        {step.rows_before != null && step.rows_after != null && (
                          <span className="font-mono text-[#6B7D92]">
                            {String(step.rows_before)} → {String(step.rows_after)} rows
                          </span>
                        )}
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {previewData.warnings.length > 0 && (
                <div className="rounded-[8px] border border-[#FBBF24]/25 bg-[#FBBF24]/10 p-3 text-[12px] text-[#FBBF24]">
                  {previewData.warnings.map((w, i) => (
                    <div key={i} className="flex items-center gap-2">
                      <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
                      <span>{w}</span>
                    </div>
                  ))}
                </div>
              )}

              <div>
                <div className="mb-2 text-[12px] font-semibold text-[#9FB0C3]">
                  Cleaned Sample Preview
                </div>
                <DataTable
                  rows={previewData.clean_sample}
                  pageSize={5}
                  compact
                />
              </div>
            </div>
            );
          })()}
        </section>
      )}

      {/* Main Split: Dataset Library (4 cols) + Dataset Explorer (8 cols) */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        {/* Dataset Library */}
        <div className="dp-panel flex flex-col rounded-[12px] p-4 lg:col-span-4">
          <div className="mb-3 flex items-center justify-between">
            <h2 className="font-display text-[14px] font-semibold text-[#F2F6F9]">
              Dataset Library ({datasets.length})
            </h2>
            <select
              aria-label="Sort datasets"
              value={sortBy}
              onChange={(e) =>
                setSortBy(e.target.value as "name" | "rows" | "quality")
              }
              className="h-7 rounded-[6px] border border-[#F2F6F9]/12 bg-[#0E1319] px-2 text-[11px] text-[#9FB0C3] focus:outline-none"
            >
              <option value="name">Sort: Name</option>
              <option value="rows">Sort: Rows</option>
              <option value="quality">Sort: Quality</option>
            </select>
          </div>

          <div className="relative mb-3">
            <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[#6B7D92]" />
            <input
              type="text"
              value={searchTerm}
              onChange={(e) => setSearchTerm(e.target.value)}
              placeholder="Filter tables or domains..."
              className="h-8 w-full rounded-[6px] border border-[#F2F6F9]/12 bg-[#0E1319] pl-8 pr-3 text-[12px] text-[#F2F6F9] placeholder-[#6B7D92] focus:border-[#438BEF] focus:outline-none"
            />
          </div>

          {datasetsLoading ? (
            <LoadingSkeleton rows={5} />
          ) : filteredDatasets.length === 0 ? (
            <div className="dp-sunken rounded-[8px] px-4 py-8 text-center text-[12px] text-[#9FB0C3]">
              No matching datasets found.
            </div>
          ) : (
            <div className="max-h-[580px] space-y-1.5 overflow-y-auto pr-1">
              {filteredDatasets.map((ds) => {
                const active = ds.table_name === selectedDataset;
                return (
                  <button
                    key={ds.table_name}
                    type="button"
                    onClick={() => setSelectedDataset(ds.table_name)}
                    className={`w-full rounded-[8px] border p-3 text-left transition-all ${active
                      ? "border-[#438BEF]/45 bg-[#438BEF]/12"
                      : "border-[#F2F6F9]/[0.06] bg-[#0E1319] hover:border-[#F2F6F9]/15 hover:bg-[#1B222C]"
                      }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="truncate font-mono text-[13px] font-medium text-[#F2F6F9]">
                        {ds.table_name}
                      </span>
                      <span className="font-mono text-[11px] text-[#9FB0C3]">
                        v{ds.version}
                      </span>
                    </div>
                    <div className="mt-1.5 flex items-center justify-between text-[11px] text-[#9FB0C3]">
                      <span className="tabular-nums">
                        {ds.rows_clean.toLocaleString()} rows
                      </span>
                      <span>
                        {ds.domain || "general"} ·{" "}
                        <span className="tabular-nums text-[#34D399]">
                          {Math.round(ds.clean_score)}%
                        </span>
                      </span>
                    </div>
                  </button>
                );
              })}
            </div>
          )}
        </div>

        {/* Dataset Detail & Schema Explorer */}
        <div className="dp-panel rounded-[12px] p-5 lg:col-span-8">
          {!selectedDataset ? (
            <EmptyState
              icon={<Database className="h-5 w-5" />}
              title="Select a dataset to inspect"
              description="Choose a dataset from the library or upload a new file to explore its schema, statistics, quality profile, and relationships."
            />
          ) : (
            <div className="space-y-4">
              {reportError && (
                <ErrorBanner
                  message={reportError}
                  onRetry={() => loadDatasetDetails(selectedDataset)}
                  onDismiss={() => setReportError(null)}
                />
              )}

              {/* Dataset Summary Strip */}
              <div className="flex flex-wrap items-start justify-between gap-3 border-b border-[#F2F6F9]/[0.08] pb-4">
                <div>
                  <div className="flex flex-wrap items-center gap-2">
                    <h2 className="font-mono text-[18px] font-semibold text-[#F2F6F9]">
                      {selectedDataset}
                    </h2>
                    {report && (
                      <>
                        <StatusBadge tone="primary">
                          v{report.version}
                        </StatusBadge>
                        {report.domain?.domain && (
                          <StatusBadge tone="info">
                            {report.domain.domain}
                          </StatusBadge>
                        )}
                      </>
                    )}
                  </div>
                  {report && (
                    <div className="mt-1.5 flex flex-wrap items-center gap-4 text-[12px] text-[#9FB0C3]">
                      <span className="tabular-nums">
                        {report.rows_clean.toLocaleString()} clean rows (
                        {report.rows_raw.toLocaleString()} raw)
                      </span>
                      <span className="tabular-nums">
                        {report.columns_count} columns
                      </span>
                      {report.ingestion?.format && (
                        <span className="uppercase">
                          {report.ingestion.format} ·{" "}
                          {formatBytes(report.ingestion.file_size_bytes)}
                        </span>
                      )}
                      {report.quality?.clean_score != null && (
                        <span className="tabular-nums text-[#34D399]">
                          Quality {Math.round(report.quality.clean_score)}%
                        </span>
                      )}
                      {Boolean(report.cleaning_summary) && (
                        <StatusBadge tone="success">Cleaned</StatusBadge>
                      )}
                    </div>
                  )}
                </div>

                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={handleOpenCleanPreview}
                    className={
                      report?.cleaning_summary
                        ? "inline-flex h-8 items-center gap-1.5 rounded-[6px] border border-[#F4F1EA]/12 bg-[#0A0B0E] px-3 text-[12px] font-medium text-[#B5B0A6] transition-colors hover:border-[#D4A359]/35 hover:text-[#E9C482]"
                        : "inline-flex h-8 items-center gap-1.5 rounded-[6px] border border-[#D4A359]/35 bg-[#D4A359]/12 px-3 text-[12px] font-medium text-[#E9C482] transition-colors hover:bg-[#D4A359]/22"
                    }
                  >
                    <Sparkles className="h-3.5 w-3.5" strokeWidth={1.5} />
                    {report?.cleaning_summary ? "Re-clean Dataset" : "Clean Dataset"}
                  </button>
                  <button
                    type="button"
                    onClick={() => handleDownloadDataset(selectedDataset)}
                    disabled={downloadingDataset}
                    className="inline-flex h-8 items-center gap-1.5 rounded-[6px] border border-[#4CA87A]/35 bg-[#4CA87A]/12 px-3 text-[12px] font-medium text-[#8DE0B4] transition-colors hover:bg-[#4CA87A]/22 disabled:opacity-50"
                  >
                    <Download className="h-3.5 w-3.5" strokeWidth={1.5} />
                    {downloadingDataset ? "Downloading..." : "Download CSV"}
                  </button>
                  <button
                    type="button"
                    onClick={handleOpenHtmlReport}
                    className="inline-flex h-8 items-center gap-1.5 rounded-[6px] border border-[#F4F1EA]/12 bg-[#0A0B0E] px-3 text-[12px] font-medium text-[#B5B0A6] transition-colors hover:border-[#F4F1EA]/25 hover:text-[#F4F1EA]"
                  >
                    <ExternalLink className="h-3.5 w-3.5" strokeWidth={1.5} />
                    HTML report
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      setDeleteError(null);
                      setDeleteTarget(selectedDataset);
                    }}
                    className="inline-flex h-8 items-center gap-1.5 rounded-[6px] border border-[#D96B6B]/30 bg-[#D96B6B]/10 px-3 text-[12px] font-medium text-[#F1A3A3] transition-colors hover:bg-[#D96B6B]/20"
                  >
                    <Trash2 className="h-3.5 w-3.5" strokeWidth={1.5} />
                    Delete
                  </button>
                </div>
              </div>

              {/* Detail Tabs */}
              <div className="flex flex-wrap gap-1 border-b border-[#F2F6F9]/[0.08] pb-2">
                {(
                  [
                    { id: "schema", label: "Schema & Profile" },
                    { id: "report", label: "Executive Report" },
                    {
                      id: "relationships",
                      label: `Relationships (${datasetRelationships.length})`,
                    },
                    { id: "versions", label: `Versions (${versions.length})` },
                    { id: "append", label: "Append Records" },
                  ] as const
                ).map((tab) => (
                  <button
                    key={tab.id}
                    type="button"
                    onClick={() => setActiveTab(tab.id)}
                    className={`rounded-[6px] px-3 py-1.5 text-[12px] font-medium transition-colors ${activeTab === tab.id
                      ? "bg-[#438BEF]/16 text-[#60A5FA]"
                      : "text-[#9FB0C3] hover:bg-[#0E1319] hover:text-[#F2F6F9]"
                      }`}
                  >
                    {tab.label}
                  </button>
                ))}
              </div>

              {reportLoading ? (
                <LoadingSkeleton rows={6} />
              ) : (
                <>
                  {/* TAB 1: Schema & Profile */}
                  {activeTab === "schema" && (
                    <div className="space-y-3">
                      <div className="flex items-center justify-between gap-2">
                        <input
                          type="text"
                          value={colFilter}
                          onChange={(e) => setColFilter(e.target.value)}
                          placeholder="Filter columns by name or type..."
                          className="h-8 w-full max-w-xs rounded-[6px] border border-[#F2F6F9]/12 bg-[#0E1319] px-3 text-[12px] text-[#F2F6F9] placeholder-[#6B7D92] focus:border-[#438BEF] focus:outline-none"
                        />
                        <span className="font-mono text-[11px] text-[#6B7D92]">
                          {filteredColumns.length} columns
                        </span>
                      </div>

                      {filteredColumns.length === 0 ? (
                        <div className="dp-sunken rounded-[8px] p-6 text-center text-[13px] text-[#9FB0C3]">
                          No column profile metadata available.
                        </div>
                      ) : (
                        <div className="overflow-x-auto rounded-[8px] border border-[#F2F6F9]/[0.08] bg-[#0E1319]">
                          <table className="w-full border-collapse text-left text-[12px]">
                            <thead>
                              <tr className="border-b border-[#F2F6F9]/[0.08] bg-[#151A21] text-[11px] uppercase tracking-wider text-[#9FB0C3]">
                                <th className="px-3 py-2">Column</th>
                                <th className="px-3 py-2">Type</th>
                                <th className="px-3 py-2 text-right">Nulls</th>
                                <th className="px-3 py-2 text-right">Unique</th>
                                <th className="px-3 py-2 text-right">Min / Max</th>
                                <th className="px-3 py-2">Sample Values</th>
                              </tr>
                            </thead>
                            <tbody className="divide-y divide-[#F2F6F9]/[0.05]">
                              {filteredColumns.map((col) => {
                                const isLinked = datasetRelationships.some(
                                  (r) =>
                                    (r.from_table === selectedDataset &&
                                      r.from_column === col.name) ||
                                    (r.to_table === selectedDataset &&
                                      r.to_column === col.name)
                                );
                                return (
                                  <tr
                                    key={col.name}
                                    className="hover:bg-[#151A21]/70"
                                  >
                                    <td className="px-3 py-2 font-mono font-medium text-[#F2F6F9]">
                                      <div className="flex items-center gap-1.5">
                                        {(isLinked || col.is_primary_key_candidate || col.is_foreign_key_candidate) && (
                                          <span title={col.is_primary_key_candidate ? "Primary key candidate" : "Linked / Foreign key"}>
                                            <KeyRound className="h-3 w-3 text-[#438BEF]" />
                                          </span>
                                        )}
                                        <span>{col.name}</span>
                                        {col.is_primary_key_candidate && (
                                          <span className="rounded bg-[#438BEF]/15 px-1 py-0.5 text-[9px] font-semibold text-[#60A5FA]">
                                            PK
                                          </span>
                                        )}
                                        {col.is_foreign_key_candidate && (
                                          <span className="rounded bg-[#A78BFA]/15 px-1 py-0.5 text-[9px] font-semibold text-[#C4B5FD]">
                                            FK
                                          </span>
                                        )}
                                        {col.is_kpi_candidate && (
                                          <span className="rounded bg-[#34D399]/15 px-1 py-0.5 text-[9px] font-semibold text-[#34D399]">
                                            KPI
                                          </span>
                                        )}
                                      </div>
                                    </td>
                                    <td className="px-3 py-2">
                                      <span className="rounded bg-[#151A21] px-1.5 py-0.5 font-mono text-[11px] text-[#38BDF8]">
                                        {col.type || col.logical_type || col.dtype || "unknown"}
                                      </span>
                                    </td>
                                    <td className="tabular-nums px-3 py-2 text-right font-mono text-[#9FB0C3]">
                                      {col.null_count != null
                                        ? `${col.null_count} (${(col.null_pct ?? 0).toFixed(1)}%)`
                                        : col.null_pct != null
                                          ? `${col.null_pct.toFixed(1)}%`
                                          : "—"}
                                    </td>
                                    <td className="tabular-nums px-3 py-2 text-right font-mono text-[#9FB0C3]">
                                      {(col.distinct_count ?? col.unique_count) != null
                                        ? (col.distinct_count ?? col.unique_count)!.toLocaleString()
                                        : "—"}
                                    </td>
                                    <td className="tabular-nums px-3 py-2 text-right font-mono text-[11px] text-[#9FB0C3]">
                                      {col.min != null || col.max != null
                                        ? `${col.min ?? "—"} .. ${col.max ?? "—"}`
                                        : "—"}
                                    </td>
                                    <td className="max-w-[220px] truncate px-3 py-2 text-[11px] text-[#6B7D92]">
                                      {col.sample_values
                                        ?.slice(0, 3)
                                        .map((v) => String(v))
                                        .join(", ") || "—"}
                                    </td>
                                  </tr>
                                );
                              })}
                            </tbody>
                          </table>
                        </div>
                      )}
                    </div>
                  )}

                  {/* TAB 2: Executive Report */}
                  {activeTab === "report" && report && (
                    <div className="space-y-4">
                      {report.executive_summary && (
                        <div className="dp-sunken rounded-[8px] p-4">
                          <div className="text-[11px] font-semibold uppercase tracking-wider text-[#438BEF]">
                            Executive Summary
                          </div>
                          <p className="mt-1.5 text-[13px] leading-relaxed text-[#F2F6F9]">
                            {report.executive_summary}
                          </p>
                        </div>
                      )}

                      {report.key_metrics && report.key_metrics.length > 0 && (
                        <div className="grid grid-cols-2 gap-3 sm:grid-cols-3">
                          {report.key_metrics.slice(0, 6).map((m, idx) => (
                            <div
                              key={idx}
                              className="dp-sunken rounded-[8px] p-3"
                            >
                              <div className="text-[11px] text-[#9FB0C3]">
                                {m.name}
                              </div>
                              <div className="mt-1 tabular-nums font-mono text-[16px] font-semibold text-[#F2F6F9]">
                                {String(m.value)}
                                {m.unit ? ` ${m.unit}` : ""}
                              </div>
                            </div>
                          ))}
                        </div>
                      )}

                      {report.recommendations &&
                        report.recommendations.length > 0 && (
                          <div className="dp-sunken rounded-[8px] p-4">
                            <div className="text-[12px] font-semibold text-[#F2F6F9]">
                              Recommendations
                            </div>
                            <ul className="mt-2 list-disc space-y-1 pl-4 text-[12px] text-[#9FB0C3]">
                              {report.recommendations.map((rec, i) => (
                                <li key={i}>{rec}</li>
                              ))}
                            </ul>
                          </div>
                        )}
                    </div>
                  )}

                  {/* TAB 3: Relationships */}
                  {activeTab === "relationships" && (
                    <div className="space-y-3">
                      <div className="flex items-center justify-between">
                        <span className="text-[12px] text-[#9FB0C3]">
                          Detected &amp; confirmed join keys synced with Neo4j
                        </span>
                        <button
                          type="button"
                          onClick={async () => {
                            setRelLoading(true);
                            try {
                              await api.detectRelationships();
                              await loadRelationships();
                            } finally {
                              setRelLoading(false);
                            }
                          }}
                          disabled={relLoading}
                          className="inline-flex items-center gap-1.5 rounded-[6px] border border-[#438BEF]/30 bg-[#438BEF]/12 px-3 py-1.5 text-[12px] font-medium text-[#60A5FA] hover:bg-[#438BEF]/20"
                        >
                          <RefreshCw
                            className={`h-3.5 w-3.5 ${relLoading ? "animate-spin" : ""
                              }`}
                          />
                          Detect Relationships
                        </button>
                      </div>

                      {datasetRelationships.length === 0 ? (
                        <div className="dp-sunken rounded-[8px] p-6 text-center text-[12px] text-[#9FB0C3]">
                          No relationships found for {selectedDataset}.
                        </div>
                      ) : (
                        <div className="space-y-2">
                          {datasetRelationships.map((rel) => (
                            <div
                              key={rel.id}
                              className="flex flex-wrap items-center justify-between gap-2 rounded-[8px] border border-[#F2F6F9]/[0.07] bg-[#0E1319] p-3"
                            >
                              <div className="flex items-center gap-2 font-mono text-[12px]">
                                <Link2 className="h-3.5 w-3.5 text-[#438BEF]" />
                                <span className="text-[#F2F6F9]">
                                  {rel.from_table}.{rel.from_column}
                                </span>
                                <span className="text-[#6B7D92]">→</span>
                                <span className="text-[#F2F6F9]">
                                  {rel.to_table}.{rel.to_column}
                                </span>
                                <StatusBadge
                                  tone={
                                    rel.status === "confirmed"
                                      ? "success"
                                      : rel.status === "rejected"
                                        ? "danger"
                                        : "warning"
                                  }
                                >
                                  {rel.status}
                                </StatusBadge>
                              </div>
                              <div className="flex items-center gap-1.5">
                                {rel.status !== "confirmed" && (
                                  <button
                                    type="button"
                                    onClick={async () => {
                                      await api.confirmRelationship(rel.id);
                                      await loadRelationships();
                                    }}
                                    className="rounded border border-[#34D399]/30 bg-[#34D399]/10 px-2 py-1 text-[11px] text-[#34D399] hover:bg-[#34D399]/20"
                                  >
                                    Confirm
                                  </button>
                                )}
                                {rel.status !== "rejected" && (
                                  <button
                                    type="button"
                                    onClick={async () => {
                                      await api.rejectRelationship(rel.id);
                                      await loadRelationships();
                                    }}
                                    className="rounded border border-[#FBBF24]/30 bg-[#FBBF24]/10 px-2 py-1 text-[11px] text-[#FBBF24] hover:bg-[#FBBF24]/20"
                                  >
                                    Reject
                                  </button>
                                )}
                                <button
                                  type="button"
                                  onClick={async () => {
                                    await api.deleteRelationship(rel.id);
                                    await loadRelationships();
                                  }}
                                  title="Delete (Admin)"
                                  className="rounded p-1 text-[#6B7D92] hover:text-[#F87171]"
                                >
                                  <Trash2 className="h-3.5 w-3.5" />
                                </button>
                              </div>
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                  )}

                  {/* TAB 4: Versions */}
                  {activeTab === "versions" && (
                    <div className="space-y-4">
                      {versions.length === 0 ? (
                        <div className="dp-sunken rounded-[8px] p-6 text-center text-[12px] text-[#9FB0C3]">
                          Only a single version exists or version history is empty.
                        </div>
                      ) : (
                        <>
                          <div className="flex flex-wrap items-center gap-2">
                            <GitBranch className="h-4 w-4 text-[#438BEF]" />
                            <select
                              value={fromVer}
                              onChange={(e) =>
                                setFromVer(Number(e.target.value))
                              }
                              className="h-8 rounded-[6px] border border-[#F2F6F9]/12 bg-[#0E1319] px-2 text-[12px] text-[#F2F6F9]"
                            >
                              {versions.map((v) => (
                                <option key={v.version} value={v.version}>
                                  v{v.version} ({v.rows_clean} rows)
                                </option>
                              ))}
                            </select>
                            <span className="text-[12px] text-[#6B7D92]">→</span>
                            <select
                              value={toVer}
                              onChange={(e) => setToVer(Number(e.target.value))}
                              className="h-8 rounded-[6px] border border-[#F2F6F9]/12 bg-[#0E1319] px-2 text-[12px] text-[#F2F6F9]"
                            >
                              {versions.map((v) => (
                                <option key={v.version} value={v.version}>
                                  v{v.version} ({v.rows_clean} rows)
                                </option>
                              ))}
                            </select>
                            <button
                              type="button"
                              onClick={handleCompareVersions}
                              disabled={comparing}
                              className="h-8 rounded-[6px] bg-[#438BEF] px-3 text-[12px] font-semibold text-white hover:bg-[#438BEF]/90 disabled:opacity-50"
                            >
                              {comparing ? "Comparing..." : "Compare Versions"}
                            </button>
                          </div>

                          {comparison && (
                            <div className="dp-sunken space-y-3 rounded-[8px] p-4 text-[12px]">
                              <div className="flex flex-wrap gap-4">
                                <span>
                                  Row delta:{" "}
                                  <strong className="font-mono text-[#F2F6F9]">
                                    {comparison.quality_comparison.row_delta >= 0
                                      ? "+"
                                      : ""}
                                    {comparison.quality_comparison.row_delta}
                                  </strong>
                                </span>
                                <span>
                                  Quality delta:{" "}
                                  <strong className="font-mono text-[#F2F6F9]">
                                    {comparison.quality_comparison.score_delta.toFixed(
                                      1
                                    )}
                                    %
                                  </strong>
                                </span>
                              </div>
                              {comparison.added_columns.length > 0 && (
                                <div className="text-[#34D399]">
                                  + Added columns:{" "}
                                  {comparison.added_columns.join(", ")}
                                </div>
                              )}
                              {comparison.removed_columns.length > 0 && (
                                <div className="text-[#F87171]">
                                  - Removed columns:{" "}
                                  {comparison.removed_columns.join(", ")}
                                </div>
                              )}
                            </div>
                          )}
                        </>
                      )}
                    </div>
                  )}

                  {/* TAB 5: Append Records */}
                  {activeTab === "append" && (
                    <form onSubmit={handleAppendRecords} className="space-y-3">
                      <p className="text-[12px] text-[#9FB0C3]">
                        Append a JSON array of records directly to{" "}
                        <code className="font-mono text-[#F2F6F9]">
                          {selectedDataset}
                        </code>{" "}
                        and trigger dataset change events.
                      </p>
                      <textarea
                        rows={6}
                        value={appendJson}
                        onChange={(e) => setAppendJson(e.target.value)}
                        className="w-full rounded-[8px] border border-[#F2F6F9]/12 bg-[#0E1319] p-3 font-mono text-[12px] text-[#F2F6F9] focus:border-[#438BEF] focus:outline-none"
                      />
                      {appendMsg && (
                        <div className="text-[12px] text-[#34D399]">
                          {appendMsg}
                        </div>
                      )}
                      <button
                        type="submit"
                        disabled={appending}
                        className="inline-flex items-center gap-1.5 rounded-[6px] bg-[#438BEF] px-3.5 py-2 text-[12px] font-semibold text-white hover:bg-[#438BEF]/90 disabled:opacity-50"
                      >
                        <Plus className="h-3.5 w-3.5" />
                        {appending ? "Appending..." : "Append Records"}
                      </button>
                    </form>
                  )}
                </>
              )}
            </div>
          )}
        </div>
      </div>

      <ConfirmDeleteDatasetModal
        datasetName={deleteTarget ?? ""}
        open={deleteTarget !== null}
        deleting={deletingDataset}
        error={deleteError}
        onCancel={() => {
          if (!deletingDataset) {
            setDeleteTarget(null);
            setDeleteError(null);
          }
        }}
        onConfirm={handleConfirmDeleteDataset}
      />

      <AnimatePresence>
        {cleanModalOpen && (
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            className="fixed inset-0 z-50 flex items-center justify-center bg-[#0D0E11]/80 p-4 backdrop-blur-sm"
            role="dialog"
            aria-modal="true"
            aria-labelledby="clean-dataset-modal-title"
            onClick={() => {
              if (!cleanApplying) setCleanModalOpen(false);
            }}
          >
            <motion.div
              initial={{ opacity: 0, y: 10, scale: 0.98 }}
              animate={{ opacity: 1, y: 0, scale: 1 }}
              exit={{ opacity: 0, y: 10, scale: 0.98 }}
              transition={transitionFast}
              onClick={(e) => e.stopPropagation()}
              className="dp-glass flex max-h-[88vh] w-full max-w-4xl flex-col overflow-hidden rounded-[12px]"
            >
              <div className="flex items-center justify-between border-b border-[#F4F1EA]/10 px-5 py-3.5">
                <div className="flex items-center gap-2">
                  <Sparkles className="h-4 w-4 text-[#D4A359]" strokeWidth={1.5} />
                  <h2
                    id="clean-dataset-modal-title"
                    className="font-display text-[15px] font-semibold text-[#F4F1EA]"
                  >
                    Clean Dataset Preview —{" "}
                    <span className="font-mono text-[#D4A359]">{selectedDataset}</span>
                  </h2>
                </div>
                <button
                  type="button"
                  onClick={() => {
                    if (!cleanApplying) setCleanModalOpen(false);
                  }}
                  aria-label="Close clean preview"
                  className="rounded-[6px] p-1 text-[#B5B0A6] transition-colors hover:bg-[#F4F1EA]/10 hover:text-[#F4F1EA]"
                >
                  <X className="h-4 w-4" strokeWidth={1.5} />
                </button>
              </div>

              <div className="flex-1 space-y-4 overflow-y-auto p-5">
                {cleanError && <ErrorBanner message={cleanError} />}
                {Boolean(report?.cleaning_summary) && (
                  <div className="rounded-[8px] border border-[#4CA87A]/25 bg-[#4CA87A]/10 px-3.5 py-2.5 text-[12px] text-[#8DE0B4]">
                    This dataset was already cleaned on ingest (v{report?.version}). Adjust the rules below if you want to re-clean with different options.
                  </div>
                )}
                <div className="space-y-2.5">
                  <div className="text-[11px] leading-relaxed text-[#B5B0A6]">
                    Configure row-level cleaning rules below. Automatic structural hygiene also runs to trim whitespace, convert null tokens (<code className="font-mono text-[#F4F1EA]">"N/A"</code>, <code className="font-mono text-[#F4F1EA]">"null"</code>, empty strings) to <code className="font-mono text-[#F4F1EA]">NULL</code>, drop 100% empty or sparse (&lt;50% populated) columns, normalize column names to <code className="font-mono text-[#F4F1EA]">snake_case</code>, and infer native types.
                  </div>
                  <div className="dp-sunken grid grid-cols-1 gap-3 rounded-[8px] p-3.5 text-[12px] sm:grid-cols-2">
                    {(
                      [
                        {
                          key: "drop_duplicates",
                          label: "Remove duplicate rows",
                          description:
                            "Drops exact duplicate records across all columns (after domain validation) so counts and aggregations are not inflated.",
                        },
                        {
                          key: "drop_negative_values",
                          label: "Remove negative metric values",
                          description:
                            "Drops rows with negative numbers in quantity, price, cost, revenue, amount, total, stock, or discount columns.",
                        },
                        {
                          key: "drop_invalid_dates",
                          label: "Remove invalid or future dates",
                          description:
                            "Parses date and timestamp columns and drops rows with unparseable date strings or timestamps in the future.",
                        },
                        {
                          key: "drop_missing_critical",
                          label: "Remove rows with missing metrics",
                          description:
                            "Drops rows where numeric metric/KPI columns (such as quantity, price, or revenue) are null or missing.",
                        },
                      ] as Array<{ key: keyof CleanOptions; label: string; description: string }>
                    ).map((opt) => (
                      <label
                        key={opt.key}
                        className="flex cursor-pointer items-start gap-2.5 rounded-[6px] border border-[#F4F1EA]/[0.06] bg-[#0A0B0E]/60 p-2.5 transition-colors hover:border-[#D4A359]/30"
                      >
                        <input
                          type="checkbox"
                          checked={Boolean(cleanOptions[opt.key])}
                          disabled={cleanPreviewLoading || cleanApplying}
                          onChange={() => handleToggleCleanOption(opt.key)}
                          className="mt-0.5 h-3.5 w-3.5 shrink-0 accent-[#D4A359]"
                        />
                        <div>
                          <div className="font-medium text-[#F4F1EA]">{opt.label}</div>
                          <div className="mt-0.5 text-[11px] leading-snug text-[#9FB0C3]">
                            {opt.description}
                          </div>
                        </div>
                      </label>
                    ))}
                  </div>
                </div>
                {cleanPreviewLoading ? (
                  <LoadingSkeleton rows={6} />
                ) : cleanPreview ? (
                  <>
                    <div className="grid grid-cols-2 gap-3 sm:grid-cols-3">
                      <div className="dp-sunken rounded-[8px] p-3">
                        <div className="text-[11px] uppercase tracking-wider text-[#B5B0A6]">
                          Rows (Before → After)
                        </div>
                        <div className="mt-1 font-mono text-[16px] font-semibold text-[#F4F1EA]">
                          {cleanPreview.rows_before.toLocaleString()} →{" "}
                          <span className="text-[#4CA87A]">
                            {cleanPreview.rows_after.toLocaleString()}
                          </span>
                        </div>
                      </div>
                      <div className="dp-sunken rounded-[8px] p-3">
                        <div className="text-[11px] uppercase tracking-wider text-[#B5B0A6]">
                          Columns (Before → After)
                        </div>
                        <div className="mt-1 font-mono text-[16px] font-semibold text-[#F4F1EA]">
                          {cleanPreview.columns_before.length} →{" "}
                          <span className="text-[#4CA87A]">
                            {cleanPreview.columns_after.length}
                          </span>
                        </div>
                      </div>
                      <div className="dp-sunken rounded-[8px] p-3">
                        <div className="text-[11px] uppercase tracking-wider text-[#B5B0A6]">
                          Cells Cleaned / Steps
                        </div>
                        <div className="mt-1 font-mono text-[16px] font-semibold text-[#D4A359]">
                          {(cleanPreview.cells_changed ?? 0).toLocaleString()} cells ·{" "}
                          {cleanPreview.transformations.length} steps
                        </div>
                      </div>
                    </div>

                    {cleanPreview.has_changes === false &&
                      cleanPreview.transformations.length === 0 && (
                        <div className="rounded-[8px] border border-[#4CA87A]/30 bg-[#4CA87A]/10 px-3.5 py-2.5 text-[12px] text-[#8DE0B4]">
                          No dirty rows or formatting issues detected. Dataset is already clean.
                        </div>
                      )}

                    {((cleanPreview.removed_columns?.length ?? 0) > 0 ||
                      cleanPreview.columns_before.length > cleanPreview.columns_after.length) && (
                      <div className="rounded-[8px] border border-[#F87171]/30 bg-[#F87171]/10 px-3.5 py-2.5 text-[12px]">
                        <div className="mb-1.5 font-semibold text-[#FCA5A5]">
                          Columns Being Removed (
                          {cleanPreview.removed_columns?.length ??
                            cleanPreview.columns_before.length - cleanPreview.columns_after.length}
                          )
                        </div>
                        {cleanPreview.removed_columns && cleanPreview.removed_columns.length > 0 ? (
                          <div className="space-y-1">
                            {cleanPreview.removed_columns.map((rc, idx) => (
                              <div key={idx} className="flex flex-wrap items-center gap-2 text-[#FECACA]">
                                <code className="rounded bg-[#0A0B0E]/80 px-1.5 py-0.5 font-mono text-[11px] text-[#FCA5A5]">
                                  {rc.column}
                                </code>
                                <span className="text-[11px] text-[#E5A9A9]">— {rc.reason}</span>
                              </div>
                            ))}
                          </div>
                        ) : (
                          <div className="flex flex-wrap gap-1.5">
                            {cleanPreview.columns_before
                              .filter((c) => !cleanPreview.columns_after.includes(c))
                              .map((c) => (
                                <code
                                  key={c}
                                  className="rounded bg-[#0A0B0E]/80 px-1.5 py-0.5 font-mono text-[11px] text-[#FCA5A5]"
                                >
                                  {c}
                                </code>
                              ))}
                          </div>
                        )}
                      </div>
                    )}

                    {cleanPreview.warnings.length > 0 && (
                      <div className="rounded-[8px] border border-[#D4A359]/30 bg-[#D4A359]/10 px-3.5 py-2.5 text-[12px] text-[#E9C482]">
                        {cleanPreview.warnings.map((w, idx) => (
                          <div key={idx}>{w}</div>
                        ))}
                      </div>
                    )}

                    <div>
                      <div className="mb-2 text-[12px] font-semibold uppercase tracking-wider text-[#B5B0A6]">
                        Proposed Transformations
                      </div>
                      {cleanPreview.transformations.length === 0 ? (
                        <div className="dp-sunken rounded-[8px] px-3.5 py-2.5 text-[12px] text-[#B5B0A6]">
                          No structural transformations required.
                        </div>
                      ) : (
                        <div className="space-y-1.5">
                          {cleanPreview.transformations.map((step, i) => (
                            <div
                              key={i}
                              className="dp-sunken flex flex-wrap items-center justify-between gap-2 rounded-[8px] px-3.5 py-2 text-[12px]"
                            >
                              <div>
                                <div>
                                  <span className="font-mono font-semibold text-[#D4A359]">
                                    {step.step}
                                  </span>
                                  <span className="mx-2 text-[#7C7870]">·</span>
                                  <span className="text-[#F4F1EA]">{step.action}</span>
                                </div>
                                {step.detail && (
                                  <div className="mt-0.5 font-mono text-[11px] text-[#9FB0C3]">
                                    {step.detail}
                                  </div>
                                )}
                              </div>
                              <div className="font-mono text-[11px] text-[#B5B0A6]">
                                {step.rows_before} → {step.rows_after} rows ·{" "}
                                {step.columns_affected} cols
                              </div>
                            </div>
                          ))}
                        </div>
                      )}
                    </div>

                    <div>
                      <div className="mb-2 flex items-center justify-between">
                        <span className="text-[12px] font-semibold uppercase tracking-wider text-[#B5B0A6]">
                          Row Preview
                        </span>
                        <div className="flex gap-1 rounded-[6px] border border-[#F4F1EA]/10 bg-[#0A0B0E] p-0.5">
                          <button
                            type="button"
                            onClick={() => setCleanPreviewTab("after")}
                            className={`rounded-[5px] px-2.5 py-1 text-[11px] font-medium transition-colors ${cleanPreviewTab === "after"
                              ? "bg-[#D4A359] text-[#0D0E11]"
                              : "text-[#B5B0A6] hover:text-[#F4F1EA]"
                              }`}
                          >
                            After Cleaning
                          </button>
                          <button
                            type="button"
                            onClick={() => setCleanPreviewTab("before")}
                            className={`rounded-[5px] px-2.5 py-1 text-[11px] font-medium transition-colors ${cleanPreviewTab === "before"
                              ? "bg-[#D4A359] text-[#0D0E11]"
                              : "text-[#B5B0A6] hover:text-[#F4F1EA]"
                              }`}
                          >
                            Before Cleaning
                          </button>
                          <button
                            type="button"
                            onClick={() => setCleanPreviewTab("removed")}
                            className={`rounded-[5px] px-2.5 py-1 text-[11px] font-medium transition-colors ${cleanPreviewTab === "removed"
                              ? "bg-[#D4A359] text-[#0D0E11]"
                              : "text-[#B5B0A6] hover:text-[#F4F1EA]"
                              }`}
                          >
                            Removed Rows ({cleanPreview.removed_rows?.length ?? 0})
                          </button>
                        </div>
                      </div>
                      <DataTable
                        rows={
                          cleanPreviewTab === "after"
                            ? cleanPreview.after_preview
                            : cleanPreviewTab === "before"
                              ? cleanPreview.before_preview
                              : cleanPreview.removed_rows ?? []
                        }
                        columns={
                          cleanPreviewTab === "after"
                            ? cleanPreview.columns_after
                            : cleanPreviewTab === "before"
                              ? cleanPreview.columns_before
                              : Array.from(
                                new Set(
                                  (cleanPreview.removed_rows ?? []).flatMap(
                                    (row) => Object.keys(row)
                                  )
                                )
                              )
                        }
                        pageSize={8}
                        compact
                        emptyMessage="No rows were removed with the selected cleaning options."
                      />
                    </div>
                  </>
                ) : null}
              </div>

              <div className="flex items-center justify-end gap-2 border-t border-[#F4F1EA]/10 px-5 py-3">
                <button
                  type="button"
                  disabled={cleanApplying}
                  onClick={() => setCleanModalOpen(false)}
                  className="h-8 rounded-[6px] border border-[#F4F1EA]/12 bg-[#14161A] px-3 text-[12px] font-medium text-[#B5B0A6] transition-colors hover:bg-[#1C1F25] hover:text-[#F4F1EA] disabled:opacity-50"
                >
                  Cancel
                </button>
                <button
                  type="button"
                  disabled={
                    cleanPreviewLoading ||
                    cleanApplying ||
                    !cleanPreview ||
                    (cleanPreview.has_changes === false &&
                      cleanPreview.transformations.length === 0)
                  }
                  onClick={handleApplyCleaning}
                  className="inline-flex h-8 items-center gap-1.5 rounded-[6px] bg-[#D4A359] px-3.5 text-[12px] font-semibold text-[#0D0E11] transition-colors hover:bg-[#DFB574] disabled:opacity-50"
                >
                  <Check className="h-3.5 w-3.5" strokeWidth={2} />
                  {cleanApplying ? "Applying..." : "Apply Cleaning"}
                </button>
              </div>
            </motion.div>
          </motion.div>
        )}
      </AnimatePresence>

      <AnimatePresence>
        {cleanToast && (
          <motion.div
            initial={{ opacity: 0, y: 12 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: 12 }}
            className="fixed bottom-5 right-5 z-50 flex items-center gap-2.5 rounded-[8px] border border-[#4CA87A]/40 bg-[#14161A] px-4 py-2.5 text-[12px] font-medium text-[#F4F1EA] shadow-xl"
            role="status"
          >
            <Check className="h-4 w-4 text-[#4CA87A]" strokeWidth={2} />
            <span>{cleanToast}</span>
            {cleanToastTable && (
              <button
                type="button"
                disabled={downloadingDataset}
                onClick={() => handleDownloadDataset(cleanToastTable)}
                className="inline-flex items-center gap-1 rounded-[5px] border border-[#4CA87A]/40 bg-[#4CA87A]/15 px-2 py-1 text-[11px] font-semibold text-[#8DE0B4] hover:bg-[#4CA87A]/25 disabled:opacity-50"
              >
                <Download className="h-3 w-3" strokeWidth={1.75} />
                {downloadingDataset ? "Downloading..." : "Download CSV"}
              </button>
            )}
            <button
              type="button"
              onClick={() => {
                setCleanToast(null);
                setCleanToastTable(null);
              }}
              aria-label="Dismiss notification"
              className="ml-1 text-[#B5B0A6] hover:text-[#F4F1EA]"
            >
              <X className="h-3.5 w-3.5" strokeWidth={1.5} />
            </button>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
