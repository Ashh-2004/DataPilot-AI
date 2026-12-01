import React, { useCallback, useEffect, useMemo, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import {
  AlertTriangle,
  Check,
  Database,
  ExternalLink,
  FileSpreadsheet,
  GitBranch,
  KeyRound,
  Link2,
  MessageSquare,
  Plus,
  RefreshCw,
  Search,
  Trash2,
  Upload,
  X,
} from "lucide-react";
import { api, ApiError } from "../api/client";
import { useApp } from "../context/AppContext";
import {
  expandCollapseVariants,
  springNav,
  transitionFast,
} from "../lib/motion";
import type {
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

  const [report, setReport] = useState<DatasetReport | null>(null);
  const [reportLoading, setReportLoading] = useState(false);
  const [reportError, setReportError] = useState<string | null>(null);
  const [colFilter, setColFilter] = useState("");

  const [relationships, setRelationships] = useState<TableRelationship[]>([]);
  const [relLoading, setRelLoading] = useState(false);

  const [versions, setVersions] = useState<DatasetVersion[]>([]);
  const [fromVer, setFromVer] = useState<number | "">("");
  const [toVer, setToVer] = useState<number | "">("");
  const [comparison, setComparison] = useState<VersionComparison | null>(null);
  const [comparing, setComparing] = useState(false);

  const [appendJson, setAppendJson] = useState(
    '[\n  { "example_col": "value" }\n]'
  );
  const [appending, setAppending] = useState(false);
  const [appendMsg, setAppendMsg] = useState<string | null>(null);

  // Dataset deletion state
  const [deleteTarget, setDeleteTarget] = useState<string | null>(null);
  const [deletingDataset, setDeletingDataset] = useState(false);
  const [deleteError, setDeleteError] = useState<string | null>(null);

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
    <div className="space-y-6">
      <PageHeader
        title="Data Workspace"
        subtitle="Ingest datasets, inspect profiled schemas, manage cross-table relationships, and compare versions"
        actions={
          <>
            <button
              type="button"
              onClick={() => setUploadPanelOpen((v) => !v)}
              className="inline-flex h-9 items-center gap-2 rounded-[7px] bg-[#D4A359] px-3.5 text-[12px] font-semibold text-[#0D0E11] transition-colors hover:bg-[#D4A359]/90"
            >
              <Upload className="h-3.5 w-3.5" strokeWidth={1.5} />
              {uploadPanelOpen ? "Hide upload" : "Upload dataset"}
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
                className="inline-flex h-9 items-center gap-2 rounded-[7px] border border-[#F4F1EA]/12 bg-[#14161A] px-3.5 text-[12px] font-medium text-[#F4F1EA] transition-colors hover:bg-[#1C1F25]"
              >
                <MessageSquare className="h-3.5 w-3.5 text-[#B5B0A6]" strokeWidth={1.5} />
                Ask Data
              </button>
            )}
          </>
        }
      />

      {/* Upload & Preview Workflow */}
      <AnimatePresence initial={false}>
        {uploadPanelOpen && (
          <motion.section
            variants={expandCollapseVariants}
            initial="initial"
            animate="animate"
            exit="exit"
            className="dp-panel overflow-hidden rounded-[10px]"
          >
            <div className="p-5">
              <div className="mb-3 flex items-center justify-between">
                <div>
                  <h2 className="font-display text-[15px] font-semibold text-[#F4F1EA]">
                    Dataset ingestion and cleansing
                  </h2>
                  <p className="text-[12px] text-[#B5B0A6]">
                    Supports CSV, Excel (.xlsx/.xls), JSON, and Parquet. Preview cleaning diffs before committing or ingest directly.
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => setUploadPanelOpen(false)}
                  className="rounded-[6px] p-1 text-[#7C7870] transition-colors hover:text-[#F4F1EA]"
                >
                  <X className="h-4 w-4" strokeWidth={1.5} />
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
                <div className="mb-3 flex items-center justify-between rounded-[8px] border border-[#4CA87A]/25 bg-[#4CA87A]/10 px-3.5 py-2.5 text-[13px] text-[#4CA87A]">
                  <span>{jobMessage}</span>
                  <button
                    type="button"
                    onClick={() => setJobMessage(null)}
                    className="text-[#4CA87A]/75 hover:text-[#4CA87A]"
                  >
                    <X className="h-3.5 w-3.5" strokeWidth={1.5} />
                  </button>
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
                    className={`flex flex-col items-center justify-center rounded-[8px] border border-dashed px-6 py-8 text-center transition-colors lg:col-span-7 ${
                      dragActive
                        ? "border-[#D4A359] bg-[#D4A359]/10"
                        : "border-[#F4F1EA]/14 bg-[#0A0B0E]"
                    }`}
                  >
                    <FileSpreadsheet className="h-7 w-7 text-[#B5B0A6]" strokeWidth={1.5} />
                    <p className="mt-2.5 text-[13px] font-medium text-[#F4F1EA]">
                      Drag and drop dataset files here, or browse
                    </p>
                    <p className="mt-1 text-[11px] text-[#7C7870]">
                      CSV, XLSX, XLS, JSON, or Parquet
                    </p>
                    <label className="mt-4 inline-flex cursor-pointer items-center gap-2 rounded-[6px] border border-[#F4F1EA]/12 bg-[#14161A] px-3.5 py-1.5 text-[12px] font-medium text-[#F4F1EA] transition-colors hover:bg-[#1C1F25]">
                      <Upload className="h-3.5 w-3.5" strokeWidth={1.5} />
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
                            className="rounded-[6px] border border-[#F4F1EA]/12 bg-[#14161A] px-2.5 py-0.5 font-mono text-[11px] text-[#F4F1EA]"
                          >
                            {f.name} ({formatBytes(f.size)})
                          </span>
                        ))}
                      </div>
                    )}
                  </div>

                  <div className="flex flex-col justify-between space-y-3 rounded-[8px] border border-[#F4F1EA]/[0.08] bg-[#0A0B0E] p-4 lg:col-span-5">
                    <div className="space-y-3">
                      <div>
                        <label className="block text-[12px] font-medium text-[#B5B0A6]">
                          Table name override (optional)
                        </label>
                        <input
                          type="text"
                          value={tableNameOverride}
                          onChange={(e) => setTableNameOverride(e.target.value)}
                          placeholder="Auto-derived from filename"
                          className="mt-1 h-8 w-full rounded-[6px] border border-[#F4F1EA]/10 bg-[#14161A] px-2.5 text-[12px] text-[#F4F1EA] placeholder-[#7C7870] focus:border-[#D4A359] focus:outline-none"
                        />
                      </div>
                      <div>
                        <label className="block text-[12px] font-medium text-[#B5B0A6]">
                          Excel sheet name (optional)
                        </label>
                        <input
                          type="text"
                          value={sheetName}
                          onChange={(e) => setSheetName(e.target.value)}
                          placeholder="First sheet by default"
                          className="mt-1 h-8 w-full rounded-[6px] border border-[#F4F1EA]/10 bg-[#14161A] px-2.5 text-[12px] text-[#F4F1EA] placeholder-[#7C7870] focus:border-[#D4A359] focus:outline-none"
                        />
                      </div>
                    </div>

                    {activeJob && (
                      <div className="rounded-[6px] border border-[#D4A359]/30 bg-[#D4A359]/12 px-3 py-2 text-[12px] text-[#E8C991]">
                        Status: <span className="font-mono">{activeJob.status}</span>
                        {activeJob.stage ? ` · ${activeJob.stage}` : ""}
                      </div>
                    )}

                    <div className="flex flex-wrap gap-2 pt-2">
                      <button
                        type="button"
                        disabled={selectedFiles.length === 0 || uploading}
                        onClick={handlePreviewUpload}
                        className="flex-1 rounded-[7px] bg-[#D4A359] px-3 py-2 text-[12px] font-semibold text-[#0D0E11] transition-colors hover:bg-[#D4A359]/90 disabled:opacity-45"
                      >
                        {uploading ? "Processing" : "Preview and cleanse"}
                      </button>
                      <button
                        type="button"
                        disabled={selectedFiles.length === 0 || uploading}
                        onClick={handleDirectUpload}
                        className="rounded-[7px] border border-[#F4F1EA]/12 bg-[#14161A] px-3.5 py-2 text-[12px] font-medium text-[#F4F1EA] transition-colors hover:bg-[#1C1F25] disabled:opacity-45"
                      >
                        Direct ingest
                      </button>
                    </div>
                  </div>
                </div>
              ) : (
                <div className="space-y-4">
                  <div className="flex flex-wrap items-center justify-between gap-3 rounded-[8px] border border-[#D4A359]/30 bg-[#D4A359]/10 p-3.5">
                    <div>
                      <div className="text-[13px] font-semibold text-[#F4F1EA]">
                        Cleaning preview: {previewData.table_name}
                      </div>
                      <div className="mt-0.5 font-mono text-[11px] text-[#B5B0A6]">
                        Raw: {previewData.raw_shape[0]}×{previewData.raw_shape[1]} → Clean:{" "}
                        {previewData.clean_shape[0]}×{previewData.clean_shape[1]} · Format:{" "}
                        {previewData.ingestion.format}
                      </div>
                    </div>
                    <div className="flex items-center gap-2">
                      <button
                        type="button"
                        onClick={handleRejectPreview}
                        disabled={uploading}
                        className="rounded-[6px] border border-[#F4F1EA]/12 bg-[#14161A] px-3 py-1.5 text-[12px] font-medium text-[#B5B0A6] hover:text-[#F4F1EA]"
                      >
                        Reject
                      </button>
                      <button
                        type="button"
                        onClick={handleApprovePreview}
                        disabled={uploading}
                        className="inline-flex items-center gap-1.5 rounded-[6px] bg-[#4CA87A] px-3.5 py-1.5 text-[12px] font-semibold text-[#0D0E11] hover:bg-[#4CA87A]/90"
                      >
                        <Check className="h-3.5 w-3.5" strokeWidth={1.5} />
                        {uploading ? "Ingesting" : "Approve and commit"}
                      </button>
                    </div>
                  </div>

                  {previewData.warnings.length > 0 && (
                    <div className="rounded-[8px] border border-[#D49A45]/25 bg-[#D49A45]/10 p-3 text-[12px] text-[#D49A45]">
                      {previewData.warnings.map((w, i) => (
                        <div key={i} className="flex items-center gap-2">
                          <AlertTriangle className="h-3.5 w-3.5 shrink-0" strokeWidth={1.5} />
                          <span>{w}</span>
                        </div>
                      ))}
                    </div>
                  )}

                  <div>
                    <div className="mb-2 text-[12px] font-medium text-[#B5B0A6]">
                      Cleaned sample preview
                    </div>
                    <DataTable
                      rows={previewData.clean_sample}
                      pageSize={5}
                      compact
                    />
                  </div>
                </div>
              )}
            </div>
          </motion.section>
        )}
      </AnimatePresence>

      {/* Main Split: Dataset Library (4 cols) + Dataset Explorer (8 cols) */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        <div className="dp-panel flex flex-col rounded-[10px] p-4 lg:col-span-4">
          <div className="mb-3 flex items-center justify-between">
            <h2 className="font-display text-[14px] font-semibold text-[#F4F1EA]">
              Dataset library ({datasets.length})
            </h2>
            <select
              aria-label="Sort datasets"
              value={sortBy}
              onChange={(e) =>
                setSortBy(e.target.value as "name" | "rows" | "quality")
              }
              className="h-7 rounded-[6px] border border-[#F4F1EA]/10 bg-[#0A0B0E] px-2 text-[11px] text-[#B5B0A6] focus:outline-none"
            >
              <option value="name">Sort: Name</option>
              <option value="rows">Sort: Rows</option>
              <option value="quality">Sort: Quality</option>
            </select>
          </div>

          <div className="relative mb-3">
            <Search
              className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[#7C7870]"
              strokeWidth={1.5}
            />
            <input
              type="text"
              value={searchTerm}
              onChange={(e) => setSearchTerm(e.target.value)}
              placeholder="Filter tables or domains"
              className="h-8 w-full rounded-[6px] border border-[#F4F1EA]/10 bg-[#0A0B0E] pl-8 pr-3 text-[12px] text-[#F4F1EA] placeholder-[#7C7870] focus:border-[#D4A359] focus:outline-none"
            />
          </div>

          {datasetsLoading ? (
            <LoadingSkeleton rows={5} />
          ) : filteredDatasets.length === 0 ? (
            <div className="dp-sunken rounded-[8px] px-4 py-8 text-center text-[12px] text-[#7C7870]">
              No matching datasets found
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
                    className={`w-full rounded-[8px] border p-3 text-left transition-colors ${
                      active
                        ? "border-[#D4A359]/45 bg-[#1C1F25]"
                        : "border-[#F4F1EA]/[0.06] bg-[#0A0B0E] hover:border-[#F4F1EA]/16 hover:bg-[#14161A]"
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="truncate font-mono text-[13px] font-medium text-[#F4F1EA]">
                        {ds.table_name}
                      </span>
                      <span className="font-mono text-[11px] text-[#7C7870]">
                        v{ds.version}
                      </span>
                    </div>
                    <div className="mt-1 flex items-center justify-between text-[11px] text-[#B5B0A6]">
                      <span className="tabular-nums font-mono">
                        {ds.rows_clean.toLocaleString()} rows
                      </span>
                      <span>
                        {ds.domain || "general"} ·{" "}
                        <span className="tabular-nums font-mono text-[#4CA87A]">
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

        <div className="dp-panel rounded-[10px] p-5 lg:col-span-8">
          {!selectedDataset ? (
            <EmptyState
              icon={<Database className="h-5 w-5" strokeWidth={1.5} />}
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

              <div className="flex flex-wrap items-start justify-between gap-3 border-b border-[#F4F1EA]/[0.08] pb-4">
                <div>
                  <div className="flex flex-wrap items-center gap-2">
                    <h2 className="font-mono text-[18px] font-semibold text-[#F4F1EA]">
                      {selectedDataset}
                    </h2>
                    {report && (
                      <>
                        <StatusBadge tone="neutral">
                          v{report.version}
                        </StatusBadge>
                        {report.domain?.domain && (
                          <StatusBadge tone="neutral">
                            {report.domain.domain}
                          </StatusBadge>
                        )}
                      </>
                    )}
                  </div>
                  {report && (
                    <div className="mt-1.5 flex flex-wrap items-center gap-4 text-[12px] text-[#B5B0A6]">
                      <span className="tabular-nums font-mono">
                        {report.rows_clean.toLocaleString()} clean rows (
                        {report.rows_raw.toLocaleString()} raw)
                      </span>
                      <span className="tabular-nums font-mono">
                        {report.columns_count} columns
                      </span>
                      {report.ingestion?.format && (
                        <span className="uppercase">
                          {report.ingestion.format} ·{" "}
                          {formatBytes(report.ingestion.file_size_bytes)}
                        </span>
                      )}
                      {report.quality?.clean_score != null && (
                        <span className="tabular-nums font-mono text-[#4CA87A]">
                          Quality {Math.round(report.quality.clean_score)}%
                        </span>
                      )}
                    </div>
                  )}
                </div>

                <div className="flex items-center gap-2">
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

              <div className="flex flex-wrap gap-1 border-b border-[#F4F1EA]/[0.08] pb-2">
                {(
                  [
                    { id: "schema", label: "Schema & profile" },
                    { id: "report", label: "Executive report" },
                    {
                      id: "relationships",
                      label: `Relationships (${datasetRelationships.length})`,
                    },
                    { id: "versions", label: `Versions (${versions.length})` },
                    { id: "append", label: "Append records" },
                  ] as const
                ).map((tab) => {
                  const isActive = activeTab === tab.id;
                  return (
                    <button
                      key={tab.id}
                      type="button"
                      onClick={() => setActiveTab(tab.id)}
                      className={`relative rounded-[6px] px-3 py-1.5 text-[12px] font-medium transition-colors ${
                        isActive
                          ? "text-[#F4F1EA]"
                          : "text-[#7C7870] hover:text-[#F4F1EA]"
                      }`}
                    >
                      {isActive && (
                        <motion.span
                          layoutId="data-tab-indicator"
                          transition={springNav}
                          className="absolute inset-0 rounded-[6px] bg-[#1C1F25]"
                        />
                      )}
                      <span className="relative z-10">{tab.label}</span>
                    </button>
                  );
                })}
              </div>

              {reportLoading ? (
                <LoadingSkeleton rows={6} />
              ) : (
                <AnimatePresence mode="wait">
                  <motion.div
                    key={activeTab}
                    initial={{ opacity: 0, y: 4 }}
                    animate={{ opacity: 1, y: 0 }}
                    exit={{ opacity: 0, y: -4 }}
                    transition={transitionFast}
                  >
                    {activeTab === "schema" && (
                      <div className="space-y-3">
                        <div className="flex items-center justify-between gap-2">
                          <input
                            type="text"
                            value={colFilter}
                            onChange={(e) => setColFilter(e.target.value)}
                            placeholder="Filter columns by name or type"
                            className="h-8 w-full max-w-xs rounded-[6px] border border-[#F4F1EA]/10 bg-[#0A0B0E] px-3 text-[12px] text-[#F4F1EA] placeholder-[#7C7870] focus:border-[#D4A359] focus:outline-none"
                          />
                          <span className="font-mono text-[11px] text-[#7C7870]">
                            {filteredColumns.length} columns
                          </span>
                        </div>

                        {filteredColumns.length === 0 ? (
                          <div className="dp-sunken rounded-[8px] p-6 text-center text-[13px] text-[#7C7870]">
                            No column profile metadata available
                          </div>
                        ) : (
                          <div className="overflow-x-auto rounded-[8px] border border-[#F4F1EA]/[0.08] bg-[#0A0B0E]">
                            <table className="w-full border-collapse text-left text-[12px]">
                              <thead>
                                <tr className="border-b border-[#F4F1EA]/[0.08] bg-[#14161A] text-[12px] font-medium text-[#B5B0A6]">
                                  <th className="px-3 py-2">Column</th>
                                  <th className="px-3 py-2">Type</th>
                                  <th className="px-3 py-2 text-right">Nulls</th>
                                  <th className="px-3 py-2 text-right">Distinct</th>
                                  <th className="px-3 py-2 text-right">Min / Max</th>
                                  <th className="px-3 py-2">Sample values</th>
                                </tr>
                              </thead>
                              <tbody className="divide-y divide-[#F4F1EA]/[0.05]">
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
                                      className="transition-colors hover:bg-[#14161A]"
                                    >
                                      <td className="px-3 py-2 font-mono font-medium text-[#F4F1EA]">
                                        <div className="flex items-center gap-1.5">
                                          {(isLinked ||
                                            col.is_primary_key_candidate ||
                                            col.is_foreign_key_candidate) && (
                                            <span
                                              title={
                                                col.is_primary_key_candidate
                                                  ? "Primary key candidate"
                                                  : "Linked / Foreign key"
                                              }
                                            >
                                              <KeyRound
                                                className="h-3 w-3 text-[#D4A359]"
                                                strokeWidth={1.5}
                                              />
                                            </span>
                                          )}
                                          <span>{col.name}</span>
                                          {col.is_primary_key_candidate && (
                                            <span className="rounded bg-[#D4A359]/15 px-1 py-0.5 text-[9px] font-semibold text-[#E8C991]">
                                              PK
                                            </span>
                                          )}
                                          {col.is_foreign_key_candidate && (
                                            <span className="rounded border border-[#F4F1EA]/15 bg-[#14161A] px-1 py-0.5 text-[9px] font-semibold text-[#B5B0A6]">
                                              FK
                                            </span>
                                          )}
                                          {col.is_kpi_candidate && (
                                            <span className="rounded bg-[#4CA87A]/12 px-1 py-0.5 text-[9px] font-semibold text-[#4CA87A]">
                                              KPI
                                            </span>
                                          )}
                                        </div>
                                      </td>
                                      <td className="px-3 py-2">
                                        <span className="rounded bg-[#14161A] px-1.5 py-0.5 font-mono text-[11px] text-[#B5B0A6]">
                                          {col.type ||
                                            col.logical_type ||
                                            col.dtype ||
                                            "unknown"}
                                        </span>
                                      </td>
                                      <td className="tabular-nums px-3 py-2 text-right font-mono text-[#B5B0A6]">
                                        {col.null_count != null
                                          ? `${col.null_count} (${(col.null_pct ?? 0).toFixed(1)}%)`
                                          : col.null_pct != null
                                          ? `${col.null_pct.toFixed(1)}%`
                                          : "—"}
                                      </td>
                                      <td className="tabular-nums px-3 py-2 text-right font-mono text-[#B5B0A6]">
                                        {(col.distinct_count ?? col.unique_count) != null
                                          ? (col.distinct_count ?? col.unique_count)!.toLocaleString()
                                          : "—"}
                                      </td>
                                      <td className="tabular-nums px-3 py-2 text-right font-mono text-[11px] text-[#7C7870]">
                                        {col.min != null || col.max != null
                                          ? `${col.min ?? "—"} .. ${col.max ?? "—"}`
                                          : "—"}
                                      </td>
                                      <td className="max-w-[220px] truncate px-3 py-2 text-[11px] text-[#7C7870]">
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

                    {activeTab === "report" && report && (
                      <div className="space-y-4">
                        {report.executive_summary && (
                          <div className="dp-sunken rounded-[8px] p-4">
                            <div className="text-[12px] font-medium text-[#B5B0A6]">
                              Executive summary
                            </div>
                            <p className="mt-1.5 text-[13px] leading-relaxed text-[#F4F1EA]">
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
                                <div className="text-[11px] text-[#7C7870]">
                                  {m.name}
                                </div>
                                <div className="mt-1 tabular-nums font-mono text-[16px] font-semibold text-[#F4F1EA]">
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
                              <div className="text-[12px] font-medium text-[#F4F1EA]">
                                Recommendations
                              </div>
                              <ul className="mt-2 list-disc space-y-1 pl-4 text-[12px] text-[#B5B0A6]">
                                {report.recommendations.map((rec, i) => (
                                  <li key={i}>{rec}</li>
                                ))}
                              </ul>
                            </div>
                          )}
                      </div>
                    )}

                    {activeTab === "relationships" && (
                      <div className="space-y-3">
                        <div className="flex items-center justify-between">
                          <span className="text-[12px] text-[#B5B0A6]">
                            Detected and confirmed join keys synced with Neo4j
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
                            className="inline-flex items-center gap-1.5 rounded-[6px] border border-[#F4F1EA]/12 bg-[#0A0B0E] px-3 py-1.5 text-[12px] font-medium text-[#F4F1EA] transition-colors hover:bg-[#1C1F25]"
                          >
                            <RefreshCw
                              className={`h-3.5 w-3.5 ${
                                relLoading ? "animate-spin" : ""
                              }`}
                              strokeWidth={1.5}
                            />
                            Detect relationships
                          </button>
                        </div>

                        {datasetRelationships.length === 0 ? (
                          <div className="dp-sunken rounded-[8px] p-6 text-center text-[12px] text-[#7C7870]">
                            No relationships found for {selectedDataset}
                          </div>
                        ) : (
                          <div className="space-y-2">
                            {datasetRelationships.map((rel) => (
                              <div
                                key={rel.id}
                                className="flex flex-wrap items-center justify-between gap-2 rounded-[8px] border border-[#F4F1EA]/[0.06] bg-[#0A0B0E] p-3"
                              >
                                <div className="flex items-center gap-2 font-mono text-[12px]">
                                  <Link2 className="h-3.5 w-3.5 text-[#7C7870]" strokeWidth={1.5} />
                                  <span className="text-[#F4F1EA]">
                                    {rel.from_table}.{rel.from_column}
                                  </span>
                                  <span className="text-[#7C7870]">→</span>
                                  <span className="text-[#F4F1EA]">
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
                                      className="rounded-[6px] border border-[#4CA87A]/25 bg-[#4CA87A]/10 px-2 py-1 text-[11px] font-medium text-[#4CA87A] hover:bg-[#4CA87A]/20"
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
                                      className="rounded-[6px] border border-[#D49A45]/25 bg-[#D49A45]/10 px-2 py-1 text-[11px] font-medium text-[#D49A45] hover:bg-[#D49A45]/20"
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
                                    className="rounded p-1 text-[#7C7870] hover:text-[#D96B6B]"
                                  >
                                    <Trash2 className="h-3.5 w-3.5" strokeWidth={1.5} />
                                  </button>
                                </div>
                              </div>
                            ))}
                          </div>
                        )}
                      </div>
                    )}

                    {activeTab === "versions" && (
                      <div className="space-y-4">
                        {versions.length === 0 ? (
                          <div className="dp-sunken rounded-[8px] p-6 text-center text-[12px] text-[#7C7870]">
                            Only a single version exists or version history is empty
                          </div>
                        ) : (
                          <>
                            <div className="flex flex-wrap items-center gap-2">
                              <GitBranch className="h-4 w-4 text-[#7C7870]" strokeWidth={1.5} />
                              <select
                                value={fromVer}
                                onChange={(e) =>
                                  setFromVer(Number(e.target.value))
                                }
                                className="h-8 rounded-[6px] border border-[#F4F1EA]/10 bg-[#0A0B0E] px-2 text-[12px] text-[#F4F1EA]"
                              >
                                {versions.map((v) => (
                                  <option key={v.version} value={v.version}>
                                    v{v.version} ({v.rows_clean} rows)
                                  </option>
                                ))}
                              </select>
                              <span className="text-[12px] text-[#7C7870]">→</span>
                              <select
                                value={toVer}
                                onChange={(e) => setToVer(Number(e.target.value))}
                                className="h-8 rounded-[6px] border border-[#F4F1EA]/10 bg-[#0A0B0E] px-2 text-[12px] text-[#F4F1EA]"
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
                                className="h-8 rounded-[6px] bg-[#D4A359] px-3 text-[12px] font-semibold text-[#0D0E11] hover:bg-[#DFB574] disabled:opacity-50"
                              >
                                {comparing ? "Comparing" : "Compare versions"}
                              </button>
                            </div>

                            {comparison && (
                              <div className="dp-sunken space-y-3 rounded-[8px] p-4 text-[12px]">
                                <div className="flex flex-wrap gap-4">
                                  <span>
                                    Row delta:{" "}
                                    <strong className="font-mono text-[#F4F1EA]">
                                      {comparison.quality_comparison.row_delta >= 0
                                        ? "+"
                                        : ""}
                                      {comparison.quality_comparison.row_delta}
                                    </strong>
                                  </span>
                                  <span>
                                    Quality delta:{" "}
                                    <strong className="font-mono text-[#F4F1EA]">
                                      {comparison.quality_comparison.score_delta.toFixed(
                                        1
                                      )}
                                      %
                                    </strong>
                                  </span>
                                </div>
                                {comparison.added_columns.length > 0 && (
                                  <div className="text-[#4CA87A]">
                                    + Added columns:{" "}
                                    {comparison.added_columns.join(", ")}
                                  </div>
                                )}
                                {comparison.removed_columns.length > 0 && (
                                  <div className="text-[#D96B6B]">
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

                    {activeTab === "append" && (
                      <form onSubmit={handleAppendRecords} className="space-y-3">
                        <p className="text-[12px] text-[#B5B0A6]">
                          Append a JSON array of records directly to{" "}
                          <code className="font-mono text-[#F4F1EA]">
                            {selectedDataset}
                          </code>{" "}
                          and trigger dataset change events.
                        </p>
                        <textarea
                          rows={6}
                          value={appendJson}
                          onChange={(e) => setAppendJson(e.target.value)}
                          className="w-full rounded-[8px] border border-[#F4F1EA]/10 bg-[#0A0B0E] p-3 font-mono text-[12px] text-[#F4F1EA] focus:border-[#D4A359] focus:outline-none"
                        />
                        {appendMsg && (
                          <div className="text-[12px] text-[#4CA87A]">
                            {appendMsg}
                          </div>
                        )}
                        <button
                          type="submit"
                          disabled={appending}
                          className="inline-flex items-center gap-1.5 rounded-[7px] bg-[#D4A359] px-3.5 py-2 text-[12px] font-semibold text-[#0D0E11] hover:bg-[#DFB574] disabled:opacity-50"
                        >
                          <Plus className="h-3.5 w-3.5" strokeWidth={1.5} />
                          {appending ? "Appending" : "Append records"}
                        </button>
                      </form>
                    )}
                  </motion.div>
                </AnimatePresence>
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
    </div>
  );
}
