import React, { useEffect, useRef, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { AlertCircle, AlertTriangle, KeyRound, RefreshCw, Trash2, X } from "lucide-react";
import {
  modalBackdropVariants,
  modalContentVariants,
} from "../../lib/motion";

export function LoadingSkeleton({
  rows = 4,
  className = "",
}: {
  rows?: number;
  className?: string;
}) {
  return (
    <div
      className={`animate-pulse space-y-2.5 ${className}`}
      aria-busy="true"
      aria-label="Loading content"
    >
      {Array.from({ length: rows }).map((_, i) => (
        <div
          key={i}
          className="h-7 rounded-[6px] bg-[#F4F1EA]/[0.05]"
          style={{ width: i === rows - 1 ? "72%" : "100%" }}
        />
      ))}
    </div>
  );
}

export function StatusBadge({
  tone = "neutral",
  children,
  dot = false,
}: {
  tone?: "neutral" | "primary" | "success" | "warning" | "danger" | "info";
  children: React.ReactNode;
  dot?: boolean;
}) {
  const styles: Record<string, string> = {
    neutral:
      "border-[#F4F1EA]/10 bg-[#F4F1EA]/[0.04] text-[#B5B0A6]",
    primary:
      "border-[#D4A359]/30 bg-[#D4A359]/12 text-[#DFB574]",
    success:
      "border-[#4CA87A]/30 bg-[#4CA87A]/12 text-[#6BC496]",
    warning:
      "border-[#D49A45]/30 bg-[#D49A45]/12 text-[#E4B363]",
    danger:
      "border-[#D96B6B]/30 bg-[#D96B6B]/12 text-[#EB8F8F]",
    info:
      "border-[#F4F1EA]/14 bg-[#1C1F25] text-[#F4F1EA]",
  };

  const dotColors: Record<string, string> = {
    neutral: "bg-[#7C7870]",
    primary: "bg-[#D4A359]",
    success: "bg-[#4CA87A]",
    warning: "bg-[#D49A45]",
    danger: "bg-[#D96B6B]",
    info: "bg-[#D4A359]",
  };

  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-[6px] border px-2 py-0.5 text-[11px] font-medium ${styles[tone]}`}
    >
      {dot && (
        <span
          aria-hidden="true"
          className={`h-1.5 w-1.5 rounded-full ${dotColors[tone]}`}
        />
      )}
      {children}
    </span>
  );
}

export function PageHeader({
  title,
  subtitle,
  actions,
}: {
  title: string;
  subtitle?: string;
  actions?: React.ReactNode;
}) {
  return (
    <div className="flex flex-col gap-3 border-b border-[#F4F1EA]/[0.08] pb-4 sm:flex-row sm:items-end sm:justify-between">
      <div className="min-w-0">
        <h1 className="font-display text-[24px] font-semibold tracking-tight text-[#F4F1EA]">
          {title}
        </h1>
        {subtitle && (
          <p className="mt-1 text-[13px] text-[#B5B0A6]">{subtitle}</p>
        )}
      </div>
      {actions && (
        <div className="flex shrink-0 flex-wrap items-center gap-2">
          {actions}
        </div>
      )}
    </div>
  );
}

export function EmptyState({
  icon,
  title,
  description,
  action,
}: {
  icon?: React.ReactNode;
  title: string;
  description: string;
  action?: React.ReactNode;
}) {
  return (
    <div className="flex flex-col items-center justify-center rounded-[10px] border border-dashed border-[#F4F1EA]/12 bg-[#14161A]/60 px-6 py-12 text-center">
      {icon && (
        <div className="mb-3.5 flex h-10 w-10 items-center justify-center rounded-[8px] border border-[#F4F1EA]/10 bg-[#0A0B0E] text-[#B5B0A6]">
          {icon}
        </div>
      )}
      <h3 className="font-display text-[15px] font-semibold text-[#F4F1EA]">
        {title}
      </h3>
      <p className="mt-1.5 max-w-md text-[13px] text-[#B5B0A6]">
        {description}
      </p>
      {action && <div className="mt-5">{action}</div>}
    </div>
  );
}

export function ErrorBanner({
  message,
  onRetry,
  onDismiss,
}: {
  message: string;
  onRetry?: () => void;
  onDismiss?: () => void;
}) {
  return (
    <div
      role="alert"
      className="flex items-start justify-between gap-3 rounded-[8px] border border-[#D96B6B]/30 bg-[#D96B6B]/[0.09] px-3.5 py-2.5 text-[13px] text-[#F1A3A3]"
    >
      <div className="flex items-start gap-2.5">
        <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-[#D96B6B]" strokeWidth={1.5} />
        <span className="break-words">{message}</span>
      </div>
      <div className="flex shrink-0 items-center gap-1.5">
        {onRetry && (
          <button
            type="button"
            onClick={onRetry}
            className="inline-flex items-center gap-1 rounded-[6px] border border-[#D96B6B]/30 bg-[#14161A] px-2.5 py-1 text-[12px] font-medium text-[#F1A3A3] transition-colors hover:bg-[#1C1F25]"
          >
            <RefreshCw className="h-3 w-3" strokeWidth={1.5} />
            Retry
          </button>
        )}
        {onDismiss && (
          <button
            type="button"
            onClick={onDismiss}
            aria-label="Dismiss error"
            className="rounded-[6px] p-1 text-[#F1A3A3]/75 transition-colors hover:bg-[#D96B6B]/15 hover:text-[#F1A3A3]"
          >
            <X className="h-3.5 w-3.5" strokeWidth={1.5} />
          </button>
        )}
      </div>
    </div>
  );
}

export function KeySettingsModal({
  open,
  onClose,
  apiKey,
  adminKey,
  onSave,
}: {
  open: boolean;
  onClose: () => void;
  apiKey: string;
  adminKey: string;
  onSave: (apiKey: string, adminKey: string) => void;
}) {
  const [draftApi, setDraftApi] = useState(apiKey);
  const [draftAdmin, setDraftAdmin] = useState(adminKey);
  const wasOpenRef = useRef(false);
  const onCloseRef = useRef(onClose);
  onCloseRef.current = onClose;

  useEffect(() => {
    if (open && !wasOpenRef.current) {
      setDraftApi(apiKey);
      setDraftAdmin(adminKey);
    }
    wasOpenRef.current = open;
  }, [open, apiKey, adminKey]);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") onCloseRef.current();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open]);

  return (
    <AnimatePresence>
      {open && (
        <motion.div
          variants={modalBackdropVariants}
          initial="initial"
          animate="animate"
          exit="exit"
          className="fixed inset-0 z-50 flex items-center justify-center bg-[#0D0E11]/80 p-4 backdrop-blur-sm"
          role="dialog"
          aria-modal="true"
          aria-labelledby="settings-modal-title"
          onClick={onClose}
        >
          <motion.div
            variants={modalContentVariants}
            initial="initial"
            animate="animate"
            exit="exit"
            onClick={(e) => e.stopPropagation()}
            className="dp-glass w-full max-w-md rounded-[12px]"
          >
            <div className="flex items-center justify-between border-b border-[#F4F1EA]/10 px-4 py-3.5">
              <div className="flex items-center gap-2">
                <KeyRound className="h-4 w-4 text-[#D4A359]" strokeWidth={1.5} />
                <h2
                  id="settings-modal-title"
                  className="font-display text-[15px] font-semibold text-[#F4F1EA]"
                >
                  API Authentication
                </h2>
              </div>
              <button
                type="button"
                onClick={onClose}
                aria-label="Close settings"
                className="rounded-[6px] p-1 text-[#B5B0A6] transition-colors hover:bg-[#F4F1EA]/10 hover:text-[#F4F1EA]"
              >
                <X className="h-4 w-4" strokeWidth={1.5} />
              </button>
            </div>

            <form
              onSubmit={(e) => {
                e.preventDefault();
                onSave(draftApi, draftAdmin);
                onClose();
              }}
              className="space-y-4 p-4"
            >
              <p className="text-[13px] text-[#B5B0A6]">
                Leave blank when running locally without{" "}
                <code className="rounded bg-[#0A0B0E] px-1.5 py-0.5 text-[12px] text-[#F4F1EA]">
                  DATAPILOT_API_KEY
                </code>
                . Keys are stored in browser localStorage and sent via{" "}
                <code className="rounded bg-[#0A0B0E] px-1.5 py-0.5 text-[12px] text-[#F4F1EA]">
                  X-API-Key
                </code>
                .
              </p>

              <div>
                <label
                  htmlFor="datapilot-api-key"
                  className="block text-[12px] font-medium text-[#F4F1EA]"
                >
                  Standard API Key
                </label>
                <input
                  id="datapilot-api-key"
                  type="password"
                  value={draftApi}
                  onChange={(e) => setDraftApi(e.target.value)}
                  placeholder="Optional DATAPILOT_API_KEY"
                  className="mt-1.5 h-9 w-full rounded-[6px] border border-[#F4F1EA]/12 bg-[#0A0B0E] px-3 text-[13px] text-[#F4F1EA] placeholder-[#7C7870] focus:border-[#D4A359] focus:outline-none"
                />
              </div>

              <div>
                <label
                  htmlFor="datapilot-admin-key"
                  className="block text-[12px] font-medium text-[#F4F1EA]"
                >
                  Admin API Key (dataset &amp; history deletion)
                </label>
                <input
                  id="datapilot-admin-key"
                  type="password"
                  value={draftAdmin}
                  onChange={(e) => setDraftAdmin(e.target.value)}
                  placeholder="Optional DATAPILOT_ADMIN_KEY"
                  className="mt-1.5 h-9 w-full rounded-[6px] border border-[#F4F1EA]/12 bg-[#0A0B0E] px-3 text-[13px] text-[#F4F1EA] placeholder-[#7C7870] focus:border-[#D4A359] focus:outline-none"
                />
              </div>

              <div className="flex justify-end gap-2 border-t border-[#F4F1EA]/10 pt-3.5">
                <button
                  type="button"
                  onClick={onClose}
                  className="h-8 rounded-[6px] border border-[#F4F1EA]/12 bg-[#14161A] px-3 text-[12px] font-medium text-[#B5B0A6] transition-colors hover:bg-[#1C1F25] hover:text-[#F4F1EA]"
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  className="h-8 rounded-[6px] bg-[#D4A359] px-3.5 text-[12px] font-semibold text-[#0D0E11] transition-colors hover:bg-[#DFB574]"
                >
                  Save keys
                </button>
              </div>
            </form>
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}

export function ConfirmDeleteDatasetModal({
  datasetName,
  open,
  deleting,
  error,
  onCancel,
  onConfirm,
}: {
  datasetName: string;
  open: boolean;
  deleting: boolean;
  error: string | null;
  onCancel: () => void;
  onConfirm: () => void;
}) {
  const [confirmInput, setConfirmInput] = useState("");

  useEffect(() => {
    if (!open) {
      setConfirmInput("");
      return;
    }
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape" && !deleting) onCancel();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, deleting, onCancel]);

  const matches = confirmInput.trim() === datasetName;

  return (
    <AnimatePresence>
      {open && (
        <motion.div
          variants={modalBackdropVariants}
          initial="initial"
          animate="animate"
          exit="exit"
          className="fixed inset-0 z-50 flex items-center justify-center bg-[#0D0E11]/80 p-4 backdrop-blur-sm"
          role="dialog"
          aria-modal="true"
          aria-labelledby="delete-dataset-title"
          onClick={() => !deleting && onCancel()}
        >
          <motion.div
            variants={modalContentVariants}
            initial="initial"
            animate="animate"
            exit="exit"
            onClick={(e) => e.stopPropagation()}
            className="dp-glass w-full max-w-md rounded-[12px]"
          >
            <div className="flex items-center justify-between border-b border-[#F4F1EA]/10 px-4 py-3.5">
              <div className="flex items-center gap-2">
                <AlertTriangle className="h-4 w-4 text-[#D96B6B]" strokeWidth={1.5} />
                <h2
                  id="delete-dataset-title"
                  className="font-display text-[15px] font-semibold text-[#F4F1EA]"
                >
                  Delete dataset
                </h2>
              </div>
              <button
                type="button"
                disabled={deleting}
                onClick={onCancel}
                aria-label="Cancel deletion"
                className="rounded-[6px] p-1 text-[#B5B0A6] transition-colors hover:bg-[#F4F1EA]/10 hover:text-[#F4F1EA] disabled:opacity-40"
              >
                <X className="h-4 w-4" strokeWidth={1.5} />
              </button>
            </div>

            <form
              onSubmit={(e) => {
                e.preventDefault();
                if (matches && !deleting) onConfirm();
              }}
              className="space-y-4 p-4"
            >
              <div className="rounded-[8px] border border-[#D96B6B]/25 bg-[#D96B6B]/[0.08] p-3 text-[12.5px] text-[#F4F1EA]">
                You are about to permanently delete{" "}
                <span className="font-mono font-semibold text-[#F1A3A3]">
                  {datasetName}
                </span>
                .
                <ul className="mt-2 list-disc space-y-1 pl-4 text-[12px] text-[#B5B0A6]">
                  <li>DuckDB table, raw backup, and version snapshot tables</li>
                  <li>Cleaning reports, column mappings, and version comparisons</li>
                  <li>Cross-table relationships and Knowledge Graph nodes</li>
                </ul>
                <p className="mt-2 text-[11px] text-[#7C7870]">
                  Original uploaded files on disk are not removed.
                </p>
              </div>

              {error && <ErrorBanner message={error} onRetry={onConfirm} />}

              <div>
                <label
                  htmlFor="confirm-dataset-name"
                  className="block text-[12px] font-medium text-[#B5B0A6]"
                >
                  Type{" "}
                  <code className="rounded bg-[#0A0B0E] px-1.5 py-0.5 font-mono text-[#F4F1EA]">
                    {datasetName}
                  </code>{" "}
                  to confirm
                </label>
                <input
                  id="confirm-dataset-name"
                  type="text"
                  autoFocus
                  value={confirmInput}
                  onChange={(e) => setConfirmInput(e.target.value)}
                  placeholder={datasetName}
                  disabled={deleting}
                  className="mt-1.5 h-9 w-full rounded-[6px] border border-[#F4F1EA]/12 bg-[#0A0B0E] px-3 font-mono text-[13px] text-[#F4F1EA] placeholder-[#7C7870] focus:border-[#D96B6B] focus:outline-none disabled:opacity-50"
                />
              </div>

              <div className="flex justify-end gap-2 border-t border-[#F4F1EA]/10 pt-3.5">
                <button
                  type="button"
                  disabled={deleting}
                  onClick={onCancel}
                  className="h-8 rounded-[6px] border border-[#F4F1EA]/12 bg-[#14161A] px-3 text-[12px] font-medium text-[#B5B0A6] transition-colors hover:bg-[#1C1F25] hover:text-[#F4F1EA] disabled:opacity-40"
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  disabled={!matches || deleting}
                  className="inline-flex h-8 items-center gap-1.5 rounded-[6px] bg-[#D96B6B] px-3.5 text-[12px] font-semibold text-[#0D0E11] transition-colors hover:bg-[#E48181] disabled:opacity-40"
                >
                  <Trash2 className="h-3.5 w-3.5" strokeWidth={1.5} />
                  {deleting ? "Deleting..." : "Delete permanently"}
                </button>
              </div>
            </form>
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
