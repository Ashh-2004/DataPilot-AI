import React, { useEffect, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import {
  Activity,
  BarChart2,
  Bell,
  BrainCircuit,
  ChevronLeft,
  ChevronRight,
  Database,
  HeartPulse,
  KeyRound,
  LayoutDashboard,
  MessageSquare,
  MoreHorizontal,
  Network,
  RefreshCw,
  Search,
  X,
} from "lucide-react";
import { useApp } from "../../context/AppContext";
import {
  modalBackdropVariants,
  modalContentVariants,
  popoverVariants,
  springNav,
  transitionFast,
  transitionStandard,
} from "../../lib/motion";
import type { WorkspaceId } from "../../types/api";
import { DataPilotCore } from "../ui/DataPilotCore";
import { KeySettingsModal } from "../ui/StateViews";

interface NavItem {
  id: WorkspaceId;
  label: string;
  shortLabel: string;
  section: "core" | "explore" | "ops";
  icon: React.ComponentType<{ className?: string; strokeWidth?: number }>;
}

const NAV_ITEMS: NavItem[] = [
  { id: "overview", label: "Overview", shortLabel: "Overview", section: "core", icon: LayoutDashboard },
  { id: "data", label: "Data Workspace", shortLabel: "Data", section: "core", icon: Database },
  { id: "ask", label: "Ask Data", shortLabel: "Ask Data", section: "core", icon: MessageSquare },
  { id: "analysis", label: "Analysis", shortLabel: "Analysis", section: "explore", icon: BarChart2 },
  { id: "graph", label: "Knowledge Graph", shortLabel: "Graph", section: "explore", icon: Network },
  { id: "ml", label: "ML Intelligence", shortLabel: "ML", section: "explore", icon: BrainCircuit },
  { id: "monitoring", label: "Monitoring & Automation", shortLabel: "Monitor", section: "ops", icon: Activity },
  { id: "health", label: "System Health", shortLabel: "Health", section: "ops", icon: HeartPulse },
];

export function AppShell({ children }: { children: React.ReactNode }) {
  const {
    activeWorkspace,
    setActiveWorkspace,
    datasets,
    selectedDataset,
    setSelectedDataset,
    refreshDatasets,
    health,
    wsStatus,
    liveEvents,
    clearLiveEvents,
    settingsOpen,
    setSettingsOpen,
    apiKey,
    adminKey,
    updateAuthKeys,
    askQuestionInWorkspace,
  } = useApp();

  const [railExpanded, setRailExpanded] = useState(true);
  const [mobileMoreOpen, setMobileMoreOpen] = useState(false);
  const [activityOpen, setActivityOpen] = useState(false);
  const [searchOpen, setSearchOpen] = useState(false);
  const [searchQuery, setSearchQuery] = useState("");

  const activeNav = NAV_ITEMS.find((n) => n.id === activeWorkspace) ?? NAV_ITEMS[0];
  const activeDsObj = datasets.find((d) => d.table_name === selectedDataset);
  const isHealthy = health?.status === "healthy";

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setSearchOpen((v) => !v);
      } else if (e.key === "Escape") {
        setSearchOpen(false);
        setActivityOpen(false);
        setMobileMoreOpen(false);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  const filteredDatasets = datasets.filter(
    (d) =>
      d.table_name.toLowerCase().includes(searchQuery.toLowerCase()) ||
      (d.domain || "").toLowerCase().includes(searchQuery.toLowerCase())
  );

  const filteredNav = NAV_ITEMS.filter((n) =>
    n.label.toLowerCase().includes(searchQuery.toLowerCase())
  );

  return (
    <div className="flex h-dvh flex-col overflow-hidden bg-[#0D0E11] text-[#F4F1EA] sm:flex-row">
      {/* Persistent Desktop/Tablet Navigation Rail */}
      <motion.aside
        aria-label="Primary workspaces"
        animate={{ width: railExpanded ? 236 : 68 }}
        transition={transitionStandard}
        className="hidden h-full shrink-0 flex-col overflow-hidden border-r border-[#F4F1EA]/[0.08] bg-[#0A0B0E] sm:flex"
      >
        {/* Brand Header */}
        <div className="flex h-14 items-center justify-between border-b border-[#F4F1EA]/[0.08] px-3">
          <button
            type="button"
            onClick={() => setActiveWorkspace("overview")}
            className="flex min-w-0 items-center gap-2.5 text-left"
          >
            <DataPilotCore size="sm" state="idle" className="shrink-0" />
            <AnimatePresence initial={false}>
              {railExpanded && (
                <motion.div
                  initial={{ opacity: 0, x: -4 }}
                  animate={{ opacity: 1, x: 0 }}
                  exit={{ opacity: 0, x: -4 }}
                  transition={transitionFast}
                  className="min-w-0"
                >
                  <div className="truncate font-display text-[14px] font-semibold tracking-tight text-[#F4F1EA]">
                    DataPilot AI
                  </div>
                  <div className="truncate text-[11px] text-[#7C7870]">
                    Decision Intelligence
                  </div>
                </motion.div>
              )}
            </AnimatePresence>
          </button>

          <button
            type="button"
            onClick={() => setRailExpanded((v) => !v)}
            title={railExpanded ? "Collapse sidebar" : "Expand sidebar"}
            aria-label={railExpanded ? "Collapse sidebar" : "Expand sidebar"}
            className="hidden h-7 w-7 shrink-0 items-center justify-center rounded-[6px] text-[#7C7870] transition-colors hover:bg-[#14161A] hover:text-[#F4F1EA] sm:inline-flex"
          >
            {railExpanded ? (
              <ChevronLeft className="h-4 w-4" strokeWidth={1.5} />
            ) : (
              <ChevronRight className="h-4 w-4" strokeWidth={1.5} />
            )}
          </button>
        </div>

        {/* Navigation Sections */}
        <nav className="flex-1 space-y-5 overflow-y-auto px-2.5 py-4">
          {(
            [
              { key: "core", title: "Workspace" },
              { key: "explore", title: "Intelligence" },
              { key: "ops", title: "Operations" },
            ] as const
          ).map((group) => {
            const items = NAV_ITEMS.filter((i) => i.section === group.key);
            return (
              <div key={group.key}>
                {railExpanded && (
                  <div className="mb-1.5 px-2.5 text-[11px] font-medium text-[#7C7870]">
                    {group.title}
                  </div>
                )}
                <div className="space-y-1">
                  {items.map((item) => {
                    const Icon = item.icon;
                    const isActive = activeWorkspace === item.id;
                    return (
                      <button
                        key={item.id}
                        type="button"
                        onClick={() => setActiveWorkspace(item.id)}
                        title={item.label}
                        aria-current={isActive ? "page" : undefined}
                        className={`relative flex h-9 w-full items-center gap-2.5 rounded-[7px] px-2.5 text-left text-[13px] transition-colors duration-150 ${
                          railExpanded ? "justify-start" : "justify-center"
                        } ${
                          isActive
                            ? "font-medium text-[#F4F1EA]"
                            : "text-[#B5B0A6] hover:bg-[#14161A] hover:text-[#F4F1EA]"
                        }`}
                      >
                        {isActive && (
                          <motion.span
                            layoutId="nav-active-pill"
                            transition={springNav}
                            aria-hidden="true"
                            className="absolute inset-0 rounded-[7px] border border-[#F4F1EA]/[0.1] bg-[#14161A]"
                          />
                        )}
                        {isActive && (
                          <motion.span
                            layoutId="nav-active-bar"
                            transition={springNav}
                            aria-hidden="true"
                            className="absolute left-0 top-2 bottom-2 w-[2.5px] rounded-r-full bg-[#D4A359]"
                          />
                        )}
                        <Icon
                          className={`relative z-10 h-4 w-4 shrink-0 transition-colors ${
                            isActive ? "text-[#D4A359]" : "text-[#7C7870]"
                          }`}
                          strokeWidth={1.5}
                        />
                        {railExpanded && (
                          <span className="relative z-10 truncate">
                            {item.label}
                          </span>
                        )}
                      </button>
                    );
                  })}
                </div>
              </div>
            );
          })}
        </nav>

        {/* Bottom Workspace Summary */}
        <div className="border-t border-[#F4F1EA]/[0.08] p-3 text-[11px] text-[#B5B0A6]">
          {railExpanded ? (
            <div className="flex items-center justify-between rounded-[6px] bg-[#14161A] px-2.5 py-1.5">
              <span className="text-[#7C7870]">Loaded datasets</span>
              <span className="tabular-nums font-mono font-medium text-[#F4F1EA]">
                {datasets.length}
              </span>
            </div>
          ) : (
            <div
              className="flex items-center justify-center rounded-[6px] bg-[#14161A] py-1.5 font-mono text-[11px] font-medium text-[#F4F1EA]"
              title={`${datasets.length} datasets loaded`}
            >
              {datasets.length}
            </div>
          )}
        </div>
      </motion.aside>

      {/* Main Column */}
      <div className="flex min-h-0 min-w-0 flex-1 flex-col pb-14 sm:pb-0">
        {/* Global Header */}
        <header className="z-30 flex h-14 shrink-0 items-center justify-between gap-3 border-b border-[#F4F1EA]/[0.08] bg-[#0D0E11]/95 px-4 backdrop-blur-md lg:px-6">
          {/* Left: Breadcrumb + Dataset Context */}
          <div className="flex min-w-0 items-center gap-3">
            <div className="hidden items-center gap-1.5 text-[12px] md:flex">
              <span className="text-[#7C7870]">DataPilot</span>
              <span className="text-[#7C7870]">/</span>
              <span className="font-medium text-[#F4F1EA]">
                {activeNav.label}
              </span>
            </div>

            <span className="hidden h-4 w-px bg-[#F4F1EA]/10 md:block" />

            <div className="flex items-center gap-2">
              <label htmlFor="global-dataset-select" className="sr-only">
                Active dataset
              </label>
              <select
                id="global-dataset-select"
                value={selectedDataset}
                onChange={(e) => setSelectedDataset(e.target.value)}
                disabled={datasets.length === 0}
                className="h-8 max-w-[190px] rounded-[6px] border border-[#F4F1EA]/10 bg-[#14161A] px-2.5 text-[12px] font-medium text-[#F4F1EA] transition-colors focus:border-[#D4A359] focus:outline-none disabled:opacity-50 sm:max-w-[230px]"
              >
                {datasets.length === 0 ? (
                  <option value="">No datasets loaded</option>
                ) : (
                  datasets.map((d) => (
                    <option key={d.table_name} value={d.table_name}>
                      {d.table_name} (v{d.version})
                    </option>
                  ))
                )}
              </select>

              {activeDsObj && (
                <span className="hidden rounded-[6px] border border-[#F4F1EA]/[0.08] bg-[#14161A] px-2 py-0.5 font-mono text-[11px] tabular-nums text-[#B5B0A6] xl:inline-flex">
                  {activeDsObj.rows_clean.toLocaleString()} rows
                </span>
              )}

              <button
                type="button"
                onClick={() => refreshDatasets()}
                title="Refresh datasets"
                aria-label="Refresh datasets"
                className="inline-flex h-8 w-8 items-center justify-center rounded-[6px] border border-[#F4F1EA]/10 bg-[#14161A] text-[#B5B0A6] transition-colors hover:border-[#F4F1EA]/20 hover:text-[#F4F1EA]"
              >
                <RefreshCw className="h-3.5 w-3.5" strokeWidth={1.5} />
              </button>
            </div>
          </div>

          {/* Right: Search, Health, Live Activity, Auth */}
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => setSearchOpen(true)}
              className="hidden h-8 items-center gap-2 rounded-[6px] border border-[#F4F1EA]/10 bg-[#14161A] px-2.5 text-[12px] text-[#B5B0A6] transition-colors hover:border-[#F4F1EA]/20 hover:text-[#F4F1EA] sm:inline-flex"
            >
              <Search className="h-3.5 w-3.5 text-[#7C7870]" strokeWidth={1.5} />
              <span className="hidden lg:inline">Search</span>
              <kbd className="rounded-[4px] border border-[#F4F1EA]/10 bg-[#0A0B0E] px-1.5 py-0.5 font-mono text-[10px] text-[#7C7870]">
                ⌘K
              </kbd>
            </button>

            <button
              type="button"
              onClick={() => setActiveWorkspace("health")}
              title={`API Health: ${health?.status ?? "unknown"} · Stream: ${wsStatus}`}
              className="inline-flex h-8 items-center gap-2 rounded-[6px] border border-[#F4F1EA]/10 bg-[#14161A] px-2.5 text-[12px] text-[#B5B0A6] transition-colors hover:border-[#F4F1EA]/20 hover:text-[#F4F1EA]"
            >
              <span
                aria-hidden="true"
                className={`h-2 w-2 rounded-full ${
                  isHealthy ? "bg-[#4CA87A]" : "bg-[#D49A45]"
                }`}
              />
              <span className="hidden md:inline">
                {isHealthy ? "Healthy" : "Degraded"}
              </span>
              <span className="hidden text-[#F4F1EA]/20 lg:inline">·</span>
              <span className="hidden font-mono text-[11px] text-[#7C7870] lg:inline">
                {wsStatus === "connected" ? "Live" : wsStatus}
              </span>
            </button>

            <div className="relative">
              <button
                type="button"
                onClick={() => setActivityOpen((v) => !v)}
                aria-label="Live activity notifications"
                className="relative inline-flex h-8 w-8 items-center justify-center rounded-[6px] border border-[#F4F1EA]/10 bg-[#14161A] text-[#B5B0A6] transition-colors hover:border-[#F4F1EA]/20 hover:text-[#F4F1EA]"
              >
                <Bell className="h-3.5 w-3.5" strokeWidth={1.5} />
                {liveEvents.length > 0 && (
                  <span className="absolute right-1.5 top-1.5 h-1.5 w-1.5 rounded-full bg-[#D4A359]" />
                )}
              </button>

              <AnimatePresence>
                {activityOpen && (
                  <motion.div
                    variants={popoverVariants}
                    initial="initial"
                    animate="animate"
                    exit="exit"
                    className="dp-glass absolute right-0 top-10 z-40 w-80 rounded-[10px] p-3"
                  >
                    <div className="mb-2 flex items-center justify-between border-b border-[#F4F1EA]/10 pb-2">
                      <span className="text-[12px] font-semibold text-[#F4F1EA]">
                        Live event stream ({liveEvents.length})
                      </span>
                      <div className="flex items-center gap-2">
                        {liveEvents.length > 0 && (
                          <button
                            type="button"
                            onClick={clearLiveEvents}
                            className="text-[11px] text-[#B5B0A6] hover:text-[#F4F1EA]"
                          >
                            Clear
                          </button>
                        )}
                        <button
                          type="button"
                          onClick={() => setActivityOpen(false)}
                          className="text-[#7C7870] hover:text-[#F4F1EA]"
                        >
                          <X className="h-3.5 w-3.5" strokeWidth={1.5} />
                        </button>
                      </div>
                    </div>
                    {liveEvents.length === 0 ? (
                      <p className="py-4 text-center text-[12px] text-[#7C7870]">
                        No live events recorded
                      </p>
                    ) : (
                      <ul className="max-h-64 space-y-2 overflow-y-auto">
                        {liveEvents.slice(0, 10).map((ev) => (
                          <li
                            key={ev.event_id}
                            className="rounded-[6px] border border-[#F4F1EA]/[0.06] bg-[#0A0B0E] p-2 text-[12px]"
                          >
                            <div className="flex items-center justify-between gap-2">
                              <span className="font-medium text-[#F4F1EA]">
                                {ev.title}
                              </span>
                              <span className="font-mono text-[10px] text-[#7C7870]">
                                {ev.severity}
                              </span>
                            </div>
                            <p className="mt-0.5 line-clamp-2 text-[11px] text-[#B5B0A6]">
                              {ev.message}
                            </p>
                          </li>
                        ))}
                      </ul>
                    )}
                  </motion.div>
                )}
              </AnimatePresence>
            </div>

            <button
              type="button"
              onClick={() => setSettingsOpen(true)}
              aria-label="API key settings"
              title="API authentication settings"
              className="inline-flex h-8 items-center gap-1.5 rounded-[6px] border border-[#F4F1EA]/10 bg-[#14161A] px-2.5 text-[12px] font-medium text-[#B5B0A6] transition-colors hover:border-[#F4F1EA]/20 hover:text-[#F4F1EA]"
            >
              <KeyRound className="h-3.5 w-3.5" strokeWidth={1.5} />
              <span className="hidden sm:inline">Auth</span>
            </button>
          </div>
        </header>

        {/* Main Workspace Canvas */}
        <main
          className={`min-h-0 flex-1 ${
            activeWorkspace === "ask"
              ? "flex flex-col overflow-hidden px-3 py-3 sm:px-4 sm:py-4 lg:px-6"
              : "overflow-y-auto px-4 py-6 lg:px-8"
          }`}
        >
          <div
            className={`mx-auto w-full max-w-[1440px] ${
              activeWorkspace === "ask" ? "flex min-h-0 flex-1 flex-col" : ""
            }`}
          >
            {children}
          </div>
        </main>
      </div>

      {/* Mobile Bottom Navigation */}
      <nav
        aria-label="Mobile navigation"
        className="fixed bottom-0 left-0 right-0 z-40 flex h-14 items-center justify-around border-t border-[#F4F1EA]/10 bg-[#0A0B0E]/95 px-2 backdrop-blur-md sm:hidden"
      >
        {NAV_ITEMS.slice(0, 4).map((item) => {
          const Icon = item.icon;
          const isActive = activeWorkspace === item.id;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => {
                setActiveWorkspace(item.id);
                setMobileMoreOpen(false);
              }}
              className={`flex flex-1 flex-col items-center justify-center gap-0.5 py-1 text-[10px] ${
                isActive ? "font-semibold text-[#D4A359]" : "text-[#B5B0A6]"
              }`}
            >
              <Icon className="h-4 w-4" strokeWidth={1.5} />
              <span>{item.shortLabel}</span>
            </button>
          );
        })}
        <button
          type="button"
          onClick={() => setMobileMoreOpen((v) => !v)}
          className="flex flex-1 flex-col items-center justify-center gap-0.5 py-1 text-[10px] text-[#B5B0A6]"
        >
          <MoreHorizontal className="h-4 w-4" strokeWidth={1.5} />
          <span>More</span>
        </button>
      </nav>

      <AnimatePresence>
        {mobileMoreOpen && (
          <motion.div
            variants={popoverVariants}
            initial="initial"
            animate="animate"
            exit="exit"
            className="dp-glass fixed bottom-16 right-3 z-50 w-56 rounded-[10px] p-1.5 sm:hidden"
          >
            {NAV_ITEMS.slice(4).map((item) => {
              const Icon = item.icon;
              const isActive = activeWorkspace === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => {
                    setActiveWorkspace(item.id);
                    setMobileMoreOpen(false);
                  }}
                  className={`flex w-full items-center gap-2.5 rounded-[6px] px-3 py-2 text-left text-[13px] ${
                    isActive
                      ? "bg-[#1C1F25] font-medium text-[#F4F1EA]"
                      : "text-[#B5B0A6] hover:bg-[#14161A]"
                  }`}
                >
                  <Icon
                    className={`h-4 w-4 ${isActive ? "text-[#D4A359]" : "text-[#7C7870]"}`}
                    strokeWidth={1.5}
                  />
                  {item.label}
                </button>
              );
            })}
          </motion.div>
        )}
      </AnimatePresence>

      {/* Command Search Palette (⌘K) */}
      <AnimatePresence>
        {searchOpen && (
          <motion.div
            variants={modalBackdropVariants}
            initial="initial"
            animate="animate"
            exit="exit"
            className="fixed inset-0 z-50 flex items-start justify-center bg-[#0D0E11]/75 p-4 pt-20 backdrop-blur-sm"
            role="dialog"
            aria-modal="true"
            aria-label="Quick navigation and search"
            onClick={() => setSearchOpen(false)}
          >
            <motion.div
              variants={modalContentVariants}
              initial="initial"
              animate="animate"
              exit="exit"
              onClick={(e) => e.stopPropagation()}
              className="dp-glass w-full max-w-lg overflow-hidden rounded-[12px]"
            >
              <div className="flex items-center gap-2.5 border-b border-[#F4F1EA]/10 px-3.5 py-3">
                <Search className="h-4 w-4 text-[#7C7870]" strokeWidth={1.5} />
                <input
                  type="text"
                  autoFocus
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                  placeholder="Jump to workspace, dataset, or ask a question"
                  onKeyDown={(e) => {
                    if (e.key === "Enter" && searchQuery.trim()) {
                      askQuestionInWorkspace(searchQuery.trim());
                      setSearchOpen(false);
                      setSearchQuery("");
                    }
                  }}
                  className="w-full bg-transparent text-[13px] text-[#F4F1EA] placeholder-[#7C7870] focus:outline-none"
                />
                <button
                  type="button"
                  onClick={() => setSearchOpen(false)}
                  className="rounded p-1 text-[#7C7870] hover:text-[#F4F1EA]"
                >
                  <X className="h-4 w-4" strokeWidth={1.5} />
                </button>
              </div>

              <div className="max-h-80 overflow-y-auto p-2">
                {filteredNav.length > 0 && (
                  <div className="mb-2">
                    <div className="px-2 py-1 text-[11px] font-medium text-[#7C7870]">
                      Workspaces
                    </div>
                    {filteredNav.map((item) => {
                      const Icon = item.icon;
                      return (
                        <button
                          key={item.id}
                          type="button"
                          onClick={() => {
                            setActiveWorkspace(item.id);
                            setSearchOpen(false);
                            setSearchQuery("");
                          }}
                          className="flex w-full items-center gap-2.5 rounded-[6px] px-2.5 py-2 text-left text-[13px] text-[#F4F1EA] transition-colors hover:bg-[#1C1F25]"
                        >
                          <Icon className="h-4 w-4 text-[#B5B0A6]" strokeWidth={1.5} />
                          <span>{item.label}</span>
                        </button>
                      );
                    })}
                  </div>
                )}

                {filteredDatasets.length > 0 && (
                  <div>
                    <div className="px-2 py-1 text-[11px] font-medium text-[#7C7870]">
                      Datasets
                    </div>
                    {filteredDatasets.slice(0, 6).map((d) => (
                      <button
                        key={d.table_name}
                        type="button"
                        onClick={() => {
                          setSelectedDataset(d.table_name);
                          setActiveWorkspace("data");
                          setSearchOpen(false);
                          setSearchQuery("");
                        }}
                        className="flex w-full items-center justify-between rounded-[6px] px-2.5 py-2 text-left text-[13px] text-[#F4F1EA] transition-colors hover:bg-[#1C1F25]"
                      >
                        <span className="font-medium">{d.table_name}</span>
                        <span className="font-mono text-[11px] text-[#B5B0A6]">
                          {d.rows_clean.toLocaleString()} rows ·{" "}
                          {d.domain || "general"}
                        </span>
                      </button>
                    ))}
                  </div>
                )}

                {searchQuery.trim() && (
                  <button
                    type="button"
                    onClick={() => {
                      askQuestionInWorkspace(searchQuery.trim());
                      setSearchOpen(false);
                      setSearchQuery("");
                    }}
                    className="mt-2 flex w-full items-center gap-2 rounded-[6px] border border-[#D4A359]/30 bg-[#D4A359]/12 px-3 py-2 text-left text-[12px] text-[#E8C991] transition-colors hover:bg-[#D4A359]/20"
                  >
                    <MessageSquare className="h-3.5 w-3.5" strokeWidth={1.5} />
                    Ask DataPilot: “{searchQuery.trim()}”
                  </button>
                )}
              </div>
            </motion.div>
          </motion.div>
        )}
      </AnimatePresence>

      <KeySettingsModal
        open={settingsOpen}
        onClose={() => setSettingsOpen(false)}
        apiKey={apiKey}
        adminKey={adminKey}
        onSave={updateAuthKeys}
      />
    </div>
  );
}
