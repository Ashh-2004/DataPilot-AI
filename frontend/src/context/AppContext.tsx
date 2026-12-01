import React, {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useRef,
  useState,
} from "react";
import {
  api,
  ApiError,
  buildAuthenticatedWebSocketUrl,
  getStoredKeys,
  saveStoredKeys,
} from "../api/client";
import type {
  ActivityEvent,
  AnalysisHistoryItem,
  DatasetSummary,
  HealthResponse,
  WorkspaceId,
} from "../types/api";

export type WsStatus = "connecting" | "connected" | "disconnected" | "error";

interface AppContextValue {
  activeWorkspace: WorkspaceId;
  setActiveWorkspace: (ws: WorkspaceId) => void;

  datasets: DatasetSummary[];
  datasetsLoading: boolean;
  datasetsError: string | null;
  selectedDataset: string;
  setSelectedDataset: (name: string) => void;
  refreshDatasets: () => Promise<void>;

  health: HealthResponse | null;
  healthLoading: boolean;
  refreshHealth: () => Promise<void>;

  wsStatus: WsStatus;
  liveEvents: ActivityEvent[];
  clearLiveEvents: () => void;

  settingsOpen: boolean;
  setSettingsOpen: (open: boolean) => void;
  apiKey: string;
  adminKey: string;
  updateAuthKeys: (apiKey: string, adminKey: string) => void;

  // Cross-workspace context handoffs
  pendingQuestion: string | null;
  clearPendingQuestion: () => void;
  askQuestionInWorkspace: (question: string, tableName?: string) => void;

  restoredAnalysis: AnalysisHistoryItem | null;
  clearRestoredAnalysis: () => void;
  openRestoredAnalysis: (item: AnalysisHistoryItem) => void;

  pendingAnalysisContext: { table: string; metric?: string } | null;
  clearPendingAnalysisContext: () => void;
  openInAnalysis: (tableName: string, metric?: string) => void;
}

const AppContext = createContext<AppContextValue | null>(null);

export function AppProvider({ children }: { children: React.ReactNode }) {
  const [activeWorkspace, setActiveWorkspace] =
    useState<WorkspaceId>("overview");

  const [datasets, setDatasets] = useState<DatasetSummary[]>([]);
  const [datasetsLoading, setDatasetsLoading] = useState(true);
  const [datasetsError, setDatasetsError] = useState<string | null>(null);
  const [selectedDataset, setSelectedDataset] = useState<string>("");

  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthLoading, setHealthLoading] = useState(true);

  const [wsStatus, setWsStatus] = useState<WsStatus>("connecting");
  const [liveEvents, setLiveEvents] = useState<ActivityEvent[]>([]);

  const initialKeys = getStoredKeys();
  const [apiKey, setApiKey] = useState(initialKeys.apiKey);
  const [adminKey, setAdminKey] = useState(initialKeys.adminKey);
  const [settingsOpen, setSettingsOpen] = useState(false);

  const [pendingQuestion, setPendingQuestion] = useState<string | null>(null);
  const [restoredAnalysis, setRestoredAnalysis] =
    useState<AnalysisHistoryItem | null>(null);
  const [pendingAnalysisContext, setPendingAnalysisContext] = useState<{
    table: string;
    metric?: string;
  } | null>(null);

  const wsRef = useRef<WebSocket | null>(null);
  const reconnectTimerRef = useRef<number | null>(null);

  const refreshHealth = useCallback(async () => {
    setHealthLoading(true);
    try {
      const h = await api.health();
      setHealth(h);
    } catch {
      setHealth({
        status: "degraded",
        checks: { duckdb: "unreachable", storage: "unreachable" },
      });
    } finally {
      setHealthLoading(false);
    }
  }, []);

  const refreshDatasets = useCallback(async () => {
    setDatasetsLoading(true);
    setDatasetsError(null);
    try {
      const list = await api.listDatasets();
      setDatasets(list);
      setSelectedDataset((prev) => {
        if (prev && list.some((d) => d.table_name === prev)) return prev;
        return list.length > 0 ? list[0].table_name : "";
      });
    } catch (err) {
      const msg =
        err instanceof ApiError
          ? err.status === 401
            ? "Authentication required. Configure your API key in Settings."
            : err.detail
          : "Unable to reach backend /datasets.";
      setDatasetsError(msg);
    } finally {
      setDatasetsLoading(false);
    }
  }, []);

  const connectWebSocket = useCallback(async () => {
    if (reconnectTimerRef.current) {
      window.clearTimeout(reconnectTimerRef.current);
      reconnectTimerRef.current = null;
    }
    if (wsRef.current) {
      wsRef.current.close();
      wsRef.current = null;
    }

    setWsStatus("connecting");
    try {
      const wsUrl = await buildAuthenticatedWebSocketUrl();
      const ws = new WebSocket(wsUrl);
      wsRef.current = ws;

      ws.onopen = () => {
        setWsStatus("connected");
      };

      ws.onmessage = (evt) => {
        try {
          const msg = JSON.parse(evt.data);
          if (msg.type === "snapshot" && Array.isArray(msg.events)) {
            setLiveEvents(msg.events);
          } else if (msg.type === "event" && msg.event) {
            setLiveEvents((prev) => {
              const exists = prev.some(
                (e) => e.event_id === msg.event.event_id
              );
              if (exists) return prev;
              return [msg.event, ...prev].slice(0, 100);
            });
          }
        } catch {
          // ignore non-JSON frame
        }
      };

      ws.onerror = () => {
        setWsStatus("error");
      };

      ws.onclose = (ev) => {
        wsRef.current = null;
        if (ev.code === 1008) {
          setWsStatus("error");
          return;
        }
        setWsStatus("disconnected");
        reconnectTimerRef.current = window.setTimeout(() => {
          connectWebSocket();
        }, 5000);
      };
    } catch {
      setWsStatus("error");
    }
  }, []);

  useEffect(() => {
    refreshHealth();
    refreshDatasets();
    connectWebSocket();

    const healthInterval = window.setInterval(refreshHealth, 30000);
    return () => {
      window.clearInterval(healthInterval);
      if (reconnectTimerRef.current) {
        window.clearTimeout(reconnectTimerRef.current);
      }
      if (wsRef.current) {
        wsRef.current.close();
      }
    };
  }, [refreshHealth, refreshDatasets, connectWebSocket]);

  const updateAuthKeys = useCallback(
    (newApiKey: string, newAdminKey: string) => {
      saveStoredKeys(newApiKey, newAdminKey);
      setApiKey(newApiKey.trim());
      setAdminKey(newAdminKey.trim());
      refreshDatasets();
      connectWebSocket();
    },
    [refreshDatasets, connectWebSocket]
  );

  const askQuestionInWorkspace = useCallback(
    (question: string, tableName?: string) => {
      if (tableName) setSelectedDataset(tableName);
      setPendingQuestion(question);
      setActiveWorkspace("ask");
    },
    []
  );

  const openRestoredAnalysis = useCallback((item: AnalysisHistoryItem) => {
    if (item.table_name) setSelectedDataset(item.table_name);
    setRestoredAnalysis(item);
    setActiveWorkspace("ask");
  }, []);

  const openInAnalysis = useCallback((tableName: string, metric?: string) => {
    setSelectedDataset(tableName);
    setPendingAnalysisContext({ table: tableName, metric });
    setActiveWorkspace("analysis");
  }, []);

  return (
    <AppContext.Provider
      value={{
        activeWorkspace,
        setActiveWorkspace,
        datasets,
        datasetsLoading,
        datasetsError,
        selectedDataset,
        setSelectedDataset,
        refreshDatasets,
        health,
        healthLoading,
        refreshHealth,
        wsStatus,
        liveEvents,
        clearLiveEvents: () => setLiveEvents([]),
        settingsOpen,
        setSettingsOpen,
        apiKey,
        adminKey,
        updateAuthKeys,
        pendingQuestion,
        clearPendingQuestion: () => setPendingQuestion(null),
        askQuestionInWorkspace,
        restoredAnalysis,
        clearRestoredAnalysis: () => setRestoredAnalysis(null),
        openRestoredAnalysis,
        pendingAnalysisContext,
        clearPendingAnalysisContext: () => setPendingAnalysisContext(null),
        openInAnalysis,
      }}
    >
      {children}
    </AppContext.Provider>
  );
}

export function useApp(): AppContextValue {
  const ctx = useContext(AppContext);
  if (!ctx) throw new Error("useApp must be used inside AppProvider");
  return ctx;
}
