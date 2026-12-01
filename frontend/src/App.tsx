import { lazy, Suspense } from "react";
import { AnimatePresence, motion, MotionConfig } from "framer-motion";
import { AppProvider, useApp } from "./context/AppContext";
import { AppShell } from "./components/layout/AppShell";
import { LoadingSkeleton } from "./components/ui/StateViews";
import { pageTransitionVariants } from "./lib/motion";

const OverviewPage = lazy(() =>
  import("./pages/OverviewPage").then((m) => ({ default: m.OverviewPage }))
);

const DataWorkspacePage = lazy(() =>
  import("./pages/DataWorkspacePage").then((m) => ({
    default: m.DataWorkspacePage,
  }))
);
const AskDataPage = lazy(() =>
  import("./pages/AskDataPage").then((m) => ({ default: m.AskDataPage }))
);
const AnalysisPage = lazy(() =>
  import("./pages/AnalysisPage").then((m) => ({ default: m.AnalysisPage }))
);
const KnowledgeGraphPage = lazy(() =>
  import("./pages/KnowledgeGraphPage").then((m) => ({
    default: m.KnowledgeGraphPage,
  }))
);
const MLIntelligencePage = lazy(() =>
  import("./pages/MLIntelligencePage").then((m) => ({
    default: m.MLIntelligencePage,
  }))
);
const MonitoringPage = lazy(() =>
  import("./pages/MonitoringPage").then((m) => ({ default: m.MonitoringPage }))
);
const SystemHealthPage = lazy(() =>
  import("./pages/SystemHealthPage").then((m) => ({
    default: m.SystemHealthPage,
  }))
);

function WorkspaceRouter() {
  const { activeWorkspace } = useApp();

  const renderPage = () => {
    switch (activeWorkspace) {
      case "overview":
        return <OverviewPage />;
      case "data":
        return <DataWorkspacePage />;
      case "ask":
        return <AskDataPage />;
      case "analysis":
        return <AnalysisPage />;
      case "graph":
        return <KnowledgeGraphPage />;
      case "ml":
        return <MLIntelligencePage />;
      case "monitoring":
        return <MonitoringPage />;
      case "health":
        return <SystemHealthPage />;
    }
  };

  return (
    <AnimatePresence mode="wait">
      <motion.div
        key={activeWorkspace}
        variants={pageTransitionVariants}
        initial="initial"
        animate="animate"
        exit="exit"
        className={
          activeWorkspace === "ask" ? "flex min-h-0 flex-1 flex-col" : undefined
        }
      >
        <Suspense
          fallback={
            <div className="dp-panel rounded-[10px] p-6">
              <LoadingSkeleton rows={6} />
            </div>
          }
        >
          {renderPage()}
        </Suspense>
      </motion.div>
    </AnimatePresence>
  );
}

export default function App() {
  return (
    <MotionConfig reducedMotion="user">
      <AppProvider>
        <AppShell>
          <WorkspaceRouter />
        </AppShell>
      </AppProvider>
    </MotionConfig>
  );
}
