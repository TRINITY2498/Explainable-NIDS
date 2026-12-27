import { useCallback, useEffect, useState } from "react";
import { researchApi } from "./api/client";
import { AppShell } from "./components/AppShell";
import { DatasetExplorerPage } from "./pages/DatasetExplorerPage";
import { ExplanationQualityPage } from "./pages/ExplanationQualityPage";
import { ModelExperimentsPage } from "./pages/ModelExperimentsPage";
import { OverviewPage } from "./pages/OverviewPage";
import { ResearchReportsPage } from "./pages/ResearchReportsPage";
import { XaiExplorerPage } from "./pages/XaiExplorerPage";
import type { ApiHealthResponse } from "./types/api";
import type { LabelFormulation, PageId } from "./types/research";

export function App() {
  const [activePage, setActivePage] = useState<PageId>("overview");
  const [formulation, setFormulation] = useState<LabelFormulation>("15_class");
  const [health, setHealth] = useState<ApiHealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [healthRefreshNonce, setHealthRefreshNonce] = useState(0);

  const retryHealth = useCallback(() => {
    setHealthRefreshNonce((n) => n + 1);
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    setHealthError(null);
    researchApi
      .getHealth(controller.signal)
      .then((res) => setHealth(res))
      .catch((err: unknown) => {
        if (err instanceof DOMException && err.name === "AbortError") return;
        setHealth(null);
        setHealthError(err instanceof Error ? err.message : "Failed to connect to backend API.");
      });
    return () => controller.abort();
  }, [healthRefreshNonce]);

  const renderPage = () => {
    switch (activePage) {
      case "overview":
        return <OverviewPage formulation={formulation} />;
      case "dataset":
        return <DatasetExplorerPage formulation={formulation} />;
      case "models":
        return <ModelExperimentsPage formulation={formulation} />;
      case "xai":
        return <XaiExplorerPage formulation={formulation} />;
      case "quality":
        return <ExplanationQualityPage formulation={formulation} />;
      case "reports":
        return <ResearchReportsPage />;
    }
  };

  return (
    <AppShell
      activePage={activePage}
      onNavigate={setActivePage}
      formulation={formulation}
      onChangeFormulation={setFormulation}
      health={health}
      healthError={healthError}
      onRetryHealth={retryHealth}
    >
      {renderPage()}
    </AppShell>
  );
}

export default App;
