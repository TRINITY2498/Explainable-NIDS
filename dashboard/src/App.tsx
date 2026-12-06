import { useState } from "react";
import { AppShell } from "./components/AppShell";
import { PROTOTYPE_STATE } from "./data/prototypeState";
import { DatasetExplorerPage } from "./pages/DatasetExplorerPage";
import { ExplanationQualityPage } from "./pages/ExplanationQualityPage";
import { ModelExperimentsPage } from "./pages/ModelExperimentsPage";
import { OverviewPage } from "./pages/OverviewPage";
import { ResearchReportsPage } from "./pages/ResearchReportsPage";
import { XaiExplorerPage } from "./pages/XaiExplorerPage";
import type { LabelFormulation, PageId } from "./types/research";

export function App() {
  const [activePage, setActivePage] = useState<PageId>("overview");
  const [formulation, setFormulation] = useState<LabelFormulation>("15_class");

  const renderPage = () => {
    switch (activePage) {
      case "overview":
        return <OverviewPage data={PROTOTYPE_STATE} formulation={formulation} />;
      case "dataset":
        return <DatasetExplorerPage data={PROTOTYPE_STATE} formulation={formulation} />;
      case "models":
        return <ModelExperimentsPage data={PROTOTYPE_STATE} formulation={formulation} />;
      case "xai":
        return <XaiExplorerPage data={PROTOTYPE_STATE} />;
      case "quality":
        return <ExplanationQualityPage data={PROTOTYPE_STATE} />;
      case "reports":
        return <ResearchReportsPage data={PROTOTYPE_STATE} />;
    }
  };

  return (
    <AppShell
      activePage={activePage}
      onNavigate={setActivePage}
      formulation={formulation}
      onChangeFormulation={setFormulation}
    >
      {renderPage()}
    </AppShell>
  );
}

export default App;
