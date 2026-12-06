import type { ReactNode } from "react";
import {
  Cpu,
  Database,
  FileText,
  GitBranch,
  Info,
  LayoutDashboard,
  ShieldCheck,
  Terminal,
} from "lucide-react";
import type { LabelFormulation, PageId } from "../types/research";
import { StatusBadge } from "./StatusBadge";

interface NavItemConfig {
  id: PageId;
  label: string;
  icon: ReactNode;
}

const NAV_ITEMS: NavItemConfig[] = [
  { id: "overview", label: "Overview", icon: <LayoutDashboard size={16} /> },
  { id: "dataset", label: "Dataset Explorer", icon: <Database size={16} /> },
  { id: "models", label: "Model Experiments", icon: <Cpu size={16} /> },
  { id: "xai", label: "XAI Explorer", icon: <GitBranch size={16} /> },
  { id: "quality", label: "Explanation Quality", icon: <ShieldCheck size={16} /> },
  { id: "reports", label: "Research Reports", icon: <FileText size={16} /> },
];

const PAGE_TITLES: Record<PageId, string> = {
  overview: "Research Overview & Pipeline Status",
  dataset: "CICIDS2017 Dataset & Quality Explorer",
  models: "Model Benchmarking (RF · XGBoost · MLP)",
  xai: "Explainable AI Explorer (TreeSHAP & LIME)",
  quality: "Explanation Quality, Additivity & Agreement",
  reports: "Research Manifests, Tables & Figures",
};

interface AppShellProps {
  activePage: PageId;
  onNavigate: (page: PageId) => void;
  formulation: LabelFormulation;
  onChangeFormulation: (value: LabelFormulation) => void;
  children: ReactNode;
}

export function AppShell({
  activePage,
  onNavigate,
  formulation,
  onChangeFormulation,
  children,
}: AppShellProps) {
  return (
    <div className="app-shell">
      <aside className="sidebar" aria-label="Research Navigation">
        <div>
          <div className="brand-block">
            <div className="brand-title-row">
              <div className="brand-icon" aria-hidden="true">
                <Terminal size={17} />
              </div>
              <div>
                <h1 className="brand-name">Explainable-NIDS</h1>
                <p className="brand-sub">Research &amp; XAI Inspection</p>
              </div>
            </div>
          </div>

          <div className="nav-section-label">Research Modules</div>
          <nav className="nav-list">
            {NAV_ITEMS.map((item) => {
              const isActive = item.id === activePage;
              return (
                <button
                  key={item.id}
                  type="button"
                  className={`nav-item ${isActive ? "active" : ""}`}
                  onClick={() => onNavigate(item.id)}
                  aria-current={isActive ? "page" : undefined}
                >
                  {item.icon}
                  <span>{item.label}</span>
                </button>
              );
            })}
          </nav>
        </div>

        <div className="sidebar-footer">
          <StatusBadge tone="disconnected" label="Backend: Not Connected" />
          <div className="boundary-card">
            <p className="boundary-title">Standalone Research Scope</p>
            <p className="boundary-text">
              Dedicated to CICIDS2017 NIDS, TreeSHAP, LIME, stability &amp; Jaccard
              agreement. Independent from SentinelSOC.
            </p>
          </div>
        </div>
      </aside>

      <div className="main-column">
        <header className="topbar">
          <div className="topbar-left">
            <span className="breadcrumb">
              Explainable-NIDS / {NAV_ITEMS.find((n) => n.id === activePage)?.label}
            </span>
            <h2 className="topbar-title">{PAGE_TITLES[activePage]}</h2>
          </div>

          <div className="topbar-right">
            <div
              className="segmented-toggle"
              role="group"
              aria-label="Label Formulation"
            >
              <button
                type="button"
                className={`segmented-btn ${formulation === "15_class" ? "active" : ""}`}
                onClick={() => onChangeFormulation("15_class")}
              >
                15-Class
              </button>
              <button
                type="button"
                className={`segmented-btn ${formulation === "9_family" ? "active" : ""}`}
                onClick={() => onChangeFormulation("9_family")}
              >
                9-Family
              </button>
            </div>
            <span className="context-pill mono">CICIDS2017 · 80:20</span>
            <StatusBadge tone="info" label="Visual Prototype" />
          </div>
        </header>

        <main className="content-wrapper">
          <div className="prototype-banner" role="note">
            <div className="prototype-banner-left">
              <Info size={16} style={{ color: "var(--accent-primary)", flexShrink: 0 }} />
              <span>
                <strong>Visual Prototype Only:</strong> UI is not yet connected to a
                backend API or local manifest reader. No simulated detections, accuracy
                scores, or fabricated XAI values are shown.
              </span>
            </div>
            <span className="mono" style={{ fontSize: "11px", color: "var(--text-muted)" }}>
              Read-Only Schema Layout
            </span>
          </div>
          {children}
        </main>
      </div>
    </div>
  );
}
