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
import type { ApiHealthResponse } from "../types/api";
import type { LabelFormulation, PageId, StatusTone } from "../types/research";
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
  xai: "Explainable AI Explorer (TreeSHAP, PermutationSHAP & LIME)",
  quality: "Explanation Quality, Additivity & Agreement",
  reports: "Verified Research Reports & Manifests",
};

interface AppShellProps {
  activePage: PageId;
  onNavigate: (page: PageId) => void;
  formulation: LabelFormulation;
  onChangeFormulation: (value: LabelFormulation) => void;
  health: ApiHealthResponse | null;
  healthError: string | null;
  onRetryHealth: () => void;
  children: ReactNode;
}

export function AppShell({
  activePage,
  onNavigate,
  formulation,
  onChangeFormulation,
  health,
  healthError,
  onRetryHealth,
  children,
}: AppShellProps) {
  let apiTone: StatusTone = "pending";
  let apiLabel = "Connecting Backend…";
  if (healthError) {
    apiTone = "disconnected";
    apiLabel = "Backend Unreachable";
  } else if (health) {
    apiTone = health.status === "ok" ? "completed" : "pending";
    apiLabel = health.status === "ok" ? "API Connected (Offline)" : "Backend Degraded";
  }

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
          <StatusBadge tone={apiTone} label={apiLabel} />
          <div className="boundary-card">
            <p className="boundary-title">Local Research Backend</p>
            <p className="boundary-text">
              Offline FastAPI API (127.0.0.1:8000) reading verified M1–M4 artifacts. Not a
              live traffic NIDS or SOC. Independent from SentinelSOC.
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
            <StatusBadge tone={apiTone} label={apiLabel} />
          </div>
        </header>

        <main className="content-wrapper">
          <div className="prototype-banner" role="note">
            <div className="prototype-banner-left">
              <Info size={16} style={{ color: "var(--accent-primary)", flexShrink: 0 }} />
              <span>
                <strong>Local Explainable-NIDS Research Backend:</strong>{" "}
                {health ? (
                  <>
                    Offline API verified ({health.artifacts.cleaning_run_id ?? "unknown clean"},
                    {" "}{health.artifacts.models_valid_count}/6 M3 models,{" "}
                    {health.artifacts.xai_valid_count}/6 M4 XAI runs). Snapshot status:{" "}
                    <span className="mono">{health.snapshot.status}</span>.
                  </>
                ) : healthError ? (
                  <>{healthError}</>
                ) : (
                  <>Checking local backend health at /api/health…</>
                )}
              </span>
            </div>
            {healthError ? (
              <button type="button" className="filter-tab active" onClick={onRetryHealth}>
                Reconnect
              </button>
            ) : (
              <span className="mono" style={{ fontSize: "11px", color: "var(--text-muted)" }}>
                Offline Read-Only API
              </span>
            )}
          </div>
          {health && health.snapshot.status !== "current" ? (
            <div className="note-callout" role="alert">
              <strong>Snapshot Warning ({health.snapshot.status}):</strong>{" "}
              {health.snapshot.message}
            </div>
          ) : null}
          {children}
        </main>
      </div>
    </div>
  );
}
