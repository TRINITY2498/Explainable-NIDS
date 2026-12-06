import { useState } from "react";
import { EmptyStatePanel } from "../components/EmptyStatePanel";
import { SectionCard } from "../components/SectionCard";
import { StatusBadge } from "../components/StatusBadge";
import type { DashboardDataContract, ResearchReportArtifact } from "../types/research";

interface ResearchReportsPageProps {
  data: DashboardDataContract;
}

type CategoryFilter = "all" | ResearchReportArtifact["category"];

const CATEGORY_TABS: Array<{ id: CategoryFilter; label: string }> = [
  { id: "all", label: "All Artifacts" },
  { id: "audit", label: "Dataset Audit Reports" },
  { id: "cleaning", label: "Cleaning Manifests" },
  { id: "experiment", label: "Experiment Reports" },
  { id: "figure", label: "Research Figures" },
];

export function ResearchReportsPage({ data }: ResearchReportsPageProps) {
  const [filter, setFilter] = useState<CategoryFilter>("all");

  const visibleArtifacts =
    filter === "all"
      ? data.artifacts
      : data.artifacts.filter((item) => item.category === filter);

  return (
    <>
      <SectionCard
        title="Research Artifacts & Reproducible Outputs"
        subtitle="Tracked schemas, manifests, evaluation tables, and figures across Milestones 1–4."
        badgeTone="disconnected"
        badgeLabel="Backend not connected"
        action={
          <div className="filter-tabs" role="tablist" aria-label="Report Categories">
            {CATEGORY_TABS.map((tab) => (
              <button
                key={tab.id}
                type="button"
                role="tab"
                aria-selected={filter === tab.id}
                className={`filter-tab ${filter === tab.id ? "active" : ""}`}
                onClick={() => setFilter(tab.id)}
              >
                {tab.label}
              </button>
            ))}
          </div>
        }
      >
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Artifact</th>
                <th>Expected Workspace Path</th>
                <th>Format</th>
                <th>Milestone</th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody>
              {visibleArtifacts.map((artifact) => (
                <tr key={artifact.id}>
                  <td>
                    <div style={{ fontWeight: 600 }}>{artifact.title}</div>
                    <div style={{ fontSize: "11.5px", color: "var(--text-secondary)" }}>
                      {artifact.description}
                    </div>
                  </td>
                  <td className="mono" style={{ fontSize: "11.5px" }}>
                    {artifact.expectedPath}
                  </td>
                  <td className="mono">{artifact.format}</td>
                  <td>
                    <span className="stage-code">{artifact.milestone}</span>
                  </td>
                  <td>
                    <StatusBadge tone={artifact.status} label={artifact.statusLabel} />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </SectionCard>

      <div className="grid-2">
        <SectionCard
          title="JSON / Markdown Report Previewer"
          subtitle="Read-only viewer reserved for verified backend/file JSON manifests."
          badgeTone="disconnected"
          badgeLabel="Static Prototype"
        >
          <EmptyStatePanel
            title="Report preview unavailable in standalone prototype"
            description="No backend endpoint or filesystem bridge is attached yet. Once connected, audit reports and cleaning manifests can be inspected directly here."
            contractHint="GET /api/reports/audit | /api/reports/cleaning"
            variant="panel"
          />
        </SectionCard>

        <SectionCard
          title="Research Figures Gallery"
          subtitle="Thesis-ready confusion matrices, TreeSHAP beeswarm plots, and Jaccard@k charts."
          badgeTone="pending"
          badgeLabel="No figures generated"
        >
          <EmptyStatePanel
            title="No research figures available"
            description="Figures will appear once Milestones 3 and 4 export plots to reports/figures/."
            contractHint="reports/figures/*.png | *.svg"
            variant="chart"
          />
        </SectionCard>
      </div>
    </>
  );
}
