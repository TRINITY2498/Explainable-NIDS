import { EmptyStatePanel } from "../components/EmptyStatePanel";
import { MetricCard } from "../components/MetricCard";
import { SectionCard } from "../components/SectionCard";
import { StatusBadge } from "../components/StatusBadge";
import type { DashboardDataContract, LabelFormulation } from "../types/research";

interface OverviewPageProps {
  data: DashboardDataContract;
  formulation: LabelFormulation;
}

export function OverviewPage({ data, formulation }: OverviewPageProps) {
  const formulationLabel =
    formulation === "15_class" ? "15 Original Classes" : "9 Attack Families";

  return (
    <>
      <SectionCard
        title="ML-Based Network Intrusion Detection with Explainable AI"
        subtitle="Research workspace investigating leakage-safe CICIDS2017 classification, TreeSHAP & LIME explainability, perturbation stability, and SHAP–LIME Jaccard agreement."
        badgeTone="info"
        badgeLabel={`Active View: ${formulationLabel}`}
      >
        <div className="kv-grid">
          <div className="kv-item">
            <div className="kv-key">Canonical Dataset Release</div>
            <div className="kv-val mono">{data.canonicalRelease}</div>
          </div>
          <div className="kv-item">
            <div className="kv-key">Evaluation Split Strategy</div>
            <div className="kv-val">{data.splitPolicy}</div>
          </div>
          <div className="kv-item">
            <div className="kv-key">Target Formulations</div>
            <div className="kv-val">15 Original Labels vs. 9 Broader Families</div>
          </div>
          <div className="kv-item">
            <div className="kv-key">Project Boundary</div>
            <div className="kv-val">Research &amp; XAI Only (Independent of SentinelSOC)</div>
          </div>
        </div>
      </SectionCard>

      <div className="grid-4">
        <MetricCard
          label="Validated Dataset Rows"
          value={null}
          emptyText="Awaiting data"
          caption="Requires real CICIDS2017 audit + cleaning JSON"
        />
        <MetricCard
          label="ML Models Trained (M3)"
          value="0 / 3"
          caption="RF, XGBoost & MLP — Not yet trained"
        />
        <MetricCard
          label="XAI Faithfulness Suite (M4)"
          value={null}
          emptyText="Pending"
          caption="TreeSHAP additivity, LIME & Jaccard@k"
        />
        <MetricCard
          label="Backend API Connection"
          value="Offline"
          caption="Visual prototype — no live endpoint"
        />
      </div>

      <div className="grid-asymmetric">
        <SectionCard
          title="Research Pipeline Stages"
          subtitle="Incremental milestone progression from data provenance through XAI evaluation."
          badgeTone="completed"
          badgeLabel="M1A–M1C Code Complete"
        >
          <div className="stage-list">
            {data.pipelineStages.map((stage) => (
              <div key={stage.id} className="stage-row">
                <div className="stage-left">
                  <span className="stage-code">{stage.milestone}</span>
                  <div>
                    <p className="stage-title">{stage.title}</p>
                    <p className="stage-summary">{stage.summary}</p>
                  </div>
                </div>
                <StatusBadge tone={stage.status} label={stage.statusLabel} />
              </div>
            ))}
          </div>
        </SectionCard>

        <div style={{ display: "flex", flexDirection: "column", gap: "16px" }}>
          <SectionCard
            title="Dataset Audit & Preprocessing Status"
            subtitle="M1B/M1C invariants ready for canonical CICIDS2017 execution."
            badgeTone="pending"
            badgeLabel="Awaiting validated data"
          >
            <div className="kv-grid">
              <div className="kv-item">
                <div className="kv-key">Audit Report</div>
                <div className="kv-val">Not loaded in UI</div>
              </div>
              <div className="kv-item">
                <div className="kv-key">Cleaning Run</div>
                <div className="kv-val">Awaiting CURRENT_RUN.json</div>
              </div>
              <div className="kv-item">
                <div className="kv-key">Imputation / Feature Drop</div>
                <div className="kv-val">Disabled in M1 (Train-only M2)</div>
              </div>
              <div className="kv-item">
                <div className="kv-key">Numeric Format</div>
                <div className="kv-val mono">float32 Parquet + ±inf→NaN</div>
              </div>
            </div>

            <div>
              <div className="kv-key" style={{ marginBottom: "6px" }}>
                Disjoint Schema Column Contract
              </div>
              <div className="chip-list">
                <span className="schema-chip">target: label_15, label_9</span>
                <span className="schema-chip">lineage: source_file_id, source_row_number</span>
                <span className="schema-chip">metadata: source_filename, identifiers, raw_label</span>
              </div>
            </div>
          </SectionCard>

          <SectionCard
            title="Pending ML & XAI Experiments"
            subtitle="Milestones M2–M4 have not been executed yet."
            badgeTone="pending"
            badgeLabel="Not yet trained"
          >
            <EmptyStatePanel
              title="No experiment results available"
              description="Stratified 80:20 splitting, model training (Random Forest, XGBoost, MLP), and TreeSHAP/LIME cross-checks will populate this workspace once Milestones M2–M4 are run."
              contractHint="Future source: reports/tables/model_comparison_*.json"
              variant="panel"
            />
          </SectionCard>
        </div>
      </div>
    </>
  );
}
