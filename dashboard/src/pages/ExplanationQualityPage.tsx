import { EmptyStatePanel } from "../components/EmptyStatePanel";
import { MetricCard } from "../components/MetricCard";
import { SectionCard } from "../components/SectionCard";
import { StatusBadge } from "../components/StatusBadge";
import type { DashboardDataContract } from "../types/research";

interface ExplanationQualityPageProps {
  data: DashboardDataContract;
}

export function ExplanationQualityPage({ data }: ExplanationQualityPageProps) {
  return (
    <>
      <div className="grid-4">
        {data.qualityMetrics.map((metric) => (
          <MetricCard
            key={metric.id}
            label={metric.title}
            value={metric.value === null ? null : metric.value.toFixed(4)}
            emptyText="—"
            caption={metric.statusLabel}
          />
        ))}
      </div>

      <div className="grid-2">
        <SectionCard
          title="SHAP Additivity Validation Status"
          subtitle="Mathematical faithfulness check verifying Σ φⱼ(x) + φ₀ matches model output f(x) in the exact output space."
          badgeTone="pending"
          badgeLabel="Pending M4 Verification"
        >
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Model</th>
                  <th>Output Space</th>
                  <th>Max Residual</th>
                  <th>Tolerance (ε)</th>
                  <th>Status</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td style={{ fontWeight: 600 }}>Random Forest</td>
                  <td className="mono">probability / margin</td>
                  <td className="mono" style={{ color: "var(--text-muted)" }}>—</td>
                  <td className="mono">1.0e-4</td>
                  <td>
                    <StatusBadge tone="pending" label="Not yet verified" />
                  </td>
                </tr>
                <tr>
                  <td style={{ fontWeight: 600 }}>XGBoost (hist)</td>
                  <td className="mono">raw margin (log-odds)</td>
                  <td className="mono" style={{ color: "var(--text-muted)" }}>—</td>
                  <td className="mono">1.0e-4</td>
                  <td>
                    <StatusBadge tone="pending" label="Not yet verified" />
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
          <EmptyStatePanel
            title="Awaiting TreeSHAP additivity residual audit"
            description="Every audited test instance must satisfy |φ₀ + Σ φⱼ(x) − f(x)| < ε before explanations are accepted."
            contractHint="reports/tables/shap_additivity_audit.json"
            variant="panel"
          />
        </SectionCard>

        <SectionCard
          title="Jaccard Similarity Visualization (SHAP–LIME)"
          subtitle="Top-k feature set agreement across Benign and attack families (k = 5, 10)."
          badgeTone="pending"
          badgeLabel="No experiment results available"
        >
          <EmptyStatePanel
            title="No Jaccard similarity scores computed"
            description="Box/bar distributions of J_k = |S_SHAP,k ∩ S_LIME,k| / |S_SHAP,k ∪ S_LIME,k| per attack family will render here once Milestone 4 completes."
            contractHint="reports/tables/shap_lime_jaccard.json"
            variant="chart"
          />
        </SectionCard>
      </div>

      <div className="grid-2">
        <SectionCard
          title="SHAP–LIME Agreement Panel"
          subtitle="Cross-method consensus summary comparing TreeSHAP and LIME Tabular rankings."
          badgeTone="disconnected"
          badgeLabel="Awaiting M4 data"
        >
          <div className="kv-grid">
            <div className="kv-item">
              <div className="kv-key">Mean / IQR Jaccard@5</div>
              <div className="kv-val mono">—</div>
            </div>
            <div className="kv-item">
              <div className="kv-key">Mean / IQR Jaccard@10</div>
              <div className="kv-val mono">—</div>
            </div>
            <div className="kv-item">
              <div className="kv-key">Evaluated Stratified Samples</div>
              <div className="kv-val mono">—</div>
            </div>
            <div className="kv-item">
              <div className="kv-key">LIME Background Policy</div>
              <div className="kv-val">Train split only (fixed seed)</div>
            </div>
          </div>
        </SectionCard>

        <SectionCard
          title="Explanation Stability Panel"
          subtitle="Sensitivity of top-k feature attributions across random seeds and bounded input perturbations."
          badgeTone="pending"
          badgeLabel="Awaiting stability benchmark"
        >
          <div className="kv-grid">
            <div className="kv-item">
              <div className="kv-key">LIME Multi-Seed Jaccard@k</div>
              <div className="kv-val mono">—</div>
            </div>
            <div className="kv-item">
              <div className="kv-key">Perturbation Spearman ρ</div>
              <div className="kv-val mono">—</div>
            </div>
            <div className="kv-item">
              <div className="kv-key">TreeSHAP Determinism</div>
              <div className="kv-val mono">—</div>
            </div>
            <div className="kv-item">
              <div className="kv-key">Noise Budget Policy</div>
              <div className="kv-val">Feature-bounded train σ</div>
            </div>
          </div>
        </SectionCard>
      </div>
    </>
  );
}
