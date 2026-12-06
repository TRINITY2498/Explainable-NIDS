import { EmptyStatePanel } from "../components/EmptyStatePanel";
import { MetricCard } from "../components/MetricCard";
import { SectionCard } from "../components/SectionCard";
import { StatusBadge } from "../components/StatusBadge";
import type { DashboardDataContract, LabelFormulation } from "../types/research";

interface ModelExperimentsPageProps {
  data: DashboardDataContract;
  formulation: LabelFormulation;
}

export function ModelExperimentsPage({
  data,
  formulation,
}: ModelExperimentsPageProps) {
  const formulationText =
    formulation === "15_class" ? "15-Class Evaluation" : "9-Family Evaluation";

  return (
    <>
      <div className="grid-4">
        <MetricCard
          label="Best Accuracy"
          value={null}
          emptyText="Not yet trained"
          caption={`${formulationText} · Stratified 80:20`}
        />
        <MetricCard
          label="Best Macro F1"
          value={null}
          emptyText="Not yet trained"
          caption="Sensitive to rare classes (Heartbleed, Infiltration)"
        />
        <MetricCard
          label="Best Weighted F1"
          value={null}
          emptyText="Not yet trained"
          caption="Support-weighted multi-class F1"
        />
        <MetricCard
          label="False Alarm Rate (FAR)"
          value={null}
          emptyText="Not yet trained"
          caption="FP / (FP + TN) on Benign traffic"
        />
      </div>

      <div className="grid-3">
        {data.models.map((model) => (
          <SectionCard
            key={model.id}
            title={model.name}
            subtitle={model.family}
            badgeTone={model.status}
            badgeLabel={model.statusLabel}
          >
            <div className="kv-item">
              <div className="kv-key">Planned Explainability Method</div>
              <div className="kv-val">{model.xaiMethod}</div>
            </div>
            <div className="kv-item">
              <div className="kv-key">Leakage-Safe &amp; 8 GB RAM Strategy</div>
              <div className="kv-val" style={{ fontSize: "12px", color: "var(--text-secondary)" }}>
                {model.preprocessingNote}
              </div>
            </div>
            <div className="kv-grid">
              <div className="kv-item">
                <div className="kv-key">Macro F1</div>
                <div className="kv-val mono" style={{ color: "var(--text-muted)" }}>—</div>
              </div>
              <div className="kv-item">
                <div className="kv-key">Benign FAR</div>
                <div className="kv-val mono" style={{ color: "var(--text-muted)" }}>—</div>
              </div>
            </div>
          </SectionCard>
        ))}
      </div>

      <SectionCard
        title={`Model Comparison Table — ${formulationText}`}
        subtitle="Train-only hyperparameter tuning; evaluated strictly once on the held-out 20% stratified test split."
        badgeTone="pending"
        badgeLabel="No experiment results available"
      >
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Model</th>
                <th>Formulation</th>
                <th>Accuracy</th>
                <th>Macro F1</th>
                <th>Weighted F1</th>
                <th>Benign FAR</th>
                <th>Train Time</th>
                <th>Peak RSS</th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody>
              {data.models.map((model) => (
                <tr key={model.id}>
                  <td style={{ fontWeight: 600 }}>{model.name}</td>
                  <td className="mono">{formulation}</td>
                  <td className="mono" style={{ color: "var(--text-muted)" }}>—</td>
                  <td className="mono" style={{ color: "var(--text-muted)" }}>—</td>
                  <td className="mono" style={{ color: "var(--text-muted)" }}>—</td>
                  <td className="mono" style={{ color: "var(--text-muted)" }}>—</td>
                  <td className="mono" style={{ color: "var(--text-muted)" }}>—</td>
                  <td className="mono" style={{ color: "var(--text-muted)" }}>—</td>
                  <td>
                    <StatusBadge tone={model.status} label={model.statusLabel} />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </SectionCard>

      <SectionCard
        title="Normalized Confusion Matrix & Per-Class F1"
        subtitle="Placeholder for multi-class error inspection and rare-class recall verification."
        badgeTone="disconnected"
        badgeLabel="Awaiting M3 artifacts"
      >
        <EmptyStatePanel
          title="No confusion matrix generated yet"
          description="Per-class precision, recall, F1, and one-vs-rest False Alarm Rate heatmaps will render here once Milestone 3 training completes."
          contractHint={`reports/tables/confusion_matrix_${formulation}.json`}
          variant="matrix"
        />
      </SectionCard>
    </>
  );
}
