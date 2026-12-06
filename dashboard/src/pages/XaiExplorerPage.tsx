import { useState } from "react";
import { EmptyStatePanel } from "../components/EmptyStatePanel";
import { SectionCard } from "../components/SectionCard";
import { StatusBadge } from "../components/StatusBadge";
import type { DashboardDataContract } from "../types/research";

interface XaiExplorerPageProps {
  data: DashboardDataContract;
}

export function XaiExplorerPage({ data }: XaiExplorerPageProps) {
  const [selectedModel, setSelectedModel] = useState<"rf" | "xgboost" | "mlp">("xgboost");
  const activeModel = data.models.find((m) => m.id === selectedModel) ?? data.models[0];

  return (
    <>
      <SectionCard
        title="Explainer Context"
        subtitle="Select target model to inspect global TreeSHAP rankings, local flow attributions, and LIME cross-checks."
        badgeTone="pending"
        badgeLabel="Not yet trained"
        action={
          <div className="filter-tabs" role="group" aria-label="Target Model">
            {data.models.map((model) => (
              <button
                key={model.id}
                type="button"
                className={`filter-tab ${selectedModel === model.id ? "active" : ""}`}
                onClick={() => setSelectedModel(model.id)}
              >
                {model.name}
              </button>
            ))}
          </div>
        }
      >
        <div className="kv-grid">
          <div className="kv-item">
            <div className="kv-key">Selected Model</div>
            <div className="kv-val">{activeModel.name}</div>
          </div>
          <div className="kv-item">
            <div className="kv-key">Attribution Method</div>
            <div className="kv-val">{activeModel.xaiMethod}</div>
          </div>
        </div>
      </SectionCard>

      <div className="grid-2">
        <SectionCard
          title="Global SHAP Visualization"
          subtitle="Mean |φ| feature importance and beeswarm distribution over stratified test sample."
          badgeTone="pending"
          badgeLabel="No experiment results available"
        >
          <EmptyStatePanel
            title="Global SHAP attributions unavailable"
            description={
              selectedModel === "mlp"
                ? "MLP does not use TreeSHAP; its separately justified explainer outputs will render here after M4."
                : `Train ${activeModel.name} in Milestone 3 and compute TreeSHAP global attributions in Milestone 4.`
            }
            contractHint={`artifacts/xai/${selectedModel}_global_shap.json`}
            variant="chart"
          />
        </SectionCard>

        <SectionCard
          title="Local Prediction Explanation (Waterfall)"
          subtitle="Instance-level decomposition from base value φ₀ to model output f(x)."
          badgeTone="disconnected"
          badgeLabel="Awaiting flow selection"
        >
          <div className="kv-grid">
            <div className="kv-item">
              <div className="kv-key">Lineage Key (file / row)</div>
              <div className="kv-val mono">—</div>
            </div>
            <div className="kv-item">
              <div className="kv-key">Predicted / True Label</div>
              <div className="kv-val mono">— / —</div>
            </div>
            <div className="kv-item">
              <div className="kv-key">SHAP Base Value (φ₀)</div>
              <div className="kv-val mono">—</div>
            </div>
            <div className="kv-item">
              <div className="kv-key">Model Output f(x)</div>
              <div className="kv-val mono">—</div>
            </div>
          </div>
          <EmptyStatePanel
            title="No local flow explanation loaded"
            description="No dummy detections or synthetic SHAP vectors are displayed. Connect an evaluated test-set flow payload to inspect local attribution."
            contractHint="artifacts/xai/local_explanations.json"
            variant="panel"
          />
        </SectionCard>
      </div>

      <div className="grid-asymmetric">
        <SectionCard
          title="Feature Contribution Table"
          subtitle="Aligned feature values, SHAP attributions (φᵢ), and LIME local linear weights (wᵢ)."
          badgeTone="pending"
          badgeLabel="Awaiting M4 payload"
        >
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Rank</th>
                  <th>Feature Name</th>
                  <th>Flow Value</th>
                  <th>SHAP (φᵢ)</th>
                  <th>LIME (wᵢ)</th>
                  <th>Direction</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td colSpan={6} style={{ textAlign: "center", padding: "26px", color: "var(--text-muted)" }}>
                    No experiment results available — feature contributions will populate after Milestone 4.
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
        </SectionCard>

        <SectionCard
          title="LIME Comparison Panel"
          subtitle="Local Interpretable Model-agnostic Explanations fitted strictly on training background."
          badgeTone="pending"
          badgeLabel="Not yet computed"
        >
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <span style={{ fontSize: "12.5px", color: "var(--text-secondary)" }}>
              Instance Top-k Overlap (Jaccard@5 / @10)
            </span>
            <StatusBadge tone="disconnected" label="No comparison data" />
          </div>
          <EmptyStatePanel
            title="LIME cross-check pending"
            description="Displays local LIME surrogate feature weights alongside TreeSHAP rankings to audit explanation consensus on individual flows."
            contractHint="artifacts/xai/lime_crosscheck.json"
            variant="panel"
          />
        </SectionCard>
      </div>
    </>
  );
}
