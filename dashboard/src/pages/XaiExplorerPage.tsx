import { useCallback, useEffect, useState } from "react";
import { researchApi } from "../api/client";
import { ApiStatePanel } from "../components/ApiStatePanel";
import { SectionCard } from "../components/SectionCard";
import { StatusBadge } from "../components/StatusBadge";
import type { ApiModelKey, ApiTargetColumn, ApiXaiExplorerResponse } from "../types/api";
import type { LabelFormulation } from "../types/research";

interface XaiExplorerPageProps {
  formulation: LabelFormulation;
}

const MODEL_OPTIONS: Array<{ id: ApiModelKey; label: string }> = [
  { id: "rf", label: "Random Forest" },
  { id: "xgboost", label: "XGBoost (hist)" },
  { id: "mlp", label: "Multi-Layer Perceptron (MLP)" },
];

function toTarget(f: LabelFormulation): ApiTargetColumn {
  return f === "15_class" ? "label_15" : "label_9";
}

export function XaiExplorerPage({ formulation }: XaiExplorerPageProps) {
  const targetCol = toTarget(formulation);
  const [selectedModel, setSelectedModel] = useState<ApiModelKey>("xgboost");
  const [instanceIdx, setInstanceIdx] = useState<number>(0);

  const [data, setData] = useState<ApiXaiExplorerResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [retryNonce, setRetryNonce] = useState(0);

  const retry = useCallback(() => setRetryNonce((n) => n + 1), []);

  useEffect(() => {
    const controller = new AbortController();
    setLoading(true);
    setError(null);
    researchApi
      .getXaiExplorer(targetCol, selectedModel, instanceIdx, controller.signal)
      .then((res) => setData(res))
      .catch((err: unknown) => {
        if (err instanceof DOMException && err.name === "AbortError") return;
        setError(err instanceof Error ? err.message : "Failed to load XAI explanations.");
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false);
      });
    return () => controller.abort();
  }, [targetCol, selectedModel, instanceIdx, retryNonce]);

  if (loading || error || !data) {
    return (
      <ApiStatePanel
        loading={loading}
        error={error}
        onRetry={retry}
        title="XAI Explorer"
      />
    );
  }

  const inst = data.selected_instance;
  const globalTop10 = data.top_global_features.slice(0, 10);
  const maxGlobal = globalTop10[0]?.abs_attribution || 1;
  const maxLocalShap = Math.max(
    ...inst.shap_top_features.map((f) => f.abs_attribution),
    1e-9
  );
  const maxLocalLime = Math.max(
    ...inst.lime_top_features.map((f) => f.abs_attribution),
    1e-9
  );
  const limeMap = new Map(inst.lime_top_features.map((item) => [item.feature_name, item]));

  return (
    <>
      <div className="note-callout">
        <strong>Bounded 5-Instance XAI Scope ({data.target_column}):</strong> Live backend response
        for <span className="mono">{data.xai_run_id}</span> ({data.explained_instance_count}{" "}
        test instances from <span className="mono">{data.model_run_id}</span>,{" "}
        {data.retained_feature_count} retained features).{" "}
        {data.model_key === "mlp" ? (
          <>
            MLP uses <span className="mono">PermutationExplainer</span> with{" "}
            {data.mlp_background_sample_count} training background rows and{" "}
            {data.shap_method.computational_limits.max_evals_per_instance} max evals/instance;
            TreeSHAP additivity is unavailable.
          </>
        ) : (
          <>
            Tree model uses <span className="mono">{data.shap_method.explainer_class}</span> (
            {data.shap_method.output_space}) + <span className="mono">LimeTabularExplainer</span> (
            {data.background_sample_count} bg rows, {data.lime_num_samples} perturbations).
          </>
        )}
      </div>

      <SectionCard
        title="Explainer & Instance Context"
        subtitle={`Model Run: ${data.model_run_id} · Peak RSS: ${data.peak_rss_mb} MiB (${data.execution_time_sec}s)`}
        badgeTone="completed"
        badgeLabel={`${data.retained_feature_count} Retained Features`}
        action={
          <div className="filter-tabs" role="group" aria-label="Target Model">
            {MODEL_OPTIONS.map((m) => (
              <button
                key={m.id}
                type="button"
                className={`filter-tab ${selectedModel === m.id ? "active" : ""}`}
                onClick={() => setSelectedModel(m.id)}
              >
                {m.label}
              </button>
            ))}
          </div>
        }
      >
        <div className="kv-grid">
          <div className="kv-item">
            <div className="kv-key">Selected Model &amp; Task</div>
            <div className="kv-val">
              {data.model_display_name} ({data.target_column})
            </div>
          </div>
          <div className="kv-item">
            <div className="kv-key">SHAP Explainer &amp; Additivity</div>
            <div className="kv-val mono">
              {data.shap_method.explainer_class} ·{" "}
              {data.additivity.available
                ? `${data.additivity.status} (${Number(
                    data.additivity.max_abs_residual_predicted_class ?? 0
                  ).toExponential(2)})`
                : data.additivity.status}
            </div>
          </div>
        </div>

        <div>
          <div className="kv-key" style={{ marginBottom: "8px" }}>
            Select Explained Test Instance (Bounded Sample 0–{data.available_instances.length - 1})
          </div>
          <div className="filter-tabs" role="group" aria-label="Explained Test Instance">
            {data.available_instances.map((item) => (
              <button
                key={item.instance_index}
                type="button"
                className={`filter-tab ${
                  data.selected_instance_index === item.instance_index ? "active" : ""
                }`}
                onClick={() => setInstanceIdx(item.instance_index)}
              >
                #{item.instance_index + 1}: {item.predicted_label} (row {item.source_file_id}:
                {item.source_row_number})
              </button>
            ))}
          </div>
        </div>
      </SectionCard>

      <div className="grid-2">
        <SectionCard
          title="Global SHAP Feature Importance (Top 10)"
          subtitle={`Mean |φ| across the ${data.explained_instance_count} explained test instances`}
          badgeTone="completed"
          badgeLabel={data.shap_method.explainer_class}
        >
          <div className="bar-list">
            {globalTop10.map((feat) => (
              <div key={feat.feature_name} className="bar-row">
                <span className="bar-label" title={feat.feature_name}>
                  {feat.rank}. {feat.feature_name}
                </span>
                <div className="bar-track">
                  <div
                    className="bar-fill"
                    style={{
                      width: `${Math.max(2, (feat.abs_attribution / maxGlobal) * 100)}%`,
                    }}
                  />
                </div>
                <span className="bar-val">{feat.abs_attribution.toFixed(4)}</span>
              </div>
            ))}
          </div>
        </SectionCard>

        <SectionCard
          title={`Local SHAP Attributions — Instance #${inst.instance_index + 1}`}
          subtitle={`Lineage (${inst.source_file_id}, ${inst.source_row_number}) · Output space: ${data.shap_method.output_space}`}
          badgeTone="completed"
          badgeLabel={`Pred: ${inst.predicted_label} (${(
            inst.predicted_probability * 100
          ).toFixed(2)}%)`}
        >
          <div className="kv-grid">
            <div className="kv-item">
              <div className="kv-key">True / Predicted Label</div>
              <div className="kv-val mono">
                {inst.true_label} / {inst.predicted_label}
              </div>
            </div>
            <div className="kv-item">
              <div className="kv-key">SHAP Base Value (φ₀)</div>
              <div className="kv-val mono">{inst.expected_base_value.toFixed(6)}</div>
            </div>
          </div>
          <div className="bar-list">
            {inst.shap_top_features.map((feat) => (
              <div key={feat.feature_name} className="bar-row">
                <span className="bar-label" title={feat.feature_name}>
                  {feat.rank}. {feat.feature_name}
                </span>
                <div className="bar-track">
                  <div
                    className={`bar-fill ${feat.attribution >= 0 ? "positive" : "negative"}`}
                    style={{
                      width: `${Math.max(2, (feat.abs_attribution / maxLocalShap) * 100)}%`,
                    }}
                  />
                </div>
                <span className="bar-val">
                  {feat.attribution >= 0 ? "+" : ""}
                  {feat.attribution.toFixed(4)}
                </span>
              </div>
            ))}
          </div>
        </SectionCard>
      </div>

      <div className="grid-asymmetric">
        <SectionCard
          title="Feature Contribution Comparison (Local SHAP vs. LIME)"
          subtitle={`Instance (${inst.source_file_id}, ${inst.source_row_number})`}
          badgeTone="info"
          badgeLabel={`Jaccard@5=${inst.jaccard_at_5.toFixed(4)} · J@10=${inst.jaccard_at_10.toFixed(4)}`}
        >
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>SHAP Rank</th>
                  <th>Feature Name</th>
                  <th>Preprocessed Value</th>
                  <th>SHAP (φᵢ)</th>
                  <th>LIME Rank / Weight (if Top-10)</th>
                </tr>
              </thead>
              <tbody>
                {inst.shap_top_features.map((feat) => {
                  const limeMatch = limeMap.get(feat.feature_name);
                  return (
                    <tr key={feat.feature_name}>
                      <td className="mono">{feat.rank}</td>
                      <td style={{ fontWeight: 550 }}>{feat.feature_name}</td>
                      <td className="mono">
                        {feat.preprocessed_feature_value !== undefined
                          ? feat.preprocessed_feature_value.toFixed(4)
                          : "—"}
                      </td>
                      <td className="mono">
                        {feat.attribution >= 0 ? "+" : ""}
                        {feat.attribution.toFixed(6)}
                      </td>
                      <td className="mono">
                        {limeMatch
                          ? `#${limeMatch.rank} (${limeMatch.attribution >= 0 ? "+" : ""}${limeMatch.attribution.toFixed(6)})`
                          : "Outside LIME Top-10"}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          <div style={{ marginTop: "6px" }}>
            <div className="kv-key" style={{ marginBottom: "6px" }}>
              Top-10 SHAP–LIME Overlapping Features ({inst.overlap_10.length})
            </div>
            <div className="chip-list">
              {inst.overlap_10.length > 0 ? (
                inst.overlap_10.map((name) => (
                  <span key={name} className="schema-chip">
                    {name}
                    {inst.overlap_5.includes(name) ? " (Top-5)" : ""}
                  </span>
                ))
              ) : (
                <span className="schema-chip">0 overlapping features in Top-10</span>
              )}
            </div>
          </div>
        </SectionCard>

        <SectionCard
          title="LIME Local Surrogate Explanation (Top 10)"
          subtitle={`LimeTabularExplainer · ${data.background_sample_count} train bg rows · ${data.lime_num_samples} perturbations`}
          badgeTone="info"
          badgeLabel={`Pred Class: ${inst.predicted_label}`}
        >
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <span style={{ fontSize: "12.5px", color: "var(--text-secondary)" }}>
              Instance Agreement: J@5 = {inst.jaccard_at_5.toFixed(4)} · J@10 ={" "}
              {inst.jaccard_at_10.toFixed(4)}
            </span>
            <StatusBadge tone="completed" label="Verified Artifact" />
          </div>
          <div className="bar-list">
            {inst.lime_top_features.map((feat) => (
              <div key={feat.feature_name} className="bar-row">
                <span className="bar-label" title={feat.feature_name}>
                  {feat.rank}. {feat.feature_name}
                </span>
                <div className="bar-track">
                  <div
                    className={`bar-fill ${feat.attribution >= 0 ? "indigo" : "negative"}`}
                    style={{
                      width: `${Math.max(2, (feat.abs_attribution / maxLocalLime) * 100)}%`,
                    }}
                  />
                </div>
                <span className="bar-val">
                  {feat.attribution >= 0 ? "+" : ""}
                  {feat.attribution.toFixed(4)}
                </span>
              </div>
            ))}
          </div>
        </SectionCard>
      </div>
    </>
  );
}
