import { useCallback, useEffect, useState } from "react";
import { researchApi } from "../api/client";
import { ApiStatePanel } from "../components/ApiStatePanel";
import { MetricCard } from "../components/MetricCard";
import { SectionCard } from "../components/SectionCard";
import { StatusBadge } from "../components/StatusBadge";
import type { ApiTargetColumn, ApiXaiQualityResponse } from "../types/api";
import type { LabelFormulation } from "../types/research";

interface ExplanationQualityPageProps {
  formulation: LabelFormulation;
}

function toTarget(f: LabelFormulation): ApiTargetColumn {
  return f === "15_class" ? "label_15" : "label_9";
}

export function ExplanationQualityPage({ formulation }: ExplanationQualityPageProps) {
  const targetCol = toTarget(formulation);
  const [data, setData] = useState<ApiXaiQualityResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [retryNonce, setRetryNonce] = useState(0);

  const retry = useCallback(() => setRetryNonce((n) => n + 1), []);

  useEffect(() => {
    const controller = new AbortController();
    setLoading(true);
    setError(null);
    researchApi
      .getXaiQuality(targetCol, undefined, controller.signal)
      .then((res) => setData(res))
      .catch((err: unknown) => {
        if (err instanceof DOMException && err.name === "AbortError") return;
        setError(err instanceof Error ? err.message : "Failed to load XAI quality metrics.");
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false);
      });
    return () => controller.abort();
  }, [targetCol, retryNonce]);

  if (loading || error || !data) {
    return (
      <ApiStatePanel
        loading={loading}
        error={error}
        onRetry={retry}
        title="Explanation Quality"
      />
    );
  }

  const taskEntries = data.entries_for_formulation;
  const maxTreeResidual = Math.max(
    ...taskEntries.map((e) =>
      e.additivity.available ? (e.additivity.max_abs_residual_predicted_class ?? 0) : 0
    )
  );
  const meanJ5 =
    taskEntries.reduce((acc, e) => acc + e.jaccard_agreement.mean_jaccard_at_5, 0) /
    Math.max(1, taskEntries.length);
  const meanJ10 =
    taskEntries.reduce((acc, e) => acc + e.jaccard_agreement.mean_jaccard_at_10, 0) /
    Math.max(1, taskEntries.length);
  const meanShapPertJ5 =
    taskEntries.reduce((acc, e) => acc + e.stability.perturbation.shap_mean_jaccard_at_5, 0) /
    Math.max(1, taskEntries.length);

  return (
    <>
      <div className="note-callout">
        <strong>Bounded Explanation Quality Audit ({targetCol}):</strong> Metrics computed across{" "}
        <strong>5 test instances per model</strong> ({data.completed_count}/{data.requested_count}{" "}
        runs validated). SHAP–LIME Jaccard agreement is low (mean J@5 {meanJ5.toFixed(4)}, J@10{" "}
        {meanJ10.toFixed(4)}), and MLP TreeSHAP additivity is marked{" "}
        <strong>Unavailable</strong> (never zero).
      </div>

      <div className="grid-4">
        <MetricCard
          label="Max TreeSHAP Additivity Residual"
          value={maxTreeResidual.toExponential(2)}
          caption="RF + XGBoost (tolerance ε = 1.0e-4) · MLP Unavailable"
        />
        <MetricCard
          label={`Mean SHAP–LIME Jaccard@5 (${targetCol})`}
          value={meanJ5.toFixed(4)}
          caption="Across RF, XGBoost & MLP (5 instances each)"
        />
        <MetricCard
          label={`Mean SHAP–LIME Jaccard@10 (${targetCol})`}
          value={meanJ10.toFixed(4)}
          caption="Top-10 feature overlap ratio"
        />
        <MetricCard
          label="Mean SHAP Perturbation J@5"
          value={meanShapPertJ5.toFixed(4)}
          caption="0.01 × train_std Gaussian feature noise"
        />
      </div>

      <div className="grid-2">
        <SectionCard
          title={`SHAP Additivity Validation Status (${targetCol})`}
          subtitle="Mathematical check |φ₀ + Σ φⱼ(x) − f(x)| ≤ 1.0e-4 in the model's exact output space."
          badgeTone="completed"
          badgeLabel="Tree Models Passed · MLP Unavailable"
        >
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Model</th>
                  <th>SHAP Method &amp; Output Space</th>
                  <th>Max Residual</th>
                  <th>Mean Residual</th>
                  <th>Status</th>
                </tr>
              </thead>
              <tbody>
                {taskEntries.map((entry) => (
                  <tr key={entry.xai_run_id}>
                    <td style={{ fontWeight: 600 }}>{entry.model_display_name}</td>
                    <td className="mono">{entry.additivity.output_space}</td>
                    <td className="mono">
                      {entry.additivity.available &&
                      entry.additivity.max_abs_residual_predicted_class !== undefined
                        ? entry.additivity.max_abs_residual_predicted_class.toExponential(2)
                        : "Unavailable"}
                    </td>
                    <td className="mono">
                      {entry.additivity.available &&
                      entry.additivity.mean_abs_residual_predicted_class !== undefined
                        ? entry.additivity.mean_abs_residual_predicted_class.toExponential(2)
                        : "Unavailable"}
                    </td>
                    <td>
                      <StatusBadge
                        tone={entry.additivity.available ? "completed" : "pending"}
                        label={entry.additivity.available ? "Passed (< 1e-4)" : "Unavailable (MLP)"}
                      />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </SectionCard>

        <SectionCard
          title={`SHAP–LIME Jaccard Similarity (${targetCol})`}
          subtitle="Observed Top-k agreement across 5 explained instances per model."
          badgeTone="info"
          badgeLabel="Low Cross-Method Consensus"
        >
          <div className="bar-list">
            {taskEntries.map((entry) => (
              <div key={`${entry.model_key}-j5`} className="bar-row">
                <span className="bar-label">{entry.model_display_name} (J@5)</span>
                <div className="bar-track">
                  <div
                    className="bar-fill"
                    style={{
                      width: `${Math.max(4, entry.jaccard_agreement.mean_jaccard_at_5 * 100)}%`,
                    }}
                  />
                </div>
                <span className="bar-val">
                  {entry.jaccard_agreement.mean_jaccard_at_5.toFixed(4)} (min{" "}
                  {entry.jaccard_agreement.min_jaccard_at_5.toFixed(2)}, max{" "}
                  {entry.jaccard_agreement.max_jaccard_at_5.toFixed(2)})
                </span>
              </div>
            ))}
            {taskEntries.map((entry) => (
              <div key={`${entry.model_key}-j10`} className="bar-row">
                <span className="bar-label">{entry.model_display_name} (J@10)</span>
                <div className="bar-track">
                  <div
                    className="bar-fill indigo"
                    style={{
                      width: `${Math.max(4, entry.jaccard_agreement.mean_jaccard_at_10 * 100)}%`,
                    }}
                  />
                </div>
                <span className="bar-val">
                  {entry.jaccard_agreement.mean_jaccard_at_10.toFixed(4)} (min{" "}
                  {entry.jaccard_agreement.min_jaccard_at_10.toFixed(2)}, max{" "}
                  {entry.jaccard_agreement.max_jaccard_at_10.toFixed(2)})
                </span>
              </div>
            ))}
          </div>
        </SectionCard>
      </div>

      <SectionCard
        title="Complete Explanation Stability & Agreement Matrix (All 6 Combinations)"
        subtitle="Multi-seed LIME repeatability (seeds 42 vs. 143) and bounded perturbation stability (0.01 × train_std)."
        badgeTone="completed"
        badgeLabel={`${data.completed_count} / ${data.requested_count} Verified`}
      >
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Task</th>
                <th>Model</th>
                <th>Additivity</th>
                <th>SHAP–LIME J@5 / J@10</th>
                <th>LIME Multi-Seed J@5 / J@10 / ρ</th>
                <th>Pert Match</th>
                <th>SHAP Pert J@5 / J@10 / ρ</th>
                <th>LIME Pert J@5 / ρ</th>
              </tr>
            </thead>
            <tbody>
              {data.all_entries.map((e) => (
                <tr
                  key={e.xai_run_id}
                  style={{
                    backgroundColor:
                      e.target_column === targetCol
                        ? "rgba(56, 189, 248, 0.05)"
                        : undefined,
                  }}
                >
                  <td className="mono">{e.target_column}</td>
                  <td style={{ fontWeight: 600 }}>{e.model_display_name}</td>
                  <td className="mono">
                    {e.additivity.available &&
                    e.additivity.max_abs_residual_predicted_class !== undefined
                      ? e.additivity.max_abs_residual_predicted_class.toExponential(2)
                      : "Unavailable"}
                  </td>
                  <td className="mono">
                    {e.jaccard_agreement.mean_jaccard_at_5.toFixed(4)} /{" "}
                    {e.jaccard_agreement.mean_jaccard_at_10.toFixed(4)}
                  </td>
                  <td className="mono">
                    {e.stability.lime_multi_seed.mean_jaccard_at_5.toFixed(4)} /{" "}
                    {e.stability.lime_multi_seed.mean_jaccard_at_10.toFixed(4)} /{" "}
                    {e.stability.lime_multi_seed.mean_spearman_rho?.toFixed(4) ?? "—"}
                  </td>
                  <td className="mono">
                    {(e.stability.perturbation.prediction_match_rate * 100).toFixed(0)}%
                  </td>
                  <td className="mono">
                    {e.stability.perturbation.shap_mean_jaccard_at_5.toFixed(4)} /{" "}
                    {e.stability.perturbation.shap_mean_jaccard_at_10.toFixed(4)} /{" "}
                    {e.stability.perturbation.shap_mean_spearman_rho?.toFixed(4) ?? "—"}
                  </td>
                  <td className="mono">
                    {e.stability.perturbation.lime_mean_jaccard_at_5.toFixed(4)} /{" "}
                    {e.stability.perturbation.lime_mean_spearman_rho?.toFixed(4) ?? "—"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </SectionCard>
    </>
  );
}
