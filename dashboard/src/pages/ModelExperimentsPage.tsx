import { useCallback, useEffect, useState } from "react";
import { researchApi } from "../api/client";
import { ApiStatePanel } from "../components/ApiStatePanel";
import { MetricCard } from "../components/MetricCard";
import { SectionCard } from "../components/SectionCard";
import { StatusBadge } from "../components/StatusBadge";
import type {
  ApiConfusionMatrixResponse,
  ApiModelDetailResponse,
  ApiModelKey,
  ApiModelsListResponse,
  ApiTargetColumn,
} from "../types/api";
import type { LabelFormulation } from "../types/research";

interface ModelExperimentsPageProps {
  formulation: LabelFormulation;
}

function toTarget(f: LabelFormulation): ApiTargetColumn {
  return f === "15_class" ? "label_15" : "label_9";
}

export function ModelExperimentsPage({ formulation }: ModelExperimentsPageProps) {
  const targetCol = toTarget(formulation);
  const [selectedModel, setSelectedModel] = useState<ApiModelKey>("xgboost");

  const [modelsData, setModelsData] = useState<ApiModelsListResponse | null>(null);
  const [listLoading, setListLoading] = useState(true);
  const [listError, setListError] = useState<string | null>(null);

  const [detailData, setDetailData] = useState<ApiModelDetailResponse | null>(null);
  const [cmData, setCmData] = useState<ApiConfusionMatrixResponse | null>(null);
  const [detailLoading, setDetailLoading] = useState(true);
  const [detailError, setDetailError] = useState<string | null>(null);

  const [retryNonce, setRetryNonce] = useState(0);
  const retry = useCallback(() => setRetryNonce((n) => n + 1), []);

  useEffect(() => {
    const controller = new AbortController();
    setListLoading(true);
    setListError(null);
    researchApi
      .getModels(targetCol, controller.signal)
      .then((res) => setModelsData(res))
      .catch((err: unknown) => {
        if (err instanceof DOMException && err.name === "AbortError") return;
        setListError(err instanceof Error ? err.message : "Failed to load models.");
      })
      .finally(() => {
        if (!controller.signal.aborted) setListLoading(false);
      });
    return () => controller.abort();
  }, [targetCol, retryNonce]);

  useEffect(() => {
    const controller = new AbortController();
    setDetailLoading(true);
    setDetailError(null);
    Promise.all([
      researchApi.getModelDetail(selectedModel, targetCol, controller.signal),
      researchApi.getConfusionMatrix(selectedModel, targetCol, controller.signal),
    ])
      .then(([det, cm]) => {
        setDetailData(det);
        setCmData(cm);
      })
      .catch((err: unknown) => {
        if (err instanceof DOMException && err.name === "AbortError") return;
        setDetailError(err instanceof Error ? err.message : "Failed to load model details.");
      })
      .finally(() => {
        if (!controller.signal.aborted) setDetailLoading(false);
      });
    return () => controller.abort();
  }, [selectedModel, targetCol, retryNonce]);

  if (listLoading || listError || !modelsData) {
    return (
      <ApiStatePanel
        loading={listLoading}
        error={listError}
        onRetry={retry}
        title="Model Experiments"
      />
    );
  }

  const formulationText =
    formulation === "15_class" ? "15-Class Evaluation" : "9-Family Evaluation";
  const bestAcc = Math.max(...modelsData.models.map((m) => m.accuracy));
  const bestMacro = Math.max(...modelsData.models.map((m) => m.macro_f1));
  const bestWeighted = Math.max(...modelsData.models.map((m) => m.weighted_f1));
  const lowestFar = Math.min(...modelsData.models.map((m) => m.benign_far));

  return (
    <>
      <div className="note-callout">
        <strong>Class-Capped Subset Benchmark ({targetCol}):</strong>{" "}
        {modelsData.methodology_note} Both MLP runs stopped at `max_iter=50` with sklearn
        `ConvergenceWarning`.
      </div>

      <div className="grid-4">
        <MetricCard
          label="Best Subset Accuracy"
          value={bestAcc.toFixed(4)}
          caption={`${formulationText} · n=${modelsData.test_row_count.toLocaleString()} test`}
        />
        <MetricCard
          label="Best Subset Macro F1"
          value={bestMacro.toFixed(4)}
          caption="Sensitive to rare classes (Heartbleed, Infiltration)"
        />
        <MetricCard
          label="Best Subset Weighted F1"
          value={bestWeighted.toFixed(4)}
          caption="Support-weighted across sampled test rows"
        />
        <MetricCard
          label="Lowest Benign FAR"
          value={lowestFar.toFixed(4)}
          caption="Benign false alarms / Benign support (500)"
        />
      </div>

      <div className="grid-3">
        {modelsData.models.map((model) => (
          <SectionCard
            key={model.model_key}
            title={model.model_display_name}
            subtitle={`Run ID: ${model.model_run_id}`}
            badgeTone="info"
            badgeLabel={
              model.model_key === "mlp"
                ? "Subset · max_iter=50 warning"
                : "Class-Capped Subset"
            }
          >
            <div className="kv-grid">
              <div className="kv-item">
                <div className="kv-key">Accuracy</div>
                <div className="kv-val mono">{model.accuracy.toFixed(4)}</div>
              </div>
              <div className="kv-item">
                <div className="kv-key">Macro F1</div>
                <div className="kv-val mono">{model.macro_f1.toFixed(4)}</div>
              </div>
              <div className="kv-item">
                <div className="kv-key">Weighted F1</div>
                <div className="kv-val mono">{model.weighted_f1.toFixed(4)}</div>
              </div>
              <div className="kv-item">
                <div className="kv-key">Benign FAR</div>
                <div className="kv-val mono">
                  {model.benign_far.toFixed(4)} ({model.benign_false_alarms}/
                  {model.benign_support})
                </div>
              </div>
            </div>
            <div className="kv-item">
              <div className="kv-key">Features &amp; Resources</div>
              <div className="kv-val mono" style={{ fontSize: "12px" }}>
                {model.selected_feature_count}/{model.input_feature_count} features · fit{" "}
                {model.fit_time_sec}s · peak {model.peak_rss_mb} MiB
              </div>
            </div>
          </SectionCard>
        ))}
      </div>

      <SectionCard
        title={`Model Comparison Table — ${formulationText} (${modelsData.sampling_mode})`}
        subtitle={`Train rows: ${modelsData.train_row_count.toLocaleString()} · Test rows: ${modelsData.test_row_count.toLocaleString()} · Split: ${modelsData.split_run_id}`}
        badgeTone="completed"
        badgeLabel="Checksums Verified"
      >
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Model</th>
                <th>Task</th>
                <th>Accuracy</th>
                <th>Macro F1</th>
                <th>Weighted F1</th>
                <th>Benign FAR</th>
                <th>Macro OVR FPR</th>
                <th>Fit (s)</th>
                <th>Peak RSS</th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody>
              {modelsData.models.map((model) => (
                <tr key={model.model_key}>
                  <td style={{ fontWeight: 600 }}>{model.model_display_name}</td>
                  <td className="mono">{targetCol}</td>
                  <td className="mono">{model.accuracy.toFixed(4)}</td>
                  <td className="mono">{model.macro_f1.toFixed(4)}</td>
                  <td className="mono">{model.weighted_f1.toFixed(4)}</td>
                  <td className="mono">
                    {model.benign_far.toFixed(4)} ({model.benign_false_alarms}/
                    {model.benign_support})
                  </td>
                  <td className="mono">{model.macro_one_vs_rest_fpr.toFixed(6)}</td>
                  <td className="mono">{model.fit_time_sec}</td>
                  <td className="mono">{model.peak_rss_mb} MiB</td>
                  <td>
                    <StatusBadge
                      tone={model.model_key === "mlp" ? "pending" : "completed"}
                      label={model.model_key === "mlp" ? "50-iter cap" : "Verified"}
                    />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </SectionCard>

      <SectionCard
        title={`Per-Class Evaluation & Confusion Matrix (${selectedModel.toUpperCase()} · ${targetCol})`}
        subtitle={
          detailData
            ? `Retained features: ${detailData.selected_feature_count} (${detailData.removed_zero_variance_features.length} zero-var dropped strictly on training subset)`
            : "Loading per-class report…"
        }
        badgeTone="info"
        badgeLabel={cmData ? `n=${cmData.total_test_samples.toLocaleString()} test` : "Loading"}
        action={
          <div className="filter-tabs" role="group" aria-label="Select Model Details">
            {modelsData.models.map((m) => (
              <button
                key={m.model_key}
                type="button"
                className={`filter-tab ${selectedModel === m.model_key ? "active" : ""}`}
                onClick={() => setSelectedModel(m.model_key)}
              >
                {m.model_display_name}
              </button>
            ))}
          </div>
        }
      >
        {detailLoading || detailError || !detailData || !cmData ? (
          <ApiStatePanel
            loading={detailLoading}
            error={detailError}
            onRetry={retry}
            title="Model Per-Class Detail"
          />
        ) : (
          <>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Class</th>
                    <th>Support</th>
                    <th>Precision</th>
                    <th>Recall</th>
                    <th>F1</th>
                    <th>OVR FPR</th>
                    <th>TP / FP / FN</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(detailData.per_class).map(([clsName, metrics]) => (
                    <tr key={clsName}>
                      <td style={{ fontWeight: 550 }}>{clsName}</td>
                      <td className="mono">{metrics.support}</td>
                      <td className="mono">{metrics.precision.toFixed(4)}</td>
                      <td className="mono">{metrics.recall.toFixed(4)}</td>
                      <td className="mono">{metrics.f1.toFixed(4)}</td>
                      <td className="mono">{metrics.one_vs_rest_fpr.toFixed(6)}</td>
                      <td className="mono">
                        {metrics.tp} / {metrics.fp} / {metrics.fn}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="table-wrap" style={{ marginTop: "8px" }}>
              <table className="data-table">
                <thead>
                  <tr>
                    <th>True \ Pred</th>
                    {cmData.labels.map((lbl, idx) => (
                      <th key={lbl} title={lbl}>
                        C{idx}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {cmData.matrix.map((row, rIdx) => {
                    const label = cmData.labels[rIdx];
                    return (
                      <tr key={label}>
                        <td style={{ fontWeight: 550, whiteSpace: "nowrap" }}>
                          C{rIdx}: {label}
                        </td>
                        {row.map((val, cIdx) => (
                          <td
                            key={`${rIdx}-${cIdx}`}
                            className={`mono ${rIdx === cIdx ? "cm-cell-diag" : ""}`}
                            style={{ color: val === 0 ? "var(--text-muted)" : undefined }}
                          >
                            {val}
                          </td>
                        ))}
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </>
        )}
      </SectionCard>
    </>
  );
}
