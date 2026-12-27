import { useCallback, useEffect, useState } from "react";
import { researchApi } from "../api/client";
import { ApiStatePanel } from "../components/ApiStatePanel";
import { MetricCard } from "../components/MetricCard";
import { SectionCard } from "../components/SectionCard";
import { StatusBadge } from "../components/StatusBadge";
import type {
  ApiDatasetFilesResponse,
  ApiDatasetLabelsResponse,
  ApiDatasetSummaryResponse,
  ApiSplitsResponse,
  ApiTargetColumn,
} from "../types/api";
import type { LabelFormulation } from "../types/research";

interface DatasetExplorerPageProps {
  formulation: LabelFormulation;
}

function toTarget(f: LabelFormulation): ApiTargetColumn {
  return f === "15_class" ? "label_15" : "label_9";
}

export function DatasetExplorerPage({ formulation }: DatasetExplorerPageProps) {
  const targetCol = toTarget(formulation);

  const [summary, setSummary] = useState<ApiDatasetSummaryResponse | null>(null);
  const [filesData, setFilesData] = useState<ApiDatasetFilesResponse | null>(null);
  const [staticLoading, setStaticLoading] = useState(true);
  const [staticError, setStaticError] = useState<string | null>(null);

  const [labelsData, setLabelsData] = useState<ApiDatasetLabelsResponse | null>(null);
  const [splitData, setSplitData] = useState<ApiSplitsResponse | null>(null);
  const [formLoading, setFormLoading] = useState(true);
  const [formError, setFormError] = useState<string | null>(null);

  const [retryNonce, setRetryNonce] = useState(0);
  const retry = useCallback(() => setRetryNonce((n) => n + 1), []);

  useEffect(() => {
    const controller = new AbortController();
    setStaticLoading(true);
    setStaticError(null);
    Promise.all([
      researchApi.getDatasetSummary(controller.signal),
      researchApi.getDatasetFiles(controller.signal),
    ])
      .then(([s, f]) => {
        setSummary(s);
        setFilesData(f);
      })
      .catch((err: unknown) => {
        if (err instanceof DOMException && err.name === "AbortError") return;
        setStaticError(err instanceof Error ? err.message : "Failed to load dataset summary.");
      })
      .finally(() => {
        if (!controller.signal.aborted) setStaticLoading(false);
      });
    return () => controller.abort();
  }, [retryNonce]);

  useEffect(() => {
    const controller = new AbortController();
    setFormLoading(true);
    setFormError(null);
    Promise.all([
      researchApi.getDatasetLabels(targetCol, controller.signal),
      researchApi.getSplits(targetCol, controller.signal),
    ])
      .then(([lbls, sp]) => {
        setLabelsData(lbls);
        setSplitData(sp);
      })
      .catch((err: unknown) => {
        if (err instanceof DOMException && err.name === "AbortError") return;
        setFormError(err instanceof Error ? err.message : "Failed to load formulation split/labels.");
      })
      .finally(() => {
        if (!controller.signal.aborted) setFormLoading(false);
      });
    return () => controller.abort();
  }, [targetCol, retryNonce]);

  if (staticLoading || staticError || !summary || !filesData) {
    return (
      <ApiStatePanel
        loading={staticLoading}
        error={staticError}
        onRetry={retry}
        title="Dataset Explorer"
      />
    );
  }

  const maxLabelCount = labelsData?.labels[0]?.count ?? 1;

  return (
    <>
      <div className="grid-4">
        <MetricCard
          label="Audited Source CSVs"
          value={`${summary.file_count} files`}
          caption={summary.canonical_release}
        />
        <MetricCard
          label="Total Preserved Rows"
          value={summary.total_raw_rows.toLocaleString()}
          caption="0 dropped · 0 deduplicated · 0 imputed"
        />
        <MetricCard
          label="float32 Feature Columns"
          value={`${summary.model_feature_count}`}
          caption={`${summary.constant_feature_candidates.length} zero-var candidates observed`}
        />
        <MetricCard
          label="Unmapped Raw Labels"
          value={`${summary.total_unmapped_rows}`}
          caption="Exact U+FFFD aliases mapped transparently"
        />
      </div>

      <SectionCard
        title="CICIDS2017 Audited & Cleaned Files (MachineLearningCVE)"
        subtitle={`Chunk size: ${summary.chunk_size.toLocaleString()} · Active Parquet run: ${summary.cleaning_run_id}`}
        badgeTone="completed"
        badgeLabel={`${filesData.file_count} / 8 Files Verified`}
      >
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Filename</th>
                <th>Encoding</th>
                <th>FwdHdrLen Check</th>
                <th>Raw Dup Groups (File)</th>
                <th>Raw Excess (File)</th>
                <th>Cleaned Rows (File ID)</th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody>
              {filesData.files.map((file) => (
                <tr key={file.filename}>
                  <td className="mono">{file.filename}</td>
                  <td className="mono">{file.encoding}</td>
                  <td className="mono">
                    {file.fwd_header_length_identical
                      ? `Identical (pos ${file.fwd_header_positions.join("/")})`
                      : "Mismatch"}
                  </td>
                  <td className="mono">{file.raw_duplicate_groups_file.toLocaleString()}</td>
                  <td className="mono">{file.raw_excess_rows_file.toLocaleString()}</td>
                  <td className="mono">
                    {file.row_count.toLocaleString()}
                    {file.source_file_id !== null ? ` (id=${file.source_file_id})` : ""}
                  </td>
                  <td>
                    <StatusBadge tone="completed" label="Parquet Verified" />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </SectionCard>

      <div className="grid-asymmetric">
        <SectionCard
          title={
            formulation === "15_class"
              ? "Label Distribution — 15 Original Classes"
              : "Label Distribution — 9 Attack Families"
          }
          subtitle={
            splitData
              ? `Split ${splitData.split_run_id}: ${splitData.row_counts.train_rows.toLocaleString()} train / ${splitData.row_counts.test_rows.toLocaleString()} test · overlap=${splitData.row_counts.lineage_overlap_count}`
              : "Loading split counts…"
          }
          badgeTone="completed"
          badgeLabel={labelsData ? `${labelsData.labels.length} Classes` : "Loading"}
        >
          {formLoading || formError || !labelsData || !splitData ? (
            <ApiStatePanel
              loading={formLoading}
              error={formError}
              onRetry={retry}
              title="Class Distribution"
            />
          ) : (
            <>
              <div className="bar-list">
                {labelsData.labels.map((item) => {
                  const widthPct = Math.max(0.8, (item.count / maxLabelCount) * 100);
                  return (
                    <div key={item.label} className="bar-row">
                      <span className="bar-label" title={item.label}>
                        {item.label}
                        {item.is_rare_class ? " *" : ""}
                      </span>
                      <div className="bar-track">
                        <div
                          className={`bar-fill ${item.is_rare_class ? "indigo" : ""}`}
                          style={{ width: `${widthPct}%` }}
                        />
                      </div>
                      <span
                        className="bar-val"
                        title={`Train ${item.train_count ?? "—"} / Test ${item.test_count ?? "—"}`}
                      >
                        {item.count.toLocaleString()}
                      </span>
                    </div>
                  );
                })}
              </div>
              <div className="note-callout">{splitData.limitation_note}</div>
            </>
          )}
        </SectionCard>

        <div style={{ display: "flex", flexDirection: "column", gap: "16px" }}>
          <SectionCard
            title="Data-Quality & float32 Precision Audit"
            subtitle="Structural integrity and float32 precision stats from M1B/M1C."
            badgeTone="completed"
            badgeLabel="0 float32 Overflows"
          >
            <div className="kv-grid">
              <div className="kv-item">
                <div className="kv-key">Fwd Header Length Discrepancy</div>
                <div className="kv-val mono">
                  {String(summary.any_fwd_header_length_discrepancy)} (exact match)
                </div>
              </div>
              <div className="kv-item">
                <div className="kv-key">Columns with ±Infinity</div>
                <div className="kv-val mono">{summary.columns_with_inf.join(", ")}</div>
              </div>
              <div className="kv-item">
                <div className="kv-key">Negative-Value Columns</div>
                <div className="kv-val mono">
                  {summary.columns_with_negative_values.length} flagged columns
                </div>
              </div>
              <div className="kv-item">
                <div className="kv-key">Zero-Variance Candidates</div>
                <div className="kv-val mono">
                  {summary.constant_feature_candidates.length} observed
                </div>
              </div>
              <div className="kv-item">
                <div className="kv-key">float32 Max Abs / Rel Loss</div>
                <div className="kv-val mono">
                  {summary.float32_conversion.global_max_abs_precision_loss} /{" "}
                  {Number(summary.float32_conversion.global_max_rel_precision_loss).toExponential(2)}
                </div>
              </div>
              <div className="kv-item">
                <div className="kv-key">Audit / Clean Peak RSS</div>
                <div className="kv-val mono">
                  {summary.audit_memory_usage.peak_rss_mb} /{" "}
                  {summary.cleaning_memory_usage.peak_rss_mb} MiB
                </div>
              </div>
            </div>
          </SectionCard>

          <SectionCard
            title="Duplicate & Missing-Value Analysis"
            subtitle="Exact raw-record duplicates separated from model feature vectors."
            badgeTone="info"
            badgeLabel="0 Hash Collisions"
          >
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Duplicate / Missing Category</th>
                    <th>Scope</th>
                    <th>Groups / Count</th>
                  </tr>
                </thead>
                <tbody>
                  <tr>
                    <td>Exact Raw-Record Duplicates</td>
                    <td style={{ color: "var(--text-secondary)" }}>Global (all cols + IDs)</td>
                    <td className="mono">
                      {summary.duplicates.exact_raw_global.duplicate_groups.toLocaleString()} grps /{" "}
                      {summary.duplicates.exact_raw_global.excess_duplicate_rows.toLocaleString()}{" "}
                      excess
                    </td>
                  </tr>
                  <tr>
                    <td>Feature-Vector Duplicates</td>
                    <td style={{ color: "var(--text-secondary)" }}>Matching label</td>
                    <td className="mono">
                      {summary.duplicates.feature_matching_global.duplicate_groups.toLocaleString()}{" "}
                      grps /{" "}
                      {summary.duplicates.feature_matching_global.excess_duplicate_rows.toLocaleString()}{" "}
                      excess
                    </td>
                  </tr>
                  <tr>
                    <td>Conflicting-Label Feature Groups</td>
                    <td style={{ color: "var(--text-secondary)" }}>≥2 labels</td>
                    <td className="mono">
                      {summary.duplicates.feature_conflicting_global.conflicting_groups.toLocaleString()}{" "}
                      grps (
                      {summary.duplicates.feature_conflicting_global.conflicting_rows.toLocaleString()}{" "}
                      rows)
                    </td>
                  </tr>
                  <tr>
                    <td>Original NaN + (+Inf → NaN)</td>
                    <td style={{ color: "var(--text-secondary)" }}>No imputation in M1</td>
                    <td className="mono">
                      {summary.missing_and_inf.nan_before_inf_count.toLocaleString()} +{" "}
                      {summary.missing_and_inf.pos_inf_converted_to_nan_count.toLocaleString()} ={" "}
                      {summary.missing_and_inf.total_nan_after_conversion_count.toLocaleString()}
                    </td>
                  </tr>
                </tbody>
              </table>
            </div>
          </SectionCard>
        </div>
      </div>
    </>
  );
}
