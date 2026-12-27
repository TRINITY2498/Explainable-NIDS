import { useCallback, useEffect, useState } from "react";
import { researchApi } from "../api/client";
import { ApiStatePanel } from "../components/ApiStatePanel";
import { MetricCard } from "../components/MetricCard";
import { SectionCard } from "../components/SectionCard";
import { StatusBadge } from "../components/StatusBadge";
import type { ApiOverviewResponse, ApiTargetColumn } from "../types/api";
import type { LabelFormulation } from "../types/research";

interface OverviewPageProps {
  formulation: LabelFormulation;
}

function toTarget(f: LabelFormulation): ApiTargetColumn {
  return f === "15_class" ? "label_15" : "label_9";
}

export function OverviewPage({ formulation }: OverviewPageProps) {
  const [data, setData] = useState<ApiOverviewResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [retryNonce, setRetryNonce] = useState(0);

  const retry = useCallback(() => setRetryNonce((n) => n + 1), []);

  useEffect(() => {
    const controller = new AbortController();
    setLoading(true);
    setError(null);
    researchApi
      .getOverview(controller.signal)
      .then((res) => setData(res))
      .catch((err: unknown) => {
        if (err instanceof DOMException && err.name === "AbortError") return;
        setError(err instanceof Error ? err.message : "Failed to load overview.");
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false);
      });
    return () => controller.abort();
  }, [retryNonce]);

  if (loading || error || !data) {
    return (
      <ApiStatePanel
        loading={loading}
        error={error}
        onRetry={retry}
        title="Overview"
      />
    );
  }

  const targetCol = toTarget(formulation);
  const activeSplit = data.splits[targetCol];

  return (
    <>
      <SectionCard
        title="ML-Based Network Intrusion Detection with Explainable AI"
        subtitle={`${data.service_name} — offline evaluation of CICIDS2017 M1–M4 artifacts.`}
        badgeTone="completed"
        badgeLabel={`Active Task: ${targetCol} (${formulation === "15_class" ? "15 Classes" : "9 Families"})`}
      >
        <div className="kv-grid">
          <div className="kv-item">
            <div className="kv-key">Canonical Dataset Release</div>
            <div className="kv-val mono">{data.canonical_release}</div>
          </div>
          <div className="kv-item">
            <div className="kv-key">Active M1C Cleaning Run</div>
            <div className="kv-val mono">{data.active_cleaning_run_id}</div>
          </div>
          <div className="kv-item">
            <div className="kv-key">Active M2A Split Run ({targetCol})</div>
            <div className="kv-val mono">
              {activeSplit.split_run_id} ({activeSplit.row_counts.train_rows.toLocaleString()} /{" "}
              {activeSplit.row_counts.test_rows.toLocaleString()})
            </div>
          </div>
          <div className="kv-item">
            <div className="kv-key">Snapshot Consistency</div>
            <div className="kv-val mono">
              {data.snapshot.status} ({data.snapshot.path})
            </div>
          </div>
        </div>
      </SectionCard>

      <div className="grid-4">
        <MetricCard
          label="Audited & Cleaned Rows"
          value={data.audited_rows.toLocaleString()}
          caption={`${data.file_count} CSVs · ${data.unmapped_labels} unmapped labels`}
        />
        <MetricCard
          label="M3 Subset Models Trained"
          value={`${data.models_completed} / ${data.models_expected}`}
          caption="Class-capped (2,000 train / 500 test max/class)"
        />
        <MetricCard
          label="M4 Bounded XAI Runs"
          value={`${data.xai_completed} / ${data.xai_expected}`}
          caption="5 class-diverse test instances per model/task"
        />
        <MetricCard
          label="Full-Scale M2B Real Fit"
          value="Pending"
          caption="Synthetically tested · 864.88 MiB available RAM during check"
        />
      </div>

      <div className="grid-asymmetric">
        <SectionCard
          title="Research Pipeline Stages (M1–M4)"
          subtitle="Live status computed by Local Explainable-NIDS Research Backend."
          badgeTone="completed"
          badgeLabel="Live API Response"
        >
          <div className="stage-list">
            {data.pipeline_stages.map((stage) => (
              <div key={stage.id} className="stage-row">
                <div className="stage-left">
                  <span className="stage-code">{stage.milestone}</span>
                  <div>
                    <p className="stage-title">{stage.title}</p>
                    <p className="stage-summary">{stage.summary}</p>
                  </div>
                </div>
                <StatusBadge tone={stage.status} label={stage.status_label} />
              </div>
            ))}
          </div>
        </SectionCard>

        <div style={{ display: "flex", flexDirection: "column", gap: "16px" }}>
          <SectionCard
            title="M1C & M2 Schema Contract"
            subtitle="Verified feature separation and split row invariants."
            badgeTone="completed"
            badgeLabel={`${data.model_feature_count} float32 Features`}
          >
            <div className="kv-grid">
              <div className="kv-item">
                <div className="kv-key">float32 Overflows</div>
                <div className="kv-val mono">{data.float32_overflows}</div>
              </div>
              <div className="kv-item">
                <div className="kv-key">Lineage Overlap ({targetCol})</div>
                <div className="kv-val mono">
                  {activeSplit.row_counts.lineage_overlap_count} (row-level only)
                </div>
              </div>
            </div>
            <div className="chip-list">
              <span className="schema-chip">
                features: {data.schema_groups.model_feature_columns.length} float32
              </span>
              <span className="schema-chip">
                targets: {data.schema_groups.target_columns.join(", ")}
              </span>
              <span className="schema-chip">
                lineage: {data.schema_groups.lineage_columns.join(", ")}
              </span>
              <span className="schema-chip">
                metadata: {data.schema_groups.metadata_columns.join(", ")}
              </span>
            </div>
          </SectionCard>

          <SectionCard
            title="Explicit Research Disclosures"
            subtitle="Scope and computational boundaries reported by backend."
            badgeTone="pending"
            badgeLabel="Limitations"
          >
            {data.limitations.map((item) => (
              <div key={item} className="note-callout">
                {item}
              </div>
            ))}
          </SectionCard>
        </div>
      </div>
    </>
  );
}
