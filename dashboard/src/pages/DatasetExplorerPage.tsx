import { EmptyStatePanel } from "../components/EmptyStatePanel";
import { MetricCard } from "../components/MetricCard";
import { SectionCard } from "../components/SectionCard";
import { StatusBadge } from "../components/StatusBadge";
import type { DashboardDataContract, LabelFormulation } from "../types/research";

interface DatasetExplorerPageProps {
  data: DashboardDataContract;
  formulation: LabelFormulation;
}

export function DatasetExplorerPage({
  data,
  formulation,
}: DatasetExplorerPageProps) {
  const family9Names = Array.from(
    new Set(data.labelTaxonomy.map((entry) => entry.family9))
  );

  return (
    <>
      <div className="grid-4">
        <MetricCard
          label="Expected Source CSVs"
          value="8 files"
          caption="CICIDS2017 MachineLearningCVE"
        />
        <MetricCard
          label="Total Audited Rows"
          value={null}
          caption="Awaiting data_audit_report.json"
        />
        <MetricCard
          label="Retained float32 Features"
          value={null}
          caption="Awaiting cleaning_manifest.json"
        />
        <MetricCard
          label="Unmapped Raw Labels"
          value={null}
          caption="Zero silent drops policy enforced"
        />
      </div>

      <SectionCard
        title="CICIDS2017 Canonical Dataset Files"
        subtitle="Expected eight MachineLearningCVE CSV files placed in data/raw/."
        badgeTone="pending"
        badgeLabel="Awaiting validated data"
      >
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Expected Filename</th>
                <th>Expected Traffic Coverage</th>
                <th>Audit Status</th>
                <th>Parquet Export</th>
                <th>Row Count</th>
              </tr>
            </thead>
            <tbody>
              {data.datasetFiles.map((file) => (
                <tr key={file.filename}>
                  <td className="mono">{file.filename}</td>
                  <td style={{ color: "var(--text-secondary)" }}>
                    {file.expectedCoverage}
                  </td>
                  <td>
                    <StatusBadge tone={file.auditStatus} label={file.auditLabel} />
                  </td>
                  <td style={{ color: "var(--text-muted)" }}>{file.cleaningLabel}</td>
                  <td className="mono" style={{ color: "var(--text-muted)" }}>
                    {file.rowCount === null ? "—" : file.rowCount.toLocaleString()}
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
          subtitle="Rare classes (Heartbleed, Infiltration, Web Attack - Sql Injection) are explicitly preserved."
          badgeTone="disconnected"
          badgeLabel="No counts loaded"
        >
          <EmptyStatePanel
            title="Awaiting validated label counts"
            description="Class frequencies are intentionally unpopulated until real data_audit_report.json and cleaning_summary.json outputs are connected."
            contractHint="reports/tables/data_audit_report.json → labels"
            variant="chart"
          />
          <div>
            <div className="kv-key" style={{ marginBottom: "8px" }}>
              {formulation === "15_class"
                ? "Registered Canonical 15 Classes"
                : "Registered 9 Broader Families"}
            </div>
            <div className="chip-list">
              {formulation === "15_class"
                ? data.labelTaxonomy.map((lbl) => (
                    <span key={lbl.canonical15} className="schema-chip">
                      {lbl.canonical15}
                      {lbl.isRareClass ? " (rare)" : ""}: —
                    </span>
                  ))
                : family9Names.map((fam) => (
                    <span key={fam} className="schema-chip">
                      {fam}: —
                    </span>
                  ))}
            </div>
          </div>
        </SectionCard>

        <div style={{ display: "flex", flexDirection: "column", gap: "16px" }}>
          <SectionCard
            title="Data-Quality Audit Report"
            subtitle="Structural & numeric integrity checks recorded without silent repair."
            badgeTone="pending"
            badgeLabel="Awaiting validated data"
          >
            <div className="kv-grid">
              <div className="kv-item">
                <div className="kv-key">Fwd Header Length Check</div>
                <div className="kv-val mono">—</div>
              </div>
              <div className="kv-item">
                <div className="kv-key">Columns with ±inf</div>
                <div className="kv-val mono">—</div>
              </div>
              <div className="kv-item">
                <div className="kv-key">Suspicious Negative Cols</div>
                <div className="kv-val mono">—</div>
              </div>
              <div className="kv-item">
                <div className="kv-key">Constant Candidates (Obs.)</div>
                <div className="kv-val mono">—</div>
              </div>
              <div className="kv-item">
                <div className="kv-key">float32 Max Abs Loss</div>
                <div className="kv-val mono">—</div>
              </div>
              <div className="kv-item">
                <div className="kv-key">Audit Peak RSS (psutil)</div>
                <div className="kv-val mono">—</div>
              </div>
            </div>
          </SectionCard>

          <SectionCard
            title="Duplicate & Missing-Value Analysis"
            subtitle="Separates exact raw-record duplicates from model feature-vector duplicates."
            badgeTone="disconnected"
            badgeLabel="Backend not connected"
          >
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Duplicate / Missing Category</th>
                    <th>Scope</th>
                    <th>Count</th>
                  </tr>
                </thead>
                <tbody>
                  <tr>
                    <td>Exact Raw-Record Duplicates</td>
                    <td style={{ color: "var(--text-secondary)" }}>Global (verified)</td>
                    <td className="mono" style={{ color: "var(--text-muted)" }}>—</td>
                  </tr>
                  <tr>
                    <td>Model Feature-Vector Duplicates</td>
                    <td style={{ color: "var(--text-secondary)" }}>Matching label</td>
                    <td className="mono" style={{ color: "var(--text-muted)" }}>—</td>
                  </tr>
                  <tr>
                    <td>Conflicting-Label Feature Groups</td>
                    <td style={{ color: "var(--text-secondary)" }}>≥2 labels</td>
                    <td className="mono" style={{ color: "var(--text-muted)" }}>—</td>
                  </tr>
                  <tr>
                    <td>Original NaN + ±inf → NaN</td>
                    <td style={{ color: "var(--text-secondary)" }}>No imputation</td>
                    <td className="mono" style={{ color: "var(--text-muted)" }}>—</td>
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
