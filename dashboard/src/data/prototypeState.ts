import verifiedSnapshotJson from "./verifiedSnapshot.json";
import type {
  LabelFormulation,
  PipelineStage,
  ResearchReportArtifact,
  TargetColumn,
  VerifiedExperimentSnapshot,
} from "../types/research";

export const VERIFIED_SNAPSHOT =
  verifiedSnapshotJson as unknown as VerifiedExperimentSnapshot;

export function formulationToTargetColumn(formulation: LabelFormulation): TargetColumn {
  return formulation === "15_class" ? "label_15" : "label_9";
}

export const PIPELINE_STAGES: PipelineStage[] = [
  {
    id: "m1",
    milestone: "M1A–M1C",
    title: "Full-Dataset Audit & float32 Parquet Cleaning",
    summary: `Verified ${VERIFIED_SNAPSHOT.audit.totalRows.toLocaleString()} CICIDS2017 rows across ${VERIFIED_SNAPSHOT.audit.fileCount} CSVs (${VERIFIED_SNAPSHOT.cleaning.activeRunId}, 0 unmapped labels, 0 float32 overflows).`,
    status: "completed",
    statusLabel: "Full Dataset Validated",
  },
  {
    id: "m2a",
    milestone: "M2A",
    title: "Deterministic Stratified 80:20 Baseline Splits",
    summary: `Validated label_15 (${VERIFIED_SNAPSHOT.splits.label_15.splitRunId}) & label_9 (${VERIFIED_SNAPSHOT.splits.label_9.splitRunId}): 2,264,594 train / 566,149 test, 0 row-lineage overlap.`,
    status: "completed",
    statusLabel: "Full Dataset Validated",
  },
  {
    id: "m2b",
    milestone: "M2B",
    title: "Leakage-Safe Tree & MLP Preprocessing Pipelines",
    summary:
      "Implemented and tested on synthetic fixtures + M1C schema checks. Real 2,264,594-row full-scale preprocessing fit & duplicate-group leakage analysis remain pending (864.88 MiB available RAM during verification).",
    status: "pending",
    statusLabel: "Partially Validated",
  },
  {
    id: "m3",
    milestone: "M3",
    title: "RF, XGBoost & MLP Training & Evaluation (6 Runs)",
    summary: `Trained & verified on deterministic class-capped subsets (2,000 train / 500 test max per class; MLP convergence warning at max_iter=50). Not full-dataset benchmarks.`,
    status: "info",
    statusLabel: "Subset Executed (6/6)",
  },
  {
    id: "m4",
    milestone: "M4",
    title: "TreeSHAP, PermutationSHAP, LIME & Quality Suite (6 Runs)",
    summary: `Bounded XAI evaluated on ${VERIFIED_SNAPSHOT.xai.entries[0]?.explainedInstanceCount ?? 5} class-diverse test instances per model/task: TreeSHAP additivity passed, MLP marked unavailable, SHAP–LIME Jaccard & stability measured.`,
    status: "info",
    statusLabel: "Bounded XAI (6/6)",
  },
];

export const VERIFIED_REPORT_ARTIFACTS: ResearchReportArtifact[] = [
  {
    id: "audit-report",
    category: "audit",
    title: "CICIDS2017 Full-Dataset Audit Report",
    expectedPath: "reports/tables/data_audit_report.{json,md}",
    format: "JSON / MD",
    milestone: "M1B",
    status: "completed",
    statusLabel: "Verified in Snapshot",
    description:
      "Canonical provenance, two-concept duplicate verification (0 hash collisions), ±inf/NaN totals, and psutil RSS.",
    keyFacts: [
      `${VERIFIED_SNAPSHOT.audit.totalRows.toLocaleString()} total rows across ${VERIFIED_SNAPSHOT.audit.fileCount} files`,
      `${VERIFIED_SNAPSHOT.audit.duplicates.exactRawGlobal.groups.toLocaleString()} exact raw dup groups (${VERIFIED_SNAPSHOT.audit.duplicates.exactRawGlobal.excessRows.toLocaleString()} excess)`,
      `${VERIFIED_SNAPSHOT.audit.duplicates.featureConflictingGlobal.groups} conflicting feature groups (${VERIFIED_SNAPSHOT.audit.duplicates.featureConflictingGlobal.rows.toLocaleString()} rows)`,
    ],
  },
  {
    id: "cleaning-summary",
    category: "cleaning",
    title: "Streaming float32 Cleaning Manifest & Summary",
    expectedPath: "reports/tables/cleaning_summary.{json,md} · data/processed/CURRENT_RUN.json",
    format: "JSON / MD",
    milestone: "M1C",
    status: "completed",
    statusLabel: "Verified in Snapshot",
    description:
      "Row-preserving float32 Parquet export with explicit 4-group schema contract and zero imputation.",
    keyFacts: [
      `Run ID: ${VERIFIED_SNAPSHOT.cleaning.activeRunId}`,
      `${VERIFIED_SNAPSHOT.cleaning.modelFeatureCount} float32 features · 0 overflows · ${VERIFIED_SNAPSHOT.cleaning.missingAndInf.total_nan_after_conversion_count.toLocaleString()} total NaNs`,
      `Peak RSS: ${VERIFIED_SNAPSHOT.cleaning.memoryUsage.peak_rss_mb} MiB`,
    ],
  },
  {
    id: "split-summaries",
    category: "split",
    title: "Stratified 80:20 Split Summaries (label_9 & label_15)",
    expectedPath: "reports/tables/split_label_{9,15}_summary.{json,md}",
    format: "JSON / MD",
    milestone: "M2A",
    status: "completed",
    statusLabel: "Verified in Snapshot",
    description:
      "Deterministic stratified 80:20 row splits preserving 100% of rare classes with zero row-lineage overlap.",
    keyFacts: [
      `label_15: ${VERIFIED_SNAPSHOT.splits.label_15.splitRunId} (${VERIFIED_SNAPSHOT.splits.label_15.peakRssMb} MiB peak RSS)`,
      `label_9: ${VERIFIED_SNAPSHOT.splits.label_9.splitRunId} (${VERIFIED_SNAPSHOT.splits.label_9.peakRssMb} MiB peak RSS)`,
      "Row-level separation only (duplicate-group leakage pending)",
    ],
  },
  {
    id: "model-comparisons",
    category: "experiment",
    title: "RF vs. XGBoost vs. MLP Subset Comparison Tables",
    expectedPath: "reports/tables/model_comparison_label_{9,15}.{json,md}",
    format: "JSON / MD",
    milestone: "M3",
    status: "info",
    statusLabel: "Class-Capped Subset (6/6)",
    description:
      "Accuracy, Macro/Weighted F1, Benign FAR, per-class OVR FPR, and confusion matrices saved under artifacts/models/.",
    keyFacts: [
      `Sampling cap: ${VERIFIED_SNAPSHOT.modelComparisons.label_9.trainCapPerClass} train / ${VERIFIED_SNAPSHOT.modelComparisons.label_9.testCapPerClass} test max/class`,
      `Best Macro F1: XGBoost ${VERIFIED_SNAPSHOT.modelComparisons.label_9.models[1].macro_f1.toFixed(4)} (9-family) · ${VERIFIED_SNAPSHOT.modelComparisons.label_15.models[1].macro_f1.toFixed(4)} (15-class)`,
      "Evaluated via saved .joblib artifact checksum parity",
    ],
  },
  {
    id: "xai-quality",
    category: "experiment",
    title: "Aggregate XAI Additivity, Agreement & Stability Report",
    expectedPath: "reports/tables/xai_quality_summary.{json,md} · artifacts/xai/",
    format: "JSON / MD",
    milestone: "M4",
    status: "info",
    statusLabel: "Bounded XAI (6/6)",
    description:
      "TreeSHAP/PermutationSHAP + LIME cross-checks, TreeSHAP additivity validation, Jaccard@5/@10, and perturbation stability.",
    keyFacts: [
      `${VERIFIED_SNAPSHOT.xai.completedCount} / ${VERIFIED_SNAPSHOT.xai.requestedCount} model-task pairs completed (${VERIFIED_SNAPSHOT.xai.entries[0]?.explainedInstanceCount ?? 5} instances each)`,
      "TreeSHAP additivity passed (3.33e-16 to 4.06e-06); MLP explicitly unavailable",
      "SHAP–LIME Jaccard@5 range: 0.0722–0.2079 across bounded samples",
    ],
  },
  {
    id: "demo-runbook",
    category: "split",
    title: "Live Academic Demonstration Runbook",
    expectedPath: "docs/demo_runbook.md",
    format: "Markdown",
    milestone: "M1–M4",
    status: "completed",
    statusLabel: "Committed Runbook",
    description:
      "PowerShell verification commands, snapshot regeneration steps, and explicit scope limitations.",
    keyFacts: [
      "Snapshot command: npm run sync-snapshot (in dashboard/)",
      "Pytest suite verified: 57 passed",
      "Standalone UI prototype — no live backend API",
    ],
  },
];
