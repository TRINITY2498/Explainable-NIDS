export type PageId =
  | "overview"
  | "dataset"
  | "models"
  | "xai"
  | "quality"
  | "reports";

export type LabelFormulation = "15_class" | "9_family";

export type StatusTone = "completed" | "pending" | "disconnected" | "info";

export interface PipelineStage {
  id: string;
  milestone: string;
  title: string;
  summary: string;
  status: StatusTone;
  statusLabel: string;
}

export interface DatasetFileEntry {
  filename: string;
  expectedCoverage: string;
  auditStatus: StatusTone;
  auditLabel: string;
  cleaningLabel: string;
  rowCount: number | null;
}

export interface LabelTaxonomyEntry {
  canonical15: string;
  family9: string;
  isRareClass: boolean;
  count: number | null;
}

export interface ModelSpecCard {
  id: "rf" | "xgboost" | "mlp";
  name: string;
  family: string;
  xaiMethod: string;
  preprocessingNote: string;
  status: StatusTone;
  statusLabel: string;
  accuracy: number | null;
  macroF1: number | null;
  weightedF1: number | null;
  benignFar: number | null;
  trainTimeSec: number | null;
  peakRssMb: number | null;
}

export interface FeatureAttributionRow {
  rank: number;
  featureName: string;
  flowValue: string | null;
  shapValue: number | null;
  limeWeight: number | null;
  direction: string;
}

export interface ExplanationQualityMetric {
  id: string;
  title: string;
  formula: string;
  targetModels: string;
  value: number | null;
  statusLabel: string;
}

export interface ResearchReportArtifact {
  id: string;
  category: "audit" | "cleaning" | "experiment" | "figure";
  title: string;
  expectedPath: string;
  format: string;
  milestone: string;
  status: StatusTone;
  statusLabel: string;
  description: string;
}

/**
 * Future backend API / manifest contract placeholders.
 * Designed to align directly with M1 JSON manifests and planned M2-M4 outputs.
 */
export interface DashboardDataContract {
  backendConnected: boolean;
  canonicalRelease: string;
  splitPolicy: string;
  pipelineStages: PipelineStage[];
  schemaGroups: {
    model_feature_columns: string;
    target_columns: string[];
    metadata_columns: string[];
    lineage_columns: string[];
  };
  datasetFiles: DatasetFileEntry[];
  labelTaxonomy: LabelTaxonomyEntry[];
  models: ModelSpecCard[];
  xaiFeaturesPlaceholder: FeatureAttributionRow[];
  qualityMetrics: ExplanationQualityMetric[];
  artifacts: ResearchReportArtifact[];
}
