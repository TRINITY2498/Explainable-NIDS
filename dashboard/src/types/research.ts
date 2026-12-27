export type PageId =
  | "overview"
  | "dataset"
  | "models"
  | "xai"
  | "quality"
  | "reports";

export type LabelFormulation = "15_class" | "9_family";
export type TargetColumn = "label_15" | "label_9";
export type ModelKey = "rf" | "xgboost" | "mlp";
export type StatusTone = "completed" | "pending" | "disconnected" | "info";

export interface PipelineStage {
  id: string;
  milestone: string;
  title: string;
  summary: string;
  status: StatusTone;
  statusLabel: string;
}

export interface ResearchReportArtifact {
  id: string;
  category: "audit" | "cleaning" | "split" | "experiment";
  title: string;
  expectedPath: string;
  format: string;
  milestone: string;
  status: StatusTone;
  statusLabel: string;
  description: string;
  keyFacts: string[];
}

export interface SnapshotMemoryUsage {
  method: string;
  sampling_interval_sec: number;
  initial_rss_mb: number;
  peak_rss_mb: number;
  final_rss_mb: number;
  sample_count: number;
  host_total_mb: number;
  host_available_at_start_mb: number;
  host_available_at_end_mb: number;
}

export interface AuditFileEntry {
  filename: string;
  encoding: string;
  fileSizeBytes: number;
  rowCount: number;
  columnCount: number;
  fwdHeaderLengthIdentical: boolean;
  rawDuplicateGroupsFile: number;
  rawExcessRowsFile: number;
}

export interface SplitSummarySnapshot {
  splitRunId: string;
  taskName: string;
  targetColumn: TargetColumn;
  datasetRunId: string;
  randomState: number;
  testSize: number;
  rowCounts: {
    total_rows: number;
    train_rows: number;
    test_rows: number;
    lineage_overlap_count: number;
    train_fraction: number;
    test_fraction: number;
  };
  observedClasses: string[];
  rareClasses: string[];
  classDistribution: Record<
    string,
    {
      total: number;
      train: number;
      test: number;
      train_ratio: number;
      test_ratio: number;
      dataset_share: number;
    }
  >;
  peakRssMb: number;
  executionTimeSec: number;
}

export interface PerClassEvalMetric {
  precision: number;
  recall: number;
  f1: number;
  support: number;
  one_vs_rest_fpr: number;
  tp: number;
  fp: number;
  tn: number;
  fn: number;
}

export interface ModelComparisonRow {
  model_key: ModelKey;
  model_display_name: string;
  model_run_id: string;
  accuracy: number;
  macro_f1: number;
  weighted_f1: number;
  benign_far: number;
  benign_false_alarms: number;
  benign_support: number;
  macro_one_vs_rest_fpr: number;
  fit_time_sec: number;
  predict_time_sec: number;
  peak_rss_mb: number;
  selectedFeatureCount: number;
  inputFeatureCount: number;
  removedZeroVarianceFeatures: string[];
  perClass: Record<string, PerClassEvalMetric>;
  confusionMatrixLabels: string[];
  confusionMatrix: number[][];
}

export interface ModelComparisonSnapshot {
  targetColumn: TargetColumn;
  datasetRunId: string;
  splitRunId: string;
  samplingMode: string;
  trainCapPerClass: number;
  testCapPerClass: number;
  trainRowCount: number;
  testRowCount: number;
  methodologyNote: string;
  models: ModelComparisonRow[];
}

export interface RankedAttributionItem {
  rank: number;
  feature_name: string;
  attribution: number;
  abs_attribution: number;
  preprocessed_feature_value?: number;
}

export interface ExplainedInstanceSnapshot {
  instanceIndex: number;
  sourceFileId: number;
  sourceRowNumber: number;
  trueLabel: string;
  predictedLabel: string;
  predictedProbability: number;
  expectedBaseValue: number;
  shapTopFeatures: RankedAttributionItem[];
  limeTopFeatures: RankedAttributionItem[];
  jaccardAt5: number;
  jaccardAt10: number;
  overlap5: string[];
  overlap10: string[];
}

export interface XaiEntrySnapshot {
  xaiRunId: string;
  modelRunId: string;
  modelKey: ModelKey;
  modelDisplayName: string;
  targetColumn: TargetColumn;
  samplingMode: string;
  explainedInstanceCount: number;
  backgroundSampleCount: number;
  mlpBackgroundSampleCount: number | null;
  limeNumSamples: number;
  retainedFeatureCount: number;
  shapMethod: {
    explainer_class: string;
    output_space: string;
    justification?: string;
    computational_limits: Record<string, string | number>;
  };
  additivity: {
    status: string;
    available: boolean;
    output_space: string;
    reason?: string;
    tolerance?: number;
    instance_count?: number;
    max_abs_residual_predicted_class?: number;
    mean_abs_residual_predicted_class?: number;
    max_abs_residual_all_classes?: number;
    per_instance_predicted_class_residuals?: number[];
  };
  jaccardAgreement: {
    mean_jaccard_at_5: number;
    min_jaccard_at_5: number;
    max_jaccard_at_5: number;
    mean_jaccard_at_10: number;
    min_jaccard_at_10: number;
    max_jaccard_at_10: number;
  };
  stability: {
    lime_multi_seed: {
      seeds: number[];
      mean_jaccard_at_5: number;
      mean_jaccard_at_10: number;
      mean_spearman_rho: number | null;
    };
    perturbation: {
      noise_scale_fraction_of_train_std: number;
      prediction_match_count: number;
      total_instances: number;
      prediction_match_rate: number;
      shap_mean_jaccard_at_5: number;
      shap_mean_jaccard_at_10: number;
      shap_mean_spearman_rho: number | null;
      lime_mean_jaccard_at_5: number;
      lime_mean_jaccard_at_10: number;
      lime_mean_spearman_rho: number | null;
    };
  };
  topGlobalFeatures: RankedAttributionItem[];
  perClassSummary: Record<
    string,
    {
      explained_count: number;
      mean_shap_lime_jaccard_5: number;
      mean_shap_lime_jaccard_10: number;
      mean_lime_multi_seed_jaccard_5: number;
      mean_shap_perturbation_jaccard_5: number;
    }
  >;
  peakRssMb: number;
  executionTimeSec: number;
  instances: ExplainedInstanceSnapshot[];
}

export interface VerifiedExperimentSnapshot {
  snapshotMode: string;
  generatedBy: string;
  audit: {
    canonicalRelease: string;
    fileCount: number;
    totalRows: number;
    chunkSize: number;
    anyFwdHeaderLengthDiscrepancy: boolean;
    totalUnmappedRows: number;
    columnsWithInf: string[];
    columnsWithNanBeforeInf: string[];
    columnsWithNegativeValues: string[];
    constantFeatureCandidates: string[];
    rareClassesUnder100: Record<string, number>;
    canonical15Counts: Record<string, number>;
    family9Counts: Record<string, number>;
    duplicates: {
      exactRawGlobal: {
        groups: number;
        excessRows: number;
        totalRowsInGroups: number;
      };
      featureMatchingGlobal: {
        groups: number;
        excessRows: number;
        totalRowsInGroups: number;
      };
      featureConflictingGlobal: {
        groups: number;
        rows: number;
      };
    };
    memoryUsage: SnapshotMemoryUsage;
    files: AuditFileEntry[];
  };
  cleaning: {
    activeRunId: string;
    manifestSha256: string;
    rowCounts: {
      total_raw_rows: number;
      total_cleaned_features_rows: number;
      total_cleaned_metadata_rows: number;
    };
    modelFeatureCount: number;
    schemaGroups: {
      modelFeatureCount: number;
      targetColumns: string[];
      metadataColumns: string[];
      lineageColumns: string[];
    };
    missingAndInf: {
      nan_before_inf_count: number;
      pos_inf_converted_to_nan_count: number;
      neg_inf_converted_to_nan_count: number;
      total_nan_after_conversion_count: number;
    };
    float32Conversion: {
      totalOverflowCount: number;
      totalUnderflowToZeroCount: number;
      globalMaxAbsPrecisionLoss: number;
      globalMaxRelPrecisionLoss: number;
    };
    memoryUsage: SnapshotMemoryUsage;
    filesByName: Record<
      string,
      {
        sourceFileId: number;
        cleanedFeatureRows: number;
        cleanedMetadataRows: number;
      }
    >;
  };
  splits: Record<TargetColumn, SplitSummarySnapshot>;
  modelComparisons: Record<TargetColumn, ModelComparisonSnapshot>;
  xai: {
    generatedAtUtc: string;
    scope: string;
    requestedCount: number;
    completedCount: number;
    incomplete: Array<{ target_column: string; model_key: string; error: string }>;
    entries: XaiEntrySnapshot[];
  };
}
