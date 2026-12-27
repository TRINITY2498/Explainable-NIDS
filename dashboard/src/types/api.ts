export type ApiTargetColumn = "label_9" | "label_15";
export type ApiModelKey = "rf" | "xgboost" | "mlp";
export type ApiReportCategory = "all" | "audit" | "cleaning" | "split" | "experiment";
export type ApiReportFormat = "json" | "md";
export type SnapshotStatus = "current" | "outdated" | "missing" | "invalid";
export type StatusTone = "completed" | "pending" | "disconnected" | "info";

export interface StageStatusItem {
  id: string;
  milestone: string;
  title: string;
  summary: string;
  status: StatusTone;
  status_label: string;
}

export interface SnapshotHealthInfo {
  status: SnapshotStatus;
  message: string;
  path: string;
}

export interface ApiHealthResponse {
  service_name: string;
  mode: string;
  live_monitoring_enabled: boolean;
  status: "ok" | "degraded";
  artifacts: {
    cleaning_valid: boolean;
    cleaning_run_id: string | null;
    splits_valid: Record<string, boolean>;
    models_valid_count: number;
    models_expected_count: number;
    xai_valid_count: number;
    xai_expected_count: number;
    errors: string[];
  };
  snapshot: SnapshotHealthInfo;
  host_memory: {
    total_mb: number;
    available_mb: number;
    percent_used: number;
  };
}

export interface ApiOverviewResponse {
  service_name: string;
  canonical_release: string;
  active_cleaning_run_id: string;
  audited_rows: number;
  cleaned_rows: number;
  file_count: number;
  unmapped_labels: number;
  model_feature_count: number;
  float32_overflows: number;
  splits: Record<
    string,
    {
      split_run_id: string;
      row_counts: {
        total_rows: number;
        train_rows: number;
        test_rows: number;
        lineage_overlap_count: number;
      };
      rare_classes: string[];
      peak_rss_mb: number;
    }
  >;
  models_completed: number;
  models_expected: number;
  xai_completed: number;
  xai_expected: number;
  pipeline_stages: StageStatusItem[];
  schema_groups: {
    model_feature_columns: string[];
    target_columns: string[];
    metadata_columns: string[];
    lineage_columns: string[];
  };
  limitations: string[];
  snapshot: SnapshotHealthInfo;
}

export interface ApiDatasetSummaryResponse {
  canonical_release: string;
  cleaning_run_id: string;
  cleaning_manifest_sha256: string;
  file_count: number;
  chunk_size: number;
  total_raw_rows: number;
  total_cleaned_feature_rows: number;
  total_cleaned_metadata_rows: number;
  total_unmapped_rows: number;
  model_feature_count: number;
  any_fwd_header_length_discrepancy: boolean;
  columns_with_inf: string[];
  columns_with_nan_before_inf: string[];
  columns_with_negative_values: string[];
  constant_feature_candidates: string[];
  missing_and_inf: {
    nan_before_inf_count: number;
    pos_inf_converted_to_nan_count: number;
    neg_inf_converted_to_nan_count: number;
    total_nan_after_conversion_count: number;
  };
  float32_conversion: {
    total_overflow_count: number;
    total_underflow_to_zero_count: number;
    global_max_abs_precision_loss: number;
    global_max_rel_precision_loss: number;
  };
  duplicates: {
    exact_raw_global: {
      duplicate_groups: number;
      excess_duplicate_rows: number;
      total_rows_in_duplicate_groups: number;
    };
    feature_matching_global: {
      duplicate_groups: number;
      excess_duplicate_rows: number;
      total_rows_in_duplicate_groups: number;
    };
    feature_conflicting_global: {
      conflicting_groups: number;
      conflicting_rows: number;
    };
  };
  audit_memory_usage: { peak_rss_mb: number };
  cleaning_memory_usage: { peak_rss_mb: number };
}

export interface ApiDatasetFilesResponse {
  cleaning_run_id: string;
  file_count: number;
  files: Array<{
    filename: string;
    encoding: string;
    file_size_bytes: number;
    row_count: number;
    column_count: number;
    fwd_header_length_identical: boolean;
    fwd_header_positions: number[];
    raw_duplicate_groups_file: number;
    raw_excess_rows_file: number;
    source_file_id: number | null;
    cleaned_feature_rows: number | null;
    cleaned_metadata_rows: number | null;
  }>;
}

export interface ApiDatasetLabelsResponse {
  formulation: ApiTargetColumn;
  total_rows: number;
  split_run_id: string;
  rare_classes: string[];
  labels: Array<{
    label: string;
    count: number;
    train_count: number | null;
    test_count: number | null;
    dataset_share: number | null;
    is_rare_class: boolean;
  }>;
}

export interface ApiSplitsResponse {
  split_run_id: string;
  task_name: string;
  target_column: ApiTargetColumn;
  dataset_run_id: string;
  row_counts: {
    total_rows: number;
    train_rows: number;
    test_rows: number;
    lineage_overlap_count: number;
    train_fraction: number;
    test_fraction: number;
  };
  rare_classes: string[];
  memory_usage: { peak_rss_mb: number };
  execution_time_sec: number;
  limitation_note: string;
}

export interface ApiModelSummaryItem {
  model_key: ApiModelKey;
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
  input_feature_count: number;
  selected_feature_count: number;
  removed_zero_variance_features: string[];
}

export interface ApiModelsListResponse {
  target_column: ApiTargetColumn;
  dataset_run_id: string;
  split_run_id: string;
  sampling_mode: string;
  train_cap_per_class: number | null;
  test_cap_per_class: number | null;
  train_row_count: number;
  test_row_count: number;
  methodology_note: string;
  models: ApiModelSummaryItem[];
}

export interface ApiModelDetailResponse extends ApiModelSummaryItem {
  target_column: ApiTargetColumn;
  dataset_run_id: string;
  split_run_id: string;
  sampling_mode: string;
  methodology_note: string;
  training_config: Record<string, unknown>;
  selected_features: string[];
  per_class: Record<
    string,
    {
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
  >;
}

export interface ApiConfusionMatrixResponse {
  model_key: ApiModelKey;
  model_display_name: string;
  model_run_id: string;
  target_column: ApiTargetColumn;
  sampling_mode: string;
  total_test_samples: number;
  labels: string[];
  matrix: number[][];
  methodology_note: string;
}

export interface ApiAttributionItem {
  rank: number;
  feature_name: string;
  attribution: number;
  abs_attribution: number;
  preprocessed_feature_value?: number;
}

export interface ApiXaiExplorerResponse {
  xai_run_id: string;
  model_run_id: string;
  model_key: ApiModelKey;
  model_display_name: string;
  target_column: ApiTargetColumn;
  sampling_mode: string;
  explanation_scope: string;
  explained_instance_count: number;
  background_sample_count: number;
  mlp_background_sample_count: number | null;
  lime_num_samples: number;
  retained_feature_count: number;
  shap_method: {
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
    max_abs_residual_predicted_class?: number;
    mean_abs_residual_predicted_class?: number;
  };
  jaccard_agreement: {
    mean_jaccard_at_5: number;
    min_jaccard_at_5: number;
    max_jaccard_at_5: number;
    mean_jaccard_at_10: number;
    min_jaccard_at_10: number;
    max_jaccard_at_10: number;
  };
  top_global_features: ApiAttributionItem[];
  available_instances: Array<{
    instance_index: number;
    source_file_id: number;
    source_row_number: number;
    true_label: string;
    predicted_label: string;
    predicted_probability: number;
  }>;
  selected_instance_index: number;
  selected_instance: {
    instance_index: number;
    source_file_id: number;
    source_row_number: number;
    true_label: string;
    predicted_label: string;
    predicted_probability: number;
    expected_base_value: number;
    shap_top_features: ApiAttributionItem[];
    lime_top_features: ApiAttributionItem[];
    jaccard_at_5: number;
    jaccard_at_10: number;
    overlap_5: string[];
    overlap_10: string[];
  };
  peak_rss_mb: number;
  execution_time_sec: number;
}

export interface ApiXaiQualityEntry {
  xai_run_id: string;
  model_run_id: string;
  model_key: ApiModelKey;
  model_display_name: string;
  target_column: ApiTargetColumn;
  explained_instance_count: number;
  shap_method: {
    explainer_class: string;
    output_space: string;
  };
  additivity: {
    status: string;
    available: boolean;
    output_space: string;
    reason?: string;
    max_abs_residual_predicted_class?: number;
    mean_abs_residual_predicted_class?: number;
  };
  jaccard_agreement: {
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
  per_class_summary: Record<string, Record<string, number | null>>;
  peak_rss_mb: number;
  execution_time_sec: number;
}

export interface ApiXaiQualityResponse {
  formulation: ApiTargetColumn;
  focused_model: ApiModelKey | null;
  scope: string;
  completed_count: number;
  requested_count: number;
  entries_for_formulation: ApiXaiQualityEntry[];
  all_entries: ApiXaiQualityEntry[];
}

export interface ApiReportArtifactSummary {
  id: string;
  category: "audit" | "cleaning" | "split" | "experiment";
  title: string;
  repository_path: string;
  available_formats: ApiReportFormat[];
  milestone: string;
  status: StatusTone;
  status_label: string;
  description: string;
  key_facts: string[];
  exists_on_disk: boolean;
}

export interface ApiReportsListResponse {
  category: ApiReportCategory;
  total_count: number;
  artifacts: ApiReportArtifactSummary[];
}

export interface ApiReportDetailResponse extends ApiReportArtifactSummary {
  file_sizes_bytes: Record<string, number>;
  sha256_checksums: Record<string, string>;
}

export interface ApiReportContentResponse {
  id: string;
  title: string;
  format: ApiReportFormat;
  repository_path: string;
  size_bytes: number;
  truncated: boolean;
  content: string;
}
