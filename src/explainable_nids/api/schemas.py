"""Pydantic v2 response schemas for the Local Explainable-NIDS Research Backend."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

FormulationParam = Literal["label_9", "label_15"]
ModelKeyParam = Literal["rf", "xgboost", "mlp"]
ReportCategoryParam = Literal["all", "audit", "cleaning", "split", "experiment"]
ReportFormatParam = Literal["json", "md"]
SnapshotStatus = Literal["current", "outdated", "missing", "invalid"]
StageStatusTone = Literal["completed", "pending", "disconnected", "info"]


class StageStatusItem(BaseModel):
    id: str
    milestone: str
    title: str
    summary: str
    status: StageStatusTone
    status_label: str


class SnapshotHealthInfo(BaseModel):
    status: SnapshotStatus
    message: str
    path: str


class HostMemoryInfo(BaseModel):
    total_mb: float
    available_mb: float
    percent_used: float


class ArtifactCheckStatus(BaseModel):
    cleaning_valid: bool
    cleaning_run_id: str | None = None
    splits_valid: dict[str, bool]
    models_valid_count: int
    models_expected_count: int = 6
    xai_valid_count: int
    xai_expected_count: int = 6
    errors: list[str] = Field(default_factory=list)


class HealthResponse(BaseModel):
    service_name: str = "Local Explainable-NIDS Research Backend"
    mode: str = "offline_research_api"
    live_monitoring_enabled: bool = False
    status: Literal["ok", "degraded"]
    artifacts: ArtifactCheckStatus
    snapshot: SnapshotHealthInfo
    host_memory: HostMemoryInfo


class OverviewResponse(BaseModel):
    service_name: str = "Local Explainable-NIDS Research Backend"
    canonical_release: str
    active_cleaning_run_id: str
    audited_rows: int
    cleaned_rows: int
    file_count: int
    unmapped_labels: int
    model_feature_count: int
    float32_overflows: int
    splits: dict[str, dict[str, Any]]
    models_completed: int
    models_expected: int
    xai_completed: int
    xai_expected: int
    pipeline_stages: list[StageStatusItem]
    schema_groups: dict[str, Any]
    limitations: list[str]
    snapshot: SnapshotHealthInfo


class DatasetSummaryResponse(BaseModel):
    canonical_release: str
    cleaning_run_id: str
    cleaning_manifest_sha256: str
    file_count: int
    chunk_size: int
    total_raw_rows: int
    total_cleaned_feature_rows: int
    total_cleaned_metadata_rows: int
    total_unmapped_rows: int
    model_feature_count: int
    any_fwd_header_length_discrepancy: bool
    columns_with_inf: list[str]
    columns_with_nan_before_inf: list[str]
    columns_with_negative_values: list[str]
    constant_feature_candidates: list[str]
    missing_and_inf: dict[str, int]
    float32_conversion: dict[str, Any]
    duplicates: dict[str, Any]
    audit_memory_usage: dict[str, Any]
    cleaning_memory_usage: dict[str, Any]


class DatasetFileItem(BaseModel):
    filename: str
    encoding: str
    file_size_bytes: int
    row_count: int
    column_count: int
    fwd_header_length_identical: bool
    fwd_header_positions: list[int] = Field(default_factory=list)
    raw_duplicate_groups_file: int
    raw_excess_rows_file: int
    source_file_id: int | None = None
    cleaned_feature_rows: int | None = None
    cleaned_metadata_rows: int | None = None


class DatasetFilesResponse(BaseModel):
    cleaning_run_id: str
    file_count: int
    files: list[DatasetFileItem]


class LabelCountItem(BaseModel):
    label: str
    count: int
    train_count: int | None = None
    test_count: int | None = None
    dataset_share: float | None = None
    is_rare_class: bool


class DatasetLabelsResponse(BaseModel):
    formulation: FormulationParam
    total_rows: int
    split_run_id: str
    rare_classes: list[str]
    labels: list[LabelCountItem]


class SplitsResponse(BaseModel):
    split_run_id: str
    task_name: str
    target_column: FormulationParam
    dataset_run_id: str
    cleaning_manifest_sha256: str
    split_parameters: dict[str, Any]
    row_counts: dict[str, Any]
    observed_classes: list[str]
    rare_classes: list[str]
    class_distribution: dict[str, dict[str, Any]]
    memory_usage: dict[str, Any]
    execution_time_sec: float
    limitation_note: str


class ModelSummaryItem(BaseModel):
    model_key: ModelKeyParam
    model_display_name: str
    model_run_id: str
    accuracy: float
    macro_f1: float
    weighted_f1: float
    benign_far: float
    benign_false_alarms: int
    benign_support: int
    macro_one_vs_rest_fpr: float
    fit_time_sec: float
    predict_time_sec: float
    peak_rss_mb: float
    input_feature_count: int
    selected_feature_count: int
    removed_zero_variance_features: list[str]


class ModelsListResponse(BaseModel):
    target_column: FormulationParam
    dataset_run_id: str
    split_run_id: str
    sampling_mode: str
    train_cap_per_class: int | None
    test_cap_per_class: int | None
    train_row_count: int
    test_row_count: int
    methodology_note: str
    models: list[ModelSummaryItem]


class ModelDetailResponse(ModelSummaryItem):
    target_column: FormulationParam
    dataset_run_id: str
    split_run_id: str
    sampling_mode: str
    methodology_note: str
    training_config: dict[str, Any]
    selected_features: list[str]
    per_class: dict[str, dict[str, Any]]
    class_distributions: dict[str, Any]


class ConfusionMatrixResponse(BaseModel):
    model_key: ModelKeyParam
    model_display_name: str
    model_run_id: str
    target_column: FormulationParam
    sampling_mode: str
    total_test_samples: int
    labels: list[str]
    matrix: list[list[int]]
    methodology_note: str


class XaiInstanceHeader(BaseModel):
    instance_index: int
    source_file_id: int
    source_row_number: int
    true_label: str
    predicted_label: str
    predicted_probability: float


class XaiExplorerResponse(BaseModel):
    xai_run_id: str
    model_run_id: str
    model_key: ModelKeyParam
    model_display_name: str
    target_column: FormulationParam
    sampling_mode: str
    explanation_scope: str
    explained_instance_count: int
    background_sample_count: int
    mlp_background_sample_count: int | None
    lime_num_samples: int
    retained_feature_count: int
    shap_method: dict[str, Any]
    additivity: dict[str, Any]
    jaccard_agreement: dict[str, Any]
    top_global_features: list[dict[str, Any]]
    available_instances: list[XaiInstanceHeader]
    selected_instance_index: int
    selected_instance: dict[str, Any]
    peak_rss_mb: float
    execution_time_sec: float


class XaiQualityEntry(BaseModel):
    xai_run_id: str
    model_run_id: str
    model_key: ModelKeyParam
    model_display_name: str
    target_column: FormulationParam
    explained_instance_count: int
    shap_method: dict[str, Any]
    additivity: dict[str, Any]
    jaccard_agreement: dict[str, Any]
    stability: dict[str, Any]
    per_class_summary: dict[str, Any]
    peak_rss_mb: float
    execution_time_sec: float


class XaiQualityResponse(BaseModel):
    formulation: FormulationParam
    focused_model: ModelKeyParam | None = None
    scope: str
    completed_count: int
    requested_count: int
    entries_for_formulation: list[XaiQualityEntry]
    all_entries: list[XaiQualityEntry]


class ReportArtifactSummary(BaseModel):
    id: str
    category: Literal["audit", "cleaning", "split", "experiment"]
    title: str
    repository_path: str
    available_formats: list[ReportFormatParam]
    milestone: str
    status: StageStatusTone
    status_label: str
    description: str
    key_facts: list[str]
    exists_on_disk: bool


class ReportsListResponse(BaseModel):
    category: ReportCategoryParam
    total_count: int
    artifacts: list[ReportArtifactSummary]


class ReportDetailResponse(ReportArtifactSummary):
    file_sizes_bytes: dict[str, int]
    sha256_checksums: dict[str, str]


class ReportContentResponse(BaseModel):
    id: str
    title: str
    format: ReportFormatParam
    repository_path: str
    size_bytes: int
    truncated: bool
    content: str
