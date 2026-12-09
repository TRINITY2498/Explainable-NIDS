"""Milestone 2 preprocessing and leakage-safe splitting modules for Explainable-NIDS."""

from explainable_nids.preprocessing.pipeline import (
    FORBIDDEN_INPUT_COLUMNS,
    SUPPORTED_MODEL_FAMILIES,
    PipelineValidationReport,
    build_mlp_preprocessing_pipeline,
    build_preprocessing_pipeline,
    build_tree_preprocessing_pipeline,
    describe_preprocessing_pipeline,
    extract_validated_feature_columns,
    get_imputer_compatibility_info,
    get_removed_zero_variance_features,
    get_selected_feature_names,
    iter_cv_preprocessed_folds,
    validate_feature_frame,
    validate_preprocessing_pipeline_contract,
)
from explainable_nids.preprocessing.split import (
    DEFAULT_RANDOM_SEED,
    DEFAULT_TEST_SIZE,
    SUPPORTED_SPLIT_TASKS,
    run_stratified_split,
    validate_completed_split_output,
)

__all__ = [
    "DEFAULT_RANDOM_SEED",
    "DEFAULT_TEST_SIZE",
    "FORBIDDEN_INPUT_COLUMNS",
    "PipelineValidationReport",
    "SUPPORTED_MODEL_FAMILIES",
    "SUPPORTED_SPLIT_TASKS",
    "build_mlp_preprocessing_pipeline",
    "build_preprocessing_pipeline",
    "build_tree_preprocessing_pipeline",
    "describe_preprocessing_pipeline",
    "extract_validated_feature_columns",
    "get_imputer_compatibility_info",
    "get_removed_zero_variance_features",
    "get_selected_feature_names",
    "iter_cv_preprocessed_folds",
    "run_stratified_split",
    "validate_completed_split_output",
    "validate_feature_frame",
    "validate_preprocessing_pipeline_contract",
]
