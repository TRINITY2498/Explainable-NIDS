"""Milestone M3: Memory-conscious model training, evaluation, and artifact publication."""

from explainable_nids.models.evaluation import (
    BENIGN_CLASS_NAMES,
    EvaluationReport,
    evaluate_predictions,
    write_confusion_matrix_csv,
)
from explainable_nids.models.sampling import (
    DEFAULT_TEST_CAP_PER_CLASS,
    DEFAULT_TRAIN_CAP_PER_CLASS,
    SampledSplitDataset,
    load_capped_split_dataset,
)
from explainable_nids.models.trainer import (
    SUPPORTED_MODELS,
    build_model_pipeline,
    evaluate_saved_model,
    load_trained_model_artifact,
    run_model_experiment,
    run_multi_model_benchmark,
    train_and_evaluate_in_memory,
    validate_completed_model_output,
)

__all__ = [
    "BENIGN_CLASS_NAMES",
    "DEFAULT_TEST_CAP_PER_CLASS",
    "DEFAULT_TRAIN_CAP_PER_CLASS",
    "EvaluationReport",
    "SUPPORTED_MODELS",
    "SampledSplitDataset",
    "build_model_pipeline",
    "evaluate_predictions",
    "evaluate_saved_model",
    "load_capped_split_dataset",
    "load_trained_model_artifact",
    "run_model_experiment",
    "run_multi_model_benchmark",
    "train_and_evaluate_in_memory",
    "validate_completed_model_output",
    "write_confusion_matrix_csv",
]
