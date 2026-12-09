"""Milestone M4: Explainable AI (SHAP, LIME, additivity, agreement, and stability)."""

from explainable_nids.xai.explainer import (
    DEFAULT_BACKGROUND_SAMPLES,
    DEFAULT_EXPLAIN_INSTANCES,
    DEFAULT_LIME_NUM_SAMPLES,
    DEFAULT_MLP_BACKGROUND_SAMPLES,
    run_all_saved_models_xai,
    run_model_xai_experiment,
    validate_completed_xai_output,
)
from explainable_nids.xai.metrics import (
    DEFAULT_ADDITIVITY_TOLERANCE,
    compute_jaccard_at_k,
    compute_pairwise_top_k_jaccard,
    compute_spearman_rank_stability,
    compute_tree_shap_additivity,
    normalize_shap_values,
)

__all__ = [
    "DEFAULT_ADDITIVITY_TOLERANCE",
    "DEFAULT_BACKGROUND_SAMPLES",
    "DEFAULT_EXPLAIN_INSTANCES",
    "DEFAULT_LIME_NUM_SAMPLES",
    "DEFAULT_MLP_BACKGROUND_SAMPLES",
    "compute_jaccard_at_k",
    "compute_pairwise_top_k_jaccard",
    "compute_spearman_rank_stability",
    "compute_tree_shap_additivity",
    "normalize_shap_values",
    "run_all_saved_models_xai",
    "run_model_xai_experiment",
    "validate_completed_xai_output",
]
