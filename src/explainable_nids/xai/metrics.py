"""Pure mathematical XAI verification helpers: SHAP normalization, additivity, Jaccard, stability."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.stats import spearmanr

DEFAULT_ADDITIVITY_TOLERANCE = 1e-4


def normalize_shap_values(
    raw_values: Any,
    expected_value: Any,
    n_samples: int,
    n_features: int,
    n_classes: int,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Normalize SHAP outputs across API variants into shape (n_samples, n_features, n_classes).

    Returns:
        (values_3d, expected_2d, is_binary_single_margin)
        where ``expected_2d`` has shape ``(n_samples, n_classes)``.
    """
    if isinstance(raw_values, list):
        stacked = np.stack([np.asarray(arr, dtype=np.float64) for arr in raw_values], axis=-1)
        ev_arr = np.asarray(expected_value, dtype=np.float64).reshape(1, n_classes)
        return stacked, np.broadcast_to(ev_arr, (n_samples, n_classes)).copy(), False

    arr = np.asarray(getattr(raw_values, "values", raw_values), dtype=np.float64)
    ev = np.asarray(getattr(raw_values, "base_values", expected_value), dtype=np.float64)

    if arr.ndim == 3 and arr.shape == (n_samples, n_features, n_classes):
        if ev.ndim == 1 and len(ev) == n_classes:
            ev_2d = np.broadcast_to(ev.reshape(1, n_classes), (n_samples, n_classes)).copy()
        elif ev.ndim == 2 and ev.shape == (n_samples, n_classes):
            ev_2d = ev.copy()
        else:
            raise ValueError(f"Unexpected expected_value shape {ev.shape} for 3D SHAP values {arr.shape}.")
        return arr, ev_2d, False

    if arr.ndim == 2 and arr.shape == (n_samples, n_features) and n_classes == 2:
        # Single positive-class log-odds/probability output -> expand symmetrically for binary margin
        ev_scalar = float(np.asarray(ev).reshape(-1)[0]) if ev.ndim <= 1 else ev.reshape(-1)
        ev_pos = (
            np.full(n_samples, ev_scalar, dtype=np.float64)
            if np.ndim(ev_scalar) == 0
            else np.asarray(ev, dtype=np.float64).reshape(n_samples)
        )
        out_3d = np.stack([-arr, arr], axis=-1)
        ev_2d = np.stack([-ev_pos, ev_pos], axis=-1)
        return out_3d, ev_2d, True

    raise ValueError(
        f"Unsupported SHAP output shape {arr.shape} for (n_samples={n_samples}, "
        f"n_features={n_features}, n_classes={n_classes})."
    )


def compute_tree_shap_additivity(
    shap_values_3d: np.ndarray,
    expected_values_2d: np.ndarray,
    model_outputs: np.ndarray,
    predicted_classes: Sequence[int],
    output_space: str,
    is_binary_single_margin: bool = False,
    tolerance: float = DEFAULT_ADDITIVITY_TOLERANCE,
) -> dict[str, Any]:
    """Verify exact SHAP additivity |phi_0 + sum(phi_j) - f(x)| in the matching output space."""
    n_samples = shap_values_3d.shape[0]
    outputs_arr = np.asarray(model_outputs, dtype=np.float64)
    pred_arr = np.asarray(predicted_classes, dtype=np.int64)

    if is_binary_single_margin and outputs_arr.ndim == 1:
        outputs_arr = np.stack([-outputs_arr, outputs_arr], axis=-1)

    recon_all = expected_values_2d + shap_values_3d.sum(axis=1)
    if recon_all.shape != outputs_arr.shape:
        raise ValueError(
            f"Additivity shape mismatch: reconstructed {recon_all.shape} != model outputs {outputs_arr.shape}."
        )

    abs_diff_all = np.abs(recon_all - outputs_arr)
    per_instance_pred_residuals = [
        float(abs_diff_all[i, int(pred_arr[i])]) for i in range(n_samples)
    ]
    max_pred = float(max(per_instance_pred_residuals)) if per_instance_pred_residuals else 0.0
    mean_pred = float(np.mean(per_instance_pred_residuals)) if per_instance_pred_residuals else 0.0
    max_all = float(np.max(abs_diff_all)) if abs_diff_all.size else 0.0

    return {
        "status": "passed" if max_pred <= tolerance else "failed",
        "available": True,
        "output_space": output_space,
        "tolerance": float(tolerance),
        "instance_count": int(n_samples),
        "max_abs_residual_predicted_class": max_pred,
        "mean_abs_residual_predicted_class": mean_pred,
        "max_abs_residual_all_classes": max_all,
        "per_instance_predicted_class_residuals": per_instance_pred_residuals,
    }


def _top_k_features_from_vector(
    scores: Sequence[float] | np.ndarray,
    feature_names: Sequence[str],
    k: int,
) -> list[str]:
    if k <= 0:
        raise ValueError(f"k must be positive; got {k}.")
    if len(scores) != len(feature_names):
        raise ValueError(f"Score length {len(scores)} != feature_names length {len(feature_names)}.")
    effective_k = min(k, len(feature_names))
    # Sort descending by |score|, breaking exact ties deterministically by feature name
    ranked = sorted(
        zip(feature_names, scores, strict=True),
        key=lambda item: (-abs(float(item[1])), str(item[0])),
    )
    return [name for name, _ in ranked[:effective_k]]


def compute_pairwise_top_k_jaccard(
    scores_a: Sequence[float] | np.ndarray,
    scores_b: Sequence[float] | np.ndarray,
    feature_names: Sequence[str],
    k: int,
) -> dict[str, Any]:
    """Compute Jaccard@k = |TopK(A) ∩ TopK(B)| / |TopK(A) ∪ TopK(B)|."""
    top_a = _top_k_features_from_vector(scores_a, feature_names, k)
    top_b = _top_k_features_from_vector(scores_b, feature_names, k)
    set_a = set(top_a)
    set_b = set(top_b)
    inter = sorted(set_a & set_b)
    union = sorted(set_a | set_b)
    jaccard = float(len(inter) / len(union)) if union else 1.0
    return {
        "k": int(min(k, len(feature_names))),
        "jaccard": round(jaccard, 6),
        "intersection_count": len(inter),
        "union_count": len(union),
        "overlap_features": inter,
        "top_k_a": top_a,
        "top_k_b": top_b,
    }


def compute_jaccard_at_k(
    shap_scores: Sequence[float] | np.ndarray,
    lime_weights: Sequence[float] | np.ndarray,
    feature_names: Sequence[str],
    k: int,
) -> dict[str, Any]:
    """Compute Top-k Jaccard agreement between SHAP values and LIME weights."""
    res = compute_pairwise_top_k_jaccard(shap_scores, lime_weights, feature_names, k)
    return {
        "k": res["k"],
        "jaccard": res["jaccard"],
        "intersection_count": res["intersection_count"],
        "union_count": res["union_count"],
        "overlap_features": res["overlap_features"],
        "top_k_shap_features": res["top_k_a"],
        "top_k_lime_features": res["top_k_b"],
    }


def compute_spearman_rank_stability(
    scores_a: Sequence[float] | np.ndarray,
    scores_b: Sequence[float] | np.ndarray,
) -> float | None:
    """Compute Spearman rank correlation between |scores_a| and |scores_b| (None if constant)."""
    abs_a = np.abs(np.asarray(scores_a, dtype=np.float64))
    abs_b = np.abs(np.asarray(scores_b, dtype=np.float64))
    if np.all(abs_a == abs_a[0]) or np.all(abs_b == abs_b[0]):
        return None
    rho = spearmanr(abs_a, abs_b).statistic
    if np.isnan(rho):
        return None
    return round(float(rho), 6)
