"""Milestone M4: Bounded SHAP, LIME, additivity, agreement, and stability orchestration."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
import uuid
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import lime.lime_tabular
import numpy as np
import shap

from explainable_nids.config import LabelMappingConfig
from explainable_nids.data.schema import sha256_file
from explainable_nids.memory import MemoryMonitor, ensure_sufficient_available_memory
from explainable_nids.models.sampling import SampledSplitDataset, load_capped_split_dataset
from explainable_nids.models.trainer import SUPPORTED_MODELS, load_trained_model_artifact
from explainable_nids.preprocessing.pipeline import validate_feature_frame
from explainable_nids.xai.metrics import (
    DEFAULT_ADDITIVITY_TOLERANCE,
    compute_jaccard_at_k,
    compute_pairwise_top_k_jaccard,
    compute_spearman_rank_stability,
    compute_tree_shap_additivity,
    normalize_shap_values,
)

DEFAULT_EXPLAIN_INSTANCES = 5
DEFAULT_BACKGROUND_SAMPLES = 60
DEFAULT_MLP_BACKGROUND_SAMPLES = 15
DEFAULT_LIME_NUM_SAMPLES = 500
DEFAULT_PERTURBATION_SCALE = 0.01


def _atomic_write_text(target: Path, content: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with tmp_path.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _link_or_copy_tree(src_dir: Path, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    for item in src_dir.iterdir():
        target = dest_dir / item.name
        if item.is_dir():
            _link_or_copy_tree(item, target)
        else:
            try:
                os.link(item, target)
            except OSError:
                shutil.copy2(item, target)


def _link_or_copy_file(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dest)
    except OSError:
        shutil.copy2(src, dest)


def _select_deterministic_class_balanced_indices(
    y: np.ndarray,
    max_samples: int,
    random_state: int,
) -> np.ndarray:
    """Deterministically select up to max_samples rows covering distinct classes evenly."""
    total = int(len(y))
    if max_samples <= 0:
        raise ValueError(f"max_samples must be positive; got {max_samples}.")
    if total <= max_samples:
        return np.arange(total, dtype=np.int64)

    rng = np.random.default_rng(random_state)
    unique_classes = [int(c) for c in np.unique(y)]
    per_class_pools: dict[int, list[int]] = {}
    for cls_id in unique_classes:
        positions = np.flatnonzero(y == cls_id)
        perm = rng.permutation(positions)
        per_class_pools[cls_id] = [int(idx) for idx in perm]

    chosen: list[int] = []
    # Round-robin across present classes so small bounded samples cover multiple attack classes
    while len(chosen) < max_samples:
        added_any = False
        for cls_id in unique_classes:
            pool = per_class_pools[cls_id]
            if pool:
                chosen.append(pool.pop(0))
                added_any = True
                if len(chosen) >= max_samples:
                    break
        if not added_any:
            break

    return np.asarray(chosen, dtype=np.int64)


def _compute_shap_attributions(
    model_key: str,
    classifier: Any,
    X_bg_pre: np.ndarray,
    X_eval_pre: np.ndarray,
    n_classes: int,
    random_state: int,
    mlp_bg_samples: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any], dict[str, Any]]:
    """Compute local SHAP matrices (n_eval, n_features, n_classes) + optional additivity info."""
    n_eval, n_features = X_eval_pre.shape

    if model_key in ("rf", "xgboost"):
        explainer = shap.TreeExplainer(classifier)
        raw_sv = explainer.shap_values(X_eval_pre)
        shap_3d, ev_2d, is_bin_margin = normalize_shap_values(
            raw_sv, explainer.expected_value, n_eval, n_features, n_classes
        )
        if model_key == "rf":
            model_outputs = classifier.predict_proba(X_eval_pre)
            output_space = "probability"
        else:
            model_outputs = classifier.predict(X_eval_pre, output_margin=True)
            output_space = "raw_margin_log_odds"

        method_meta = {
            "explainer_class": "shap.TreeExplainer",
            "output_space": output_space,
            "computational_limits": {
                "scope": "bounded_test_sample",
                "explained_instances": int(n_eval),
                "background_samples_used_by_tree_path": "tree_path_dependent",
            },
        }
        additivity_inputs = {
            "supported": True,
            "model_outputs": model_outputs,
            "expected_2d": ev_2d,
            "is_binary_single_margin": is_bin_margin,
            "output_space": output_space,
        }
        return shap_3d, ev_2d, method_meta, additivity_inputs

    # MLP: model-agnostic PermutationExplainer with tiny bounded background
    bg_slice = X_bg_pre[: min(mlp_bg_samples, len(X_bg_pre))]
    max_evals = int(2 * n_features + 1)
    perm_explainer = shap.PermutationExplainer(classifier.predict_proba, bg_slice, seed=random_state)
    explanation = perm_explainer(X_eval_pre, max_evals=max_evals)
    shap_3d, ev_2d, _ = normalize_shap_values(
        explanation.values, explanation.base_values, n_eval, n_features, n_classes
    )
    method_meta = {
        "explainer_class": "shap.PermutationExplainer",
        "output_space": "probability",
        "justification": (
            "TreeExplainer supports only tree ensembles; MLP uses model-agnostic "
            "PermutationExplainer over a bounded training background subset."
        ),
        "computational_limits": {
            "scope": "bounded_test_sample_and_tiny_background",
            "explained_instances": int(n_eval),
            "background_samples": int(len(bg_slice)),
            "max_evals_per_instance": max_evals,
        },
    }
    additivity_inputs = {
        "supported": False,
        "output_space": "probability (PermutationExplainer)",
    }
    return shap_3d, ev_2d, method_meta, additivity_inputs


def _explain_instances_lime(
    X_bg_pre: np.ndarray,
    X_eval_pre: np.ndarray,
    target_classes: Sequence[int],
    predict_proba_fn: Any,
    feature_names: Sequence[str],
    class_names: Sequence[str],
    num_samples: int,
    seed: int,
) -> list[np.ndarray]:
    """Run LimeTabularExplainer deterministically over pre-transformed numeric features."""
    explainer = lime.lime_tabular.LimeTabularExplainer(
        training_data=X_bg_pre,
        feature_names=list(feature_names),
        class_names=list(class_names),
        discretize_continuous=True,
        random_state=int(seed),
    )
    n_features = len(feature_names)
    weights_list: list[np.ndarray] = []

    for idx in range(len(X_eval_pre)):
        target_cls = int(target_classes[idx])
        exp = explainer.explain_instance(
            data_row=X_eval_pre[idx],
            predict_fn=predict_proba_fn,
            labels=[target_cls],
            num_features=n_features,
            num_samples=int(num_samples),
        )
        vec = np.zeros(n_features, dtype=np.float64)
        for feat_idx, weight in exp.local_exp[target_cls]:
            vec[int(feat_idx)] = float(weight)
        weights_list.append(vec)
    return weights_list


def _ranked_feature_entries(
    scores: np.ndarray,
    feature_names: Sequence[str],
    feature_values: np.ndarray | None = None,
    top_n: int = 10,
) -> list[dict[str, Any]]:
    order = sorted(
        range(len(feature_names)),
        key=lambda j: (-abs(float(scores[j])), str(feature_names[j])),
    )[: min(top_n, len(feature_names))]
    entries: list[dict[str, Any]] = []
    for rank_idx, feat_idx in enumerate(order, start=1):
        row = {
            "rank": rank_idx,
            "feature_name": str(feature_names[feat_idx]),
            "attribution": round(float(scores[feat_idx]), 6),
            "abs_attribution": round(float(abs(scores[feat_idx])), 6),
        }
        if feature_values is not None:
            row["preprocessed_feature_value"] = round(float(feature_values[feat_idx]), 6)
        entries.append(row)
    return entries


def _safe_mean(values: Sequence[float | None]) -> float | None:
    clean = [float(v) for v in values if v is not None]
    if not clean:
        return None
    return round(float(np.mean(clean)), 6)


def _write_xai_completion_markers(
    run_dir: Path,
    xai_task_dir: Path,
    xai_run_id: str,
    manifest: dict[str, Any],
    manifest_sha256: str,
) -> None:
    marker = json.dumps(
        {
            "status": "completed",
            "xai_run_id": xai_run_id,
            "model_key": manifest["model_key"],
            "model_run_id": manifest["model_run_id"],
            "target_column": manifest["target_column"],
            "manifest_sha256": manifest_sha256,
        },
        indent=2,
    )
    _atomic_write_text(run_dir / "_SUCCESS.json", marker)
    _atomic_write_text(xai_task_dir / "manifests" / "_SUCCESS.json", marker)
    pointer = json.dumps(
        {
            "status": "completed",
            "active_xai_run_id": xai_run_id,
            "active_run_relpath": f"runs/{xai_run_id}",
            "model_key": manifest["model_key"],
            "target_column": manifest["target_column"],
            "manifest_sha256": manifest_sha256,
        },
        indent=2,
    )
    _atomic_write_text(xai_task_dir / "CURRENT_XAI.json", pointer)


def _publish_staged_xai(
    staged_root: Path,
    xai_task_dir: Path,
    xai_run_id: str,
    manifest: dict[str, Any],
    manifest_json: str,
) -> None:
    xai_task_dir.mkdir(parents=True, exist_ok=True)
    runs_dir = xai_task_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    run_dir = runs_dir / xai_run_id
    backup_dir = xai_task_dir / f".backup_{xai_run_id}"
    manifest_sha256 = hashlib.sha256(manifest_json.encode("utf-8")).hexdigest()

    shutil.move(str(staged_root), str(run_dir))

    artifact_names = (
        "shap_global_importance.json",
        "shap_local_explanations.json",
        "lime_local_explanations.json",
        "additivity_validation.json",
        "jaccard_agreement.json",
        "stability_metrics.json",
        "xai_summary.json",
        "summary.md",
    )
    top_items = (*artifact_names, "manifests", "CURRENT_XAI.json")
    backed_up: list[str] = []
    backup_dir.mkdir(parents=True, exist_ok=True)

    try:
        for name in top_items:
            existing = xai_task_dir / name
            if existing.exists():
                shutil.move(str(existing), str(backup_dir / name))
                backed_up.append(name)

        for fname in artifact_names:
            _link_or_copy_file(run_dir / fname, xai_task_dir / fname)
        _link_or_copy_tree(run_dir / "manifests", xai_task_dir / "manifests")

        _write_xai_completion_markers(
            run_dir=run_dir,
            xai_task_dir=xai_task_dir,
            xai_run_id=xai_run_id,
            manifest=manifest,
            manifest_sha256=manifest_sha256,
        )
    except Exception:
        for name in top_items:
            partial = xai_task_dir / name
            if partial.is_dir():
                shutil.rmtree(partial, ignore_errors=True)
            elif partial.exists():
                partial.unlink(missing_ok=True)
        for name in backed_up:
            src = backup_dir / name
            if src.exists():
                shutil.move(str(src), str(xai_task_dir / name))
        shutil.rmtree(run_dir, ignore_errors=True)
        raise
    finally:
        shutil.rmtree(backup_dir, ignore_errors=True)


def _render_model_xai_markdown(summary: dict[str, Any]) -> str:
    add = summary["additivity"]
    jac = summary["jaccard_agreement"]
    stab = summary["stability"]
    mem = summary["memory_usage"]
    add_text = (
        f"{add['status']} (`max={add['max_abs_residual_predicted_class']:.3e}` in `{add['output_space']}`)"
        if add.get("available")
        else f"{add['status']} ({add.get('reason', 'N/A')})"
    )
    lines = [
        f"# XAI Report — {summary['model_display_name']} (`{summary['target_column']}`)",
        "",
        f"- **XAI Run ID:** `{summary['xai_run_id']}`",
        f"- **Model Run ID:** `{summary['model_run_id']}`",
        f"- **Split Run ID:** `{summary['split_run_id']}` (`sampling_mode={summary['sampling_mode']}`)",
        f"- **Explained Test Instances:** `{summary['explained_instance_count']}` (bounded subset, not full dataset)",
        f"- **Training Background Size (LIME / MLP):** `{summary['background_sample_count']}` / `{summary['mlp_background_sample_count']}`",
        f"- **SHAP Method:** `{summary['shap_method']['explainer_class']}`",
        f"- **LIME Method:** `LimeTabularExplainer` (`num_samples={summary['lime_num_samples']}`)",
        f"- **SHAP Additivity:** {add_text}",
        f"- **Mean SHAP–LIME Jaccard@5 / @10:** `{jac['mean_jaccard_at_5']}` / `{jac['mean_jaccard_at_10']}`",
        f"- **LIME Multi-Seed Stability (Jaccard@5 / @10 / Spearman):** "
        f"`{stab['lime_multi_seed']['mean_jaccard_at_5']}` / "
        f"`{stab['lime_multi_seed']['mean_jaccard_at_10']}` / "
        f"`{stab['lime_multi_seed']['mean_spearman_rho']}`",
        f"- **Perturbation Prediction Consistency:** `{stab['perturbation']['prediction_match_rate']}`",
        f"- **Perturbation SHAP Stability (Jaccard@5 / @10 / Spearman):** "
        f"`{stab['perturbation']['shap_mean_jaccard_at_5']}` / "
        f"`{stab['perturbation']['shap_mean_jaccard_at_10']}` / "
        f"`{stab['perturbation']['shap_mean_spearman_rho']}`",
        f"- **Perturbation LIME Stability (Jaccard@5 / @10 / Spearman):** "
        f"`{stab['perturbation']['lime_mean_jaccard_at_5']}` / "
        f"`{stab['perturbation']['lime_mean_jaccard_at_10']}` / "
        f"`{stab['perturbation']['lime_mean_spearman_rho']}`",
        f"- **Peak RSS (MiB) / Duration (s):** `{mem['peak_rss_mb']}` / `{summary['execution_time_sec']}`",
        "",
        "## Top Global SHAP Features (Mean |φ| on Predicted Class)",
        "",
        "| Rank | Feature | Mean |φ| |",
        "| --- | --- | ---: |",
    ]
    for item in summary["top_global_features"][:10]:
        lines.append(f"| {item['rank']} | {item['feature_name']} | {item['abs_attribution']:.6f} |")
    lines.append("")
    return "\n".join(lines)


def run_model_xai_experiment(
    processed_dir: Path,
    split_task_dir: Path,
    model_task_dir: Path,
    xai_root_dir: Path,
    mapping_cfg: LabelMappingConfig,
    explain_instances: int = DEFAULT_EXPLAIN_INSTANCES,
    background_samples: int = DEFAULT_BACKGROUND_SAMPLES,
    mlp_background_samples: int = DEFAULT_MLP_BACKGROUND_SAMPLES,
    lime_num_samples: int = DEFAULT_LIME_NUM_SAMPLES,
    perturbation_scale: float = DEFAULT_PERTURBATION_SCALE,
    random_state: int = 42,
    chunk_size: int = 50_000,
    sampling_interval_sec: float = 0.25,
    min_available_ram_mb: float = 256.0,
    preloaded_dataset: SampledSplitDataset | None = None,
) -> dict[str, Any]:
    """Run SHAP, LIME, additivity, Jaccard, and stability checks on one saved M3 model."""
    ensure_sufficient_available_memory(min_available_ram_mb)
    start_time = time.perf_counter()

    loaded = load_trained_model_artifact(model_task_dir)
    meta = loaded["metadata"]
    bundle = loaded["bundle"]
    pipeline = bundle["pipeline"]
    model_key = str(meta["model_key"])
    target_column = str(meta["target_column"])
    feature_columns: list[str] = list(bundle["feature_columns"])
    selected_features: list[str] = list(meta["selected_features"])
    label_names: list[str] = list(bundle["label_names"])

    xai_task_dir = xai_root_dir / target_column / model_key
    xai_run_id = f"xai_{model_key}_{uuid.uuid4().hex[:10]}"
    staged_root = xai_task_dir / f".staging_{xai_run_id}"
    if staged_root.exists():
        shutil.rmtree(staged_root)
    staged_root.mkdir(parents=True, exist_ok=True)

    try:
        with MemoryMonitor(sampling_interval_sec=sampling_interval_sec) as monitor:
            dataset = preloaded_dataset or load_capped_split_dataset(
                processed_dir=processed_dir,
                split_task_dir=split_task_dir,
                mapping_cfg=mapping_cfg,
                target_column=target_column,
                train_cap_per_class=meta["train_cap_per_class"],
                test_cap_per_class=meta["test_cap_per_class"],
                random_state=int(meta["random_state"]),
                chunk_size=chunk_size,
                monitor=monitor,
            )
            if dataset.split_run_id != meta["split_run_id"]:
                raise RuntimeError(
                    f"Split run mismatch: model trained on {meta['split_run_id']!r}, "
                    f"active split is {dataset.split_run_id!r}."
                )

            X_tr_df = validate_feature_frame(dataset.X_train, feature_columns)
            X_te_df = validate_feature_frame(dataset.X_test, feature_columns)

            bg_idx = _select_deterministic_class_balanced_indices(
                dataset.y_train, min(background_samples, len(dataset.y_train)), random_state
            )
            eval_idx = _select_deterministic_class_balanced_indices(
                dataset.y_test, min(explain_instances, len(dataset.y_test)), random_state + 1
            )

            X_bg_raw = X_tr_df.iloc[bg_idx].to_numpy(dtype=np.float32, copy=False)
            X_eval_raw = X_te_df.iloc[eval_idx].to_numpy(dtype=np.float32, copy=False)
            y_eval_true = dataset.y_test[eval_idx]
            eval_file_ids = dataset.test_file_ids[eval_idx]
            eval_row_numbers = dataset.test_row_numbers[eval_idx]

            # Verify predictions BEFORE computing explanations
            y_eval_pred = np.asarray(pipeline.predict(X_eval_raw), dtype=np.int64)
            y_eval_proba = np.asarray(pipeline.predict_proba(X_eval_raw), dtype=np.float64)

            preprocessor = pipeline.named_steps["preprocessor"]
            classifier = pipeline.named_steps["classifier"]
            X_bg_pre = np.asarray(preprocessor.transform(X_bg_raw), dtype=np.float64)
            X_eval_pre = np.asarray(preprocessor.transform(X_eval_raw), dtype=np.float64)

            if X_bg_pre.shape[1] != len(selected_features):
                raise RuntimeError(
                    f"Preprocessed feature count {X_bg_pre.shape[1]} != selected_features {len(selected_features)}."
                )

            n_classes = len(label_names)
            shap_3d, ev_2d, shap_meta, additivity_inputs = _compute_shap_attributions(
                model_key=model_key,
                classifier=classifier,
                X_bg_pre=X_bg_pre,
                X_eval_pre=X_eval_pre,
                n_classes=n_classes,
                random_state=random_state,
                mlp_bg_samples=mlp_background_samples,
            )
            monitor.sample_now()

            if additivity_inputs["supported"]:
                additivity = compute_tree_shap_additivity(
                    shap_values_3d=shap_3d,
                    expected_values_2d=additivity_inputs["expected_2d"],
                    model_outputs=additivity_inputs["model_outputs"],
                    predicted_classes=y_eval_pred,
                    output_space=additivity_inputs["output_space"],
                    is_binary_single_margin=bool(additivity_inputs["is_binary_single_margin"]),
                    tolerance=DEFAULT_ADDITIVITY_TOLERANCE,
                )
            else:
                additivity = {
                    "status": "unavailable",
                    "available": False,
                    "reason": (
                        "TreeSHAP additivity check applies only to supported TreeExplainer models "
                        "(RF and XGBoost); MLP uses model-agnostic PermutationExplainer."
                    ),
                    "output_space": additivity_inputs["output_space"],
                }

            # LIME explanations on exact same test instances & predicted classes
            lime_weights_seed1 = _explain_instances_lime(
                X_bg_pre=X_bg_pre,
                X_eval_pre=X_eval_pre,
                target_classes=y_eval_pred,
                predict_proba_fn=classifier.predict_proba,
                feature_names=selected_features,
                class_names=label_names,
                num_samples=lime_num_samples,
                seed=random_state,
            )
            monitor.sample_now()

            # Multi-seed LIME stability (second deterministic seed)
            second_seed = random_state + 101
            lime_weights_seed2 = _explain_instances_lime(
                X_bg_pre=X_bg_pre,
                X_eval_pre=X_eval_pre,
                target_classes=y_eval_pred,
                predict_proba_fn=classifier.predict_proba,
                feature_names=selected_features,
                class_names=label_names,
                num_samples=lime_num_samples,
                seed=second_seed,
            )

            # Bounded input perturbation in preprocessed training feature-std space
            bg_std = np.std(X_bg_pre, axis=0)
            noise_rng = np.random.default_rng(random_state + 303)
            X_eval_pert = X_eval_pre + noise_rng.normal(
                loc=0.0, scale=perturbation_scale * bg_std, size=X_eval_pre.shape
            )
            y_pert_pred = np.asarray(classifier.predict(X_eval_pert), dtype=np.int64)
            pert_shap_3d, _, _, _ = _compute_shap_attributions(
                model_key=model_key,
                classifier=classifier,
                X_bg_pre=X_bg_pre,
                X_eval_pre=X_eval_pert,
                n_classes=n_classes,
                random_state=random_state,
                mlp_bg_samples=mlp_background_samples,
            )
            lime_weights_pert = _explain_instances_lime(
                X_bg_pre=X_bg_pre,
                X_eval_pre=X_eval_pert,
                target_classes=y_eval_pred,
                predict_proba_fn=classifier.predict_proba,
                feature_names=selected_features,
                class_names=label_names,
                num_samples=lime_num_samples,
                seed=random_state,
            )
            monitor.sample_now()

            # Assemble per-instance SHAP, LIME, Jaccard, Stability, and per-class summaries
            n_eval = len(X_eval_pre)
            pred_shap_vectors = np.stack(
                [shap_3d[i, :, int(y_eval_pred[i])] for i in range(n_eval)], axis=0
            )
            global_abs_mean = np.mean(np.abs(pred_shap_vectors), axis=0)
            top_global = _ranked_feature_entries(global_abs_mean, selected_features, top_n=20)

            shap_local_records: list[dict[str, Any]] = []
            lime_local_records: list[dict[str, Any]] = []
            jaccard_records: list[dict[str, Any]] = []
            lime_seed_j5: list[float] = []
            lime_seed_j10: list[float] = []
            lime_seed_rho: list[float | None] = []
            shap_pert_j5: list[float] = []
            shap_pert_j10: list[float] = []
            shap_pert_rho: list[float | None] = []
            lime_pert_j5: list[float] = []
            lime_pert_j10: list[float] = []
            lime_pert_rho: list[float | None] = []
            per_class_buckets: dict[str, dict[str, list[Any]]] = {}

            for i in range(n_eval):
                pred_cls_id = int(y_eval_pred[i])
                true_cls_id = int(y_eval_true[i])
                pred_label = label_names[pred_cls_id]
                true_label = label_names[true_cls_id]

                shap_vec = shap_3d[i, :, pred_cls_id]
                lime_vec = lime_weights_seed1[i]
                pert_shap_vec = pert_shap_3d[i, :, pred_cls_id]

                j5 = compute_jaccard_at_k(shap_vec, lime_vec, selected_features, 5)
                j10 = compute_jaccard_at_k(shap_vec, lime_vec, selected_features, 10)

                ms5 = compute_pairwise_top_k_jaccard(lime_vec, lime_weights_seed2[i], selected_features, 5)
                ms10 = compute_pairwise_top_k_jaccard(lime_vec, lime_weights_seed2[i], selected_features, 10)
                ms_rho = compute_spearman_rank_stability(lime_vec, lime_weights_seed2[i])

                sp5 = compute_pairwise_top_k_jaccard(shap_vec, pert_shap_vec, selected_features, 5)
                sp10 = compute_pairwise_top_k_jaccard(shap_vec, pert_shap_vec, selected_features, 10)
                sp_rho = compute_spearman_rank_stability(shap_vec, pert_shap_vec)

                lp5 = compute_pairwise_top_k_jaccard(lime_vec, lime_weights_pert[i], selected_features, 5)
                lp10 = compute_pairwise_top_k_jaccard(lime_vec, lime_weights_pert[i], selected_features, 10)
                lp_rho = compute_spearman_rank_stability(lime_vec, lime_weights_pert[i])

                lime_seed_j5.append(ms5["jaccard"])
                lime_seed_j10.append(ms10["jaccard"])
                lime_seed_rho.append(ms_rho)
                shap_pert_j5.append(sp5["jaccard"])
                shap_pert_j10.append(sp10["jaccard"])
                shap_pert_rho.append(sp_rho)
                lime_pert_j5.append(lp5["jaccard"])
                lime_pert_j10.append(lp10["jaccard"])
                lime_pert_rho.append(lp_rho)

                lineage_meta = {
                    "instance_index": i,
                    "source_file_id": int(eval_file_ids[i]),
                    "source_row_number": int(eval_row_numbers[i]),
                    "true_label": true_label,
                    "predicted_label": pred_label,
                    "predicted_probability": round(float(y_eval_proba[i, pred_cls_id]), 6),
                }

                shap_local_records.append(
                    {
                        **lineage_meta,
                        "expected_base_value": round(float(ev_2d[i, pred_cls_id]), 6),
                        "top_features": _ranked_feature_entries(
                            shap_vec, selected_features, X_eval_pre[i], top_n=10
                        ),
                    }
                )
                lime_local_records.append(
                    {
                        **lineage_meta,
                        "top_features": _ranked_feature_entries(
                            lime_vec, selected_features, X_eval_pre[i], top_n=10
                        ),
                    }
                )
                jaccard_records.append(
                    {
                        **lineage_meta,
                        "jaccard_at_5": j5["jaccard"],
                        "jaccard_at_10": j10["jaccard"],
                        "overlap_5": j5["overlap_features"],
                        "overlap_10": j10["overlap_features"],
                    }
                )

                bucket = per_class_buckets.setdefault(
                    pred_label,
                    {"count": [], "j5": [], "j10": [], "ms5": [], "sp5": []},
                )
                bucket["count"].append(1)
                bucket["j5"].append(j5["jaccard"])
                bucket["j10"].append(j10["jaccard"])
                bucket["ms5"].append(ms5["jaccard"])
                bucket["sp5"].append(sp5["jaccard"])

            per_class_summary = {
                cls_name: {
                    "explained_count": len(b["count"]),
                    "mean_shap_lime_jaccard_5": _safe_mean(b["j5"]),
                    "mean_shap_lime_jaccard_10": _safe_mean(b["j10"]),
                    "mean_lime_multi_seed_jaccard_5": _safe_mean(b["ms5"]),
                    "mean_shap_perturbation_jaccard_5": _safe_mean(b["sp5"]),
                }
                for cls_name, b in per_class_buckets.items()
            }

            jaccard_summary = {
                "mean_jaccard_at_5": _safe_mean([r["jaccard_at_5"] for r in jaccard_records]),
                "min_jaccard_at_5": round(float(min(r["jaccard_at_5"] for r in jaccard_records)), 6),
                "max_jaccard_at_5": round(float(max(r["jaccard_at_5"] for r in jaccard_records)), 6),
                "mean_jaccard_at_10": _safe_mean([r["jaccard_at_10"] for r in jaccard_records]),
                "min_jaccard_at_10": round(float(min(r["jaccard_at_10"] for r in jaccard_records)), 6),
                "max_jaccard_at_10": round(float(max(r["jaccard_at_10"] for r in jaccard_records)), 6),
                "per_instance": jaccard_records,
            }

            stability_summary = {
                "lime_multi_seed": {
                    "seeds": [int(random_state), int(second_seed)],
                    "mean_jaccard_at_5": _safe_mean(lime_seed_j5),
                    "mean_jaccard_at_10": _safe_mean(lime_seed_j10),
                    "mean_spearman_rho": _safe_mean(lime_seed_rho),
                },
                "perturbation": {
                    "noise_scale_fraction_of_train_std": perturbation_scale,
                    "prediction_match_count": int(np.count_nonzero(y_pert_pred == y_eval_pred)),
                    "total_instances": int(n_eval),
                    "prediction_match_rate": round(
                        float(np.count_nonzero(y_pert_pred == y_eval_pred) / n_eval), 6
                    ),
                    "shap_mean_jaccard_at_5": _safe_mean(shap_pert_j5),
                    "shap_mean_jaccard_at_10": _safe_mean(shap_pert_j10),
                    "shap_mean_spearman_rho": _safe_mean(shap_pert_rho),
                    "lime_mean_jaccard_at_5": _safe_mean(lime_pert_j5),
                    "lime_mean_jaccard_at_10": _safe_mean(lime_pert_j10),
                    "lime_mean_spearman_rho": _safe_mean(lime_pert_rho),
                },
            }

        mem_report = monitor.report()
        elapsed_sec = round(time.perf_counter() - start_time, 3)

        xai_summary: dict[str, Any] = {
            "xai_run_id": xai_run_id,
            "model_run_id": str(meta["model_run_id"]),
            "model_key": model_key,
            "model_display_name": str(meta["model_display_name"]),
            "target_column": target_column,
            "dataset_run_id": str(meta["dataset_run_id"]),
            "split_run_id": str(meta["split_run_id"]),
            "sampling_mode": str(meta["sampling_mode"]),
            "explanation_scope": "bounded_test_sample_only",
            "explained_instance_count": int(n_eval),
            "background_sample_count": int(len(X_bg_pre)),
            "mlp_background_sample_count": int(min(mlp_background_samples, len(X_bg_pre)))
            if model_key == "mlp"
            else None,
            "lime_num_samples": int(lime_num_samples),
            "input_feature_count": len(feature_columns),
            "retained_feature_count": len(selected_features),
            "retained_feature_names": selected_features,
            "shap_method": shap_meta,
            "additivity": additivity,
            "jaccard_agreement": {
                k: v for k, v in jaccard_summary.items() if k != "per_instance"
            },
            "stability": stability_summary,
            "per_class_summary": per_class_summary,
            "top_global_features": top_global,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "execution_time_sec": elapsed_sec,
            "memory_usage": {
                "method": mem_report.method,
                "sampling_interval_sec": mem_report.sampling_interval_sec,
                "initial_rss_mb": mem_report.initial_rss_mb,
                "peak_rss_mb": mem_report.peak_rss_mb,
                "final_rss_mb": mem_report.final_rss_mb,
                "sample_count": mem_report.sample_count,
                "host_total_mb": mem_report.host_total_mb,
                "host_available_at_start_mb": mem_report.host_available_at_start_mb,
                "host_available_at_end_mb": mem_report.host_available_at_end_mb,
            },
        }

        shap_global_payload = {
            "xai_run_id": xai_run_id,
            "model_key": model_key,
            "target_column": target_column,
            "method": shap_meta,
            "retained_feature_count": len(selected_features),
            "ranked_features": _ranked_feature_entries(
                global_abs_mean, selected_features, top_n=len(selected_features)
            ),
        }
        shap_local_payload = {
            "xai_run_id": xai_run_id,
            "model_key": model_key,
            "target_column": target_column,
            "method": shap_meta,
            "instances": shap_local_records,
        }
        lime_local_payload = {
            "xai_run_id": xai_run_id,
            "model_key": model_key,
            "target_column": target_column,
            "background_sample_count": int(len(X_bg_pre)),
            "num_samples": int(lime_num_samples),
            "seed": int(random_state),
            "instances": lime_local_records,
        }

        summary_md = _render_model_xai_markdown(xai_summary)

        _atomic_write_text(
            staged_root / "shap_global_importance.json", json.dumps(shap_global_payload, indent=2)
        )
        _atomic_write_text(
            staged_root / "shap_local_explanations.json", json.dumps(shap_local_payload, indent=2)
        )
        _atomic_write_text(
            staged_root / "lime_local_explanations.json", json.dumps(lime_local_payload, indent=2)
        )
        _atomic_write_text(
            staged_root / "additivity_validation.json", json.dumps(additivity, indent=2)
        )
        _atomic_write_text(
            staged_root / "jaccard_agreement.json", json.dumps(jaccard_summary, indent=2)
        )
        _atomic_write_text(
            staged_root / "stability_metrics.json", json.dumps(stability_summary, indent=2)
        )
        _atomic_write_text(staged_root / "xai_summary.json", json.dumps(xai_summary, indent=2))
        _atomic_write_text(staged_root / "summary.md", summary_md)

        artifact_files = (
            "shap_global_importance.json",
            "shap_local_explanations.json",
            "lime_local_explanations.json",
            "additivity_validation.json",
            "jaccard_agreement.json",
            "stability_metrics.json",
            "xai_summary.json",
            "summary.md",
        )
        checksums = {fname: sha256_file(staged_root / fname) for fname in artifact_files}
        manifest = {
            "manifest_version": 1,
            "xai_run_id": xai_run_id,
            "model_run_id": str(meta["model_run_id"]),
            "model_key": model_key,
            "target_column": target_column,
            "checksums": checksums,
        }
        manifest_json = json.dumps(manifest, indent=2)
        _atomic_write_text(staged_root / "manifests" / "xai_manifest.json", manifest_json)

        _publish_staged_xai(
            staged_root=staged_root,
            xai_task_dir=xai_task_dir,
            xai_run_id=xai_run_id,
            manifest=manifest,
            manifest_json=manifest_json,
        )
        return xai_summary
    except Exception:
        shutil.rmtree(staged_root, ignore_errors=True)
        raise


def _render_aggregate_xai_markdown(aggregate: dict[str, Any]) -> str:
    lines = [
        "# Explainable AI (M4) Aggregate Comparison Report",
        "",
        f"- **Generated UTC:** `{aggregate['generated_at_utc']}`",
        f"- **Scope:** `{aggregate['scope']}`",
        f"- **Completed Combinations:** `{aggregate['completed_count']}` / `{aggregate['requested_count']}`",
        "",
        "| Task | Model | Run ID | Explained | SHAP Method | Additivity | Jaccard@5 | Jaccard@10 | LIME Seed J@5 | SHAP Pert J@5 | Peak RSS (MiB) | Time (s) |",
        "| --- | --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in aggregate["results"]:
        add = item["additivity"]
        add_col = (
            f"{add['status']} ({add['max_abs_residual_predicted_class']:.2e})"
            if add.get("available")
            else "unavailable"
        )
        lines.append(
            f"| `{item['target_column']}` | {item['model_display_name']} | `{item['xai_run_id']}` | "
            f"{item['explained_instance_count']} | `{item['shap_method']['explainer_class']}` | "
            f"{add_col} | {item['jaccard_agreement']['mean_jaccard_at_5']} | "
            f"{item['jaccard_agreement']['mean_jaccard_at_10']} | "
            f"{item['stability']['lime_multi_seed']['mean_jaccard_at_5']} | "
            f"{item['stability']['perturbation']['shap_mean_jaccard_at_5']} | "
            f"{item['memory_usage']['peak_rss_mb']} | {item['execution_time_sec']} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_all_saved_models_xai(
    processed_dir: Path,
    splits_dir: Path,
    models_dir: Path,
    xai_root_dir: Path,
    mapping_cfg: LabelMappingConfig,
    targets: Sequence[str] = ("label_9", "label_15"),
    model_keys: Sequence[str] = SUPPORTED_MODELS,
    explain_instances: int = DEFAULT_EXPLAIN_INSTANCES,
    background_samples: int = DEFAULT_BACKGROUND_SAMPLES,
    mlp_background_samples: int = DEFAULT_MLP_BACKGROUND_SAMPLES,
    lime_num_samples: int = DEFAULT_LIME_NUM_SAMPLES,
    perturbation_scale: float = DEFAULT_PERTURBATION_SCALE,
    random_state: int = 42,
    chunk_size: int = 50_000,
    sampling_interval_sec: float = 0.25,
    min_available_ram_mb: float = 256.0,
    reports_tables_dir: Path | None = None,
) -> dict[str, Any]:
    """Run bounded M4 XAI across saved model/task combinations and export aggregate summary."""
    dataset_cache: dict[tuple[Any, ...], SampledSplitDataset] = {}
    results: list[dict[str, Any]] = []
    incomplete: list[dict[str, str]] = []
    requested = 0

    for target_col in targets:
        split_task_dir = splits_dir / target_col
        for model_key in model_keys:
            requested += 1
            model_task_dir = models_dir / target_col / model_key
            try:
                loaded = load_trained_model_artifact(model_task_dir)
                meta = loaded["metadata"]
                cache_key = (
                    target_col,
                    meta["split_run_id"],
                    meta["train_cap_per_class"],
                    meta["test_cap_per_class"],
                    int(meta["random_state"]),
                )
                if cache_key not in dataset_cache:
                    dataset_cache[cache_key] = load_capped_split_dataset(
                        processed_dir=processed_dir,
                        split_task_dir=split_task_dir,
                        mapping_cfg=mapping_cfg,
                        target_column=target_col,
                        train_cap_per_class=meta["train_cap_per_class"],
                        test_cap_per_class=meta["test_cap_per_class"],
                        random_state=int(meta["random_state"]),
                        chunk_size=chunk_size,
                    )

                res = run_model_xai_experiment(
                    processed_dir=processed_dir,
                    split_task_dir=split_task_dir,
                    model_task_dir=model_task_dir,
                    xai_root_dir=xai_root_dir,
                    mapping_cfg=mapping_cfg,
                    explain_instances=explain_instances,
                    background_samples=background_samples,
                    mlp_background_samples=mlp_background_samples,
                    lime_num_samples=lime_num_samples,
                    perturbation_scale=perturbation_scale,
                    random_state=random_state,
                    chunk_size=chunk_size,
                    sampling_interval_sec=sampling_interval_sec,
                    min_available_ram_mb=min_available_ram_mb,
                    preloaded_dataset=dataset_cache[cache_key],
                )
                results.append(res)
            except Exception as exc:
                incomplete.append(
                    {
                        "target_column": str(target_col),
                        "model_key": str(model_key),
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )

    aggregate = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "bounded_test_samples_from_class_capped_m3_models",
        "requested_count": requested,
        "completed_count": len(results),
        "incomplete": incomplete,
        "results": results,
    }
    if reports_tables_dir is not None:
        reports_tables_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write_text(
            reports_tables_dir / "xai_quality_summary.json", json.dumps(aggregate, indent=2)
        )
        _atomic_write_text(
            reports_tables_dir / "xai_quality_summary.md", _render_aggregate_xai_markdown(aggregate)
        )
    return aggregate


def validate_completed_xai_output(xai_task_dir: Path) -> dict[str, Any]:
    """Verify CURRENT_XAI.json, _SUCCESS.json markers, and every XAI artifact SHA-256."""
    pointer_path = xai_task_dir / "CURRENT_XAI.json"
    if not pointer_path.is_file():
        raise RuntimeError(f"Incomplete XAI directory {xai_task_dir}: missing CURRENT_XAI.json.")

    pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
    if pointer.get("status") != "completed":
        raise RuntimeError(f"CURRENT_XAI.json status is not 'completed': {pointer.get('status')!r}.")

    run_dir = xai_task_dir / str(pointer["active_run_relpath"])
    run_success_path = run_dir / "_SUCCESS.json"
    top_success_path = xai_task_dir / "manifests" / "_SUCCESS.json"
    run_manifest_path = run_dir / "manifests" / "xai_manifest.json"
    top_manifest_path = xai_task_dir / "manifests" / "xai_manifest.json"

    for req in (run_success_path, top_success_path, run_manifest_path, top_manifest_path):
        if not req.is_file():
            raise RuntimeError(f"Incomplete XAI output: missing required file {req}.")

    run_success = json.loads(run_success_path.read_text(encoding="utf-8"))
    top_success = json.loads(top_success_path.read_text(encoding="utf-8"))
    expected_sha = str(pointer["manifest_sha256"])
    if (
        run_success.get("manifest_sha256") != expected_sha
        or top_success.get("manifest_sha256") != expected_sha
        or run_success.get("xai_run_id") != pointer.get("active_xai_run_id")
    ):
        raise RuntimeError("XAI completion markers do not match active run manifest or ID.")

    run_text = run_manifest_path.read_text(encoding="utf-8")
    top_text = top_manifest_path.read_text(encoding="utf-8")
    if (
        hashlib.sha256(run_text.encode("utf-8")).hexdigest() != expected_sha
        or hashlib.sha256(top_text.encode("utf-8")).hexdigest() != expected_sha
    ):
        raise RuntimeError("xai_manifest.json checksum mismatch against _SUCCESS.json.")

    manifest = json.loads(run_text)
    for base_dir in (run_dir, xai_task_dir):
        for fname, expected_file_sha in manifest["checksums"].items():
            fpath = base_dir / fname
            if not fpath.is_file():
                raise RuntimeError(f"Missing XAI artifact file: {fpath}.")
            if sha256_file(fpath) != expected_file_sha:
                raise RuntimeError(f"SHA-256 checksum mismatch for {fpath}.")

    return manifest
