"""Milestone M3: Memory-safe model training, serialization, and versioned artifact publication."""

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
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from explainable_nids.config import LabelMappingConfig
from explainable_nids.data.schema import sha256_file
from explainable_nids.memory import MemoryMonitor, ensure_sufficient_available_memory
from explainable_nids.models.evaluation import (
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
from explainable_nids.preprocessing.pipeline import (
    build_mlp_preprocessing_pipeline,
    build_tree_preprocessing_pipeline,
    get_removed_zero_variance_features,
    get_selected_feature_names,
    validate_feature_frame,
)

ModelKey = Literal["rf", "xgboost", "mlp"]
SUPPORTED_MODELS: tuple[ModelKey, ...] = ("rf", "xgboost", "mlp")

MODEL_DISPLAY_NAMES: dict[ModelKey, str] = {
    "rf": "Random Forest",
    "xgboost": "XGBoost (hist)",
    "mlp": "Multi-Layer Perceptron (MLP)",
}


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


def _bounded_n_jobs(requested_jobs: int) -> int:
    if requested_jobs <= 0:
        raise ValueError(f"n_jobs must be positive; got {requested_jobs}.")
    cpu_count = os.cpu_count() or 1
    return min(int(requested_jobs), max(1, cpu_count))


def build_model_pipeline(
    model_key: ModelKey,
    n_classes: int,
    random_state: int = 42,
    n_jobs: int = 2,
    rf_n_estimators: int = 100,
    xgb_n_estimators: int = 100,
    mlp_hidden_layers: tuple[int, ...] = (64, 32),
    mlp_max_iter: int = 50,
    mlp_batch_size: int = 256,
    mlp_early_stopping: bool = True,
) -> tuple[Pipeline, dict[str, Any]]:
    """Construct a preprocessing + estimator sklearn Pipeline with bounded parallelism."""
    if model_key not in SUPPORTED_MODELS:
        raise ValueError(f"Unsupported model_key {model_key!r}; expected one of {SUPPORTED_MODELS}.")

    bounded_jobs = _bounded_n_jobs(n_jobs)
    if model_key == "rf":
        preprocessor = build_tree_preprocessing_pipeline()
        estimator = RandomForestClassifier(
            n_estimators=rf_n_estimators,
            random_state=random_state,
            n_jobs=bounded_jobs,
        )
        cfg = {
            "model_key": model_key,
            "estimator_class": "RandomForestClassifier",
            "preprocessing": "tree (median SimpleImputer + VarianceThreshold)",
            "n_estimators": rf_n_estimators,
            "n_jobs": bounded_jobs,
            "random_state": random_state,
        }
    elif model_key == "xgboost":
        preprocessor = build_tree_preprocessing_pipeline()
        objective = "multi:softprob" if n_classes > 2 else "binary:logistic"
        estimator = XGBClassifier(
            n_estimators=xgb_n_estimators,
            tree_method="hist",
            objective=objective,
            eval_metric="mlogloss" if n_classes > 2 else "logloss",
            n_jobs=bounded_jobs,
            random_state=random_state,
        )
        cfg = {
            "model_key": model_key,
            "estimator_class": "XGBClassifier",
            "preprocessing": "tree (median SimpleImputer + VarianceThreshold)",
            "n_estimators": xgb_n_estimators,
            "tree_method": "hist",
            "objective": objective,
            "n_jobs": bounded_jobs,
            "random_state": random_state,
        }
    else:
        preprocessor = build_mlp_preprocessing_pipeline()
        estimator = MLPClassifier(
            hidden_layer_sizes=mlp_hidden_layers,
            max_iter=mlp_max_iter,
            early_stopping=mlp_early_stopping,
            batch_size=mlp_batch_size,
            random_state=random_state,
        )
        cfg = {
            "model_key": model_key,
            "estimator_class": "MLPClassifier",
            "preprocessing": "mlp (median SimpleImputer + VarianceThreshold + StandardScaler)",
            "hidden_layer_sizes": list(mlp_hidden_layers),
            "max_iter": mlp_max_iter,
            "early_stopping": mlp_early_stopping,
            "batch_size": mlp_batch_size,
            "random_state": random_state,
        }

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", estimator),
        ]
    )
    return pipeline, cfg


def train_and_evaluate_in_memory(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    feature_columns: Sequence[str],
    label_names: Sequence[str],
    target_column: str,
    model_key: ModelKey,
    sampling_mode: str = "synthetic_or_in_memory",
    methodology_note: str = "Trained and evaluated strictly on supplied train/test split matrices.",
    random_state: int = 42,
    n_jobs: int = 2,
    rf_n_estimators: int = 100,
    xgb_n_estimators: int = 100,
    mlp_hidden_layers: tuple[int, ...] = (64, 32),
    mlp_max_iter: int = 50,
    mlp_batch_size: int = 256,
) -> tuple[Pipeline, EvaluationReport, dict[str, Any]]:
    """Train a leakage-checked model pipeline strictly on X_train and evaluate on X_test."""
    X_tr = validate_feature_frame(X_train, feature_columns)
    X_te = validate_feature_frame(X_test, feature_columns)
    y_tr = np.asarray(y_train, dtype=np.int32)
    y_te = np.asarray(y_test, dtype=np.int32)

    n_classes = len(label_names)
    unique_tr = np.unique(y_tr)
    if not np.array_equal(unique_tr, np.arange(n_classes, dtype=np.int32)):
        raise ValueError(
            f"y_train must contain contiguous labels 0..{n_classes - 1}; got {unique_tr.tolist()}."
        )

    # Guard MLP early_stopping when tiny datasets/classes cannot hold a >= 2-class validation slice
    class_counts = np.bincount(y_tr, minlength=n_classes)
    use_early_stopping = model_key == "mlp" and len(y_tr) >= 50 and int(class_counts.min()) >= 10
    effective_batch_size = min(mlp_batch_size, max(1, len(y_tr) // 2))

    pipeline, cfg = build_model_pipeline(
        model_key=model_key,
        n_classes=n_classes,
        random_state=random_state,
        n_jobs=n_jobs,
        rf_n_estimators=rf_n_estimators,
        xgb_n_estimators=xgb_n_estimators,
        mlp_hidden_layers=mlp_hidden_layers,
        mlp_max_iter=mlp_max_iter,
        mlp_batch_size=effective_batch_size,
        mlp_early_stopping=use_early_stopping,
    )

    t0 = time.perf_counter()
    pipeline.fit(X_tr.to_numpy(dtype=np.float32, copy=False), y_tr)
    fit_sec = round(time.perf_counter() - t0, 3)

    t1 = time.perf_counter()
    y_pred = pipeline.predict(X_te.to_numpy(dtype=np.float32, copy=False))
    predict_sec = round(time.perf_counter() - t1, 3)

    pre_pipe = pipeline.named_steps["preprocessor"]
    selected_features = get_selected_feature_names(pre_pipe, feature_columns)
    removed_features = get_removed_zero_variance_features(pre_pipe, feature_columns)

    eval_report = evaluate_predictions(
        y_true=y_te,
        y_pred=y_pred,
        label_names=label_names,
        target_column=target_column,
        sampling_mode=sampling_mode,
        methodology_note=methodology_note,
    )

    runtime_info = {
        "training_config": cfg,
        "fit_time_sec": fit_sec,
        "predict_time_sec": predict_sec,
        "input_feature_count": len(feature_columns),
        "selected_feature_count": len(selected_features),
        "selected_features": selected_features,
        "removed_zero_variance_features": removed_features,
        "train_row_count": int(len(X_tr)),
        "test_row_count": int(len(X_te)),
    }
    return pipeline, eval_report, runtime_info


def _render_model_summary_markdown(
    metadata: dict[str, Any],
    training_config: dict[str, Any],
    evaluation: dict[str, Any],
    class_distributions: dict[str, Any],
) -> str:
    mem = metadata["memory_usage"]
    lines = [
        f"# Model Experiment Summary — {metadata['model_display_name']} (`{metadata['target_column']}`)",
        "",
        f"- **Model Run ID:** `{metadata['model_run_id']}`",
        f"- **Dataset Run ID:** `{metadata['dataset_run_id']}`",
        f"- **Split Run ID:** `{metadata['split_run_id']}`",
        f"- **Sampling Mode:** `{metadata['sampling_mode']}`",
        f"- **Train Rows / Test Rows:** `{metadata['train_row_count']}` / `{metadata['test_row_count']}`",
        f"- **Features (In -> Retained):** `{metadata['input_feature_count']}` -> `{metadata['selected_feature_count']}`",
        f"- **Removed Zero-Variance Features:** `{metadata['removed_zero_variance_features']}`",
        f"- **Accuracy:** `{evaluation['accuracy']:.6f}`",
        f"- **Macro F1:** `{evaluation['macro_f1']:.6f}`",
        f"- **Weighted F1:** `{evaluation['weighted_f1']:.6f}`",
        f"- **Benign FAR ({evaluation['benign_class_name']}):** `{evaluation['benign_far']:.6f}` "
        f"({evaluation['benign_false_alarms']} / {evaluation['benign_support']})",
        f"- **Macro One-vs-Rest FPR:** `{evaluation['macro_one_vs_rest_fpr']:.6f}`",
        f"- **Fit / Predict / Total Time (s):** `{metadata['fit_time_sec']}` / `{metadata['predict_time_sec']}` / `{metadata['execution_time_sec']}`",
        f"- **Peak RSS (MiB):** `{mem['peak_rss_mb']}`",
        "",
        f"> **Methodology Note:** {evaluation['methodology_note']}",
        "",
        "## Training Configuration",
        "",
        "```json",
        json.dumps(training_config, indent=2),
        "```",
        "",
        "## Per-Class Evaluation Metrics",
        "",
        "| Class | Support (Test) | Sampled / Full Train | Precision | Recall | F1 | OVR FPR |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    for cls_name, metrics in evaluation["per_class"].items():
        dist = class_distributions.get(cls_name, {})
        tr_pair = f"{dist.get('sampled_train_rows', '?')} / {dist.get('full_train_rows', '?')}"
        lines.append(
            f"| {cls_name} | {metrics['support']} | {tr_pair} | "
            f"{metrics['precision']:.4f} | {metrics['recall']:.4f} | {metrics['f1']:.4f} | "
            f"{metrics['one_vs_rest_fpr']:.6f} |"
        )
    lines.append("")
    return "\n".join(lines)


def _write_model_completion_markers(
    run_dir: Path,
    model_task_dir: Path,
    model_run_id: str,
    manifest: dict[str, Any],
    manifest_sha256: str,
) -> None:
    marker_payload = json.dumps(
        {
            "status": "completed",
            "model_run_id": model_run_id,
            "model_key": manifest["model_key"],
            "target_column": manifest["target_column"],
            "manifest_sha256": manifest_sha256,
            "dataset_run_id": manifest["dataset_run_id"],
            "split_run_id": manifest["split_run_id"],
            "sampling_mode": manifest["sampling_mode"],
        },
        indent=2,
    )
    _atomic_write_text(run_dir / "_SUCCESS.json", marker_payload)
    _atomic_write_text(model_task_dir / "manifests" / "_SUCCESS.json", marker_payload)
    pointer_payload = json.dumps(
        {
            "status": "completed",
            "active_model_run_id": model_run_id,
            "active_run_relpath": f"runs/{model_run_id}",
            "model_key": manifest["model_key"],
            "target_column": manifest["target_column"],
            "manifest_sha256": manifest_sha256,
        },
        indent=2,
    )
    _atomic_write_text(model_task_dir / "CURRENT_MODEL.json", pointer_payload)


def _publish_staged_model(
    staged_root: Path,
    model_task_dir: Path,
    model_run_id: str,
    manifest: dict[str, Any],
    manifest_json: str,
) -> None:
    model_task_dir.mkdir(parents=True, exist_ok=True)
    runs_dir = model_task_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    run_dir = runs_dir / model_run_id
    backup_dir = model_task_dir / f".backup_{model_run_id}"
    manifest_sha256 = hashlib.sha256(manifest_json.encode("utf-8")).hexdigest()

    shutil.move(str(staged_root), str(run_dir))

    top_items = (
        "model_pipeline.joblib",
        "model_metadata.json",
        "training_config.json",
        "class_distributions.json",
        "evaluation.json",
        "confusion_matrix.csv",
        "summary.md",
        "manifests",
        "CURRENT_MODEL.json",
    )
    backed_up: list[str] = []
    backup_dir.mkdir(parents=True, exist_ok=True)

    try:
        for name in top_items:
            existing = model_task_dir / name
            if existing.exists():
                shutil.move(str(existing), str(backup_dir / name))
                backed_up.append(name)

        for fname in (
            "model_pipeline.joblib",
            "model_metadata.json",
            "training_config.json",
            "class_distributions.json",
            "evaluation.json",
            "confusion_matrix.csv",
            "summary.md",
        ):
            _link_or_copy_file(run_dir / fname, model_task_dir / fname)
        _link_or_copy_tree(run_dir / "manifests", model_task_dir / "manifests")

        _write_model_completion_markers(
            run_dir=run_dir,
            model_task_dir=model_task_dir,
            model_run_id=model_run_id,
            manifest=manifest,
            manifest_sha256=manifest_sha256,
        )
    except Exception:
        for name in top_items:
            partial = model_task_dir / name
            if partial.is_dir():
                shutil.rmtree(partial, ignore_errors=True)
            elif partial.exists():
                partial.unlink(missing_ok=True)
        for name in backed_up:
            src = backup_dir / name
            if src.exists():
                shutil.move(str(src), str(model_task_dir / name))
        shutil.rmtree(run_dir, ignore_errors=True)
        raise
    finally:
        shutil.rmtree(backup_dir, ignore_errors=True)


def run_model_experiment(
    processed_dir: Path,
    split_task_dir: Path,
    models_root_dir: Path,
    mapping_cfg: LabelMappingConfig,
    target_column: str,
    model_key: ModelKey,
    train_cap_per_class: int | None = DEFAULT_TRAIN_CAP_PER_CLASS,
    test_cap_per_class: int | None = DEFAULT_TEST_CAP_PER_CLASS,
    random_state: int = 42,
    n_jobs: int = 2,
    rf_n_estimators: int = 100,
    xgb_n_estimators: int = 100,
    mlp_hidden_layers: tuple[int, ...] = (64, 32),
    mlp_max_iter: int = 50,
    mlp_batch_size: int = 256,
    chunk_size: int = 50_000,
    sampling_interval_sec: float = 0.25,
    min_available_ram_mb: float = 512.0,
    preloaded_dataset: SampledSplitDataset | None = None,
) -> dict[str, Any]:
    """Train one model against a validated M2 split and atomically publish artifacts."""
    if model_key not in SUPPORTED_MODELS:
        raise ValueError(f"Unsupported model_key {model_key!r}; expected one of {SUPPORTED_MODELS}.")

    ensure_sufficient_available_memory(min_available_ram_mb)
    start_time = time.perf_counter()

    model_task_dir = models_root_dir / target_column / model_key
    model_run_id = f"model_{model_key}_{uuid.uuid4().hex[:10]}"
    staged_root = model_task_dir / f".staging_{model_run_id}"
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
                train_cap_per_class=train_cap_per_class,
                test_cap_per_class=test_cap_per_class,
                random_state=random_state,
                chunk_size=chunk_size,
                monitor=monitor,
            )

            if dataset.sampling_mode == "class_capped_subset":
                methodology_note = (
                    f"Class-capped subset experiment (NOT a full-dataset benchmark): sampled up to "
                    f"{dataset.train_cap_per_class} train rows/class and {dataset.test_cap_per_class} "
                    f"test rows/class deterministically (seed={dataset.random_state}) from verified "
                    f"80:20 split {dataset.split_run_id}, preserving 100% of rare-class rows."
                )
            else:
                methodology_note = (
                    f"Full-split experiment on verified 80:20 split {dataset.split_run_id} "
                    f"(no classes exceeded cap; seed={dataset.random_state})."
                )

            pipeline, eval_report, runtime_info = train_and_evaluate_in_memory(
                X_train=dataset.X_train,
                y_train=dataset.y_train,
                X_test=dataset.X_test,
                y_test=dataset.y_test,
                feature_columns=dataset.feature_columns,
                label_names=dataset.label_names,
                target_column=target_column,
                model_key=model_key,
                sampling_mode=dataset.sampling_mode,
                methodology_note=methodology_note,
                random_state=random_state,
                n_jobs=n_jobs,
                rf_n_estimators=rf_n_estimators,
                xgb_n_estimators=xgb_n_estimators,
                mlp_hidden_layers=mlp_hidden_layers,
                mlp_max_iter=mlp_max_iter,
                mlp_batch_size=mlp_batch_size,
            )
            monitor.sample_now()

        mem_report = monitor.report()
        elapsed_sec = round(time.perf_counter() - start_time, 3)

        model_metadata: dict[str, Any] = {
            "model_run_id": model_run_id,
            "model_key": model_key,
            "model_display_name": MODEL_DISPLAY_NAMES[model_key],
            "target_column": target_column,
            "dataset_run_id": dataset.dataset_run_id,
            "cleaning_manifest_sha256": dataset.cleaning_manifest_sha256,
            "split_run_id": dataset.split_run_id,
            "split_manifest_sha256": dataset.split_manifest_sha256,
            "sampling_mode": dataset.sampling_mode,
            "train_cap_per_class": dataset.train_cap_per_class,
            "test_cap_per_class": dataset.test_cap_per_class,
            "random_state": dataset.random_state,
            "label_names": list(dataset.label_names),
            "feature_columns": list(dataset.feature_columns),
            "input_feature_count": runtime_info["input_feature_count"],
            "selected_feature_count": runtime_info["selected_feature_count"],
            "selected_features": runtime_info["selected_features"],
            "removed_zero_variance_features": runtime_info["removed_zero_variance_features"],
            "train_row_count": runtime_info["train_row_count"],
            "test_row_count": runtime_info["test_row_count"],
            "lineage_overlap_count": dataset.lineage_overlap_count,
            "fit_time_sec": runtime_info["fit_time_sec"],
            "predict_time_sec": runtime_info["predict_time_sec"],
            "execution_time_sec": elapsed_sec,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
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

        training_config = runtime_info["training_config"]
        evaluation_dict = eval_report.to_dict()
        summary_md = _render_model_summary_markdown(
            metadata=model_metadata,
            training_config=training_config,
            evaluation=evaluation_dict,
            class_distributions=dataset.class_distributions,
        )

        # Save artifact bundle into staged directory
        joblib_path = staged_root / "model_pipeline.joblib"
        joblib.dump(
            {
                "pipeline": pipeline,
                "feature_columns": list(dataset.feature_columns),
                "label_names": list(dataset.label_names),
                "target_column": target_column,
                "model_key": model_key,
            },
            joblib_path,
            compress=3,
        )
        _atomic_write_text(staged_root / "model_metadata.json", json.dumps(model_metadata, indent=2))
        _atomic_write_text(staged_root / "training_config.json", json.dumps(training_config, indent=2))
        _atomic_write_text(
            staged_root / "class_distributions.json", json.dumps(dataset.class_distributions, indent=2)
        )
        _atomic_write_text(staged_root / "evaluation.json", json.dumps(evaluation_dict, indent=2))
        write_confusion_matrix_csv(
            staged_root / "confusion_matrix.csv",
            eval_report.confusion_matrix_labels,
            eval_report.confusion_matrix,
        )
        _atomic_write_text(staged_root / "summary.md", summary_md)

        artifact_files = (
            "model_pipeline.joblib",
            "model_metadata.json",
            "training_config.json",
            "class_distributions.json",
            "evaluation.json",
            "confusion_matrix.csv",
            "summary.md",
        )
        checksums = {fname: sha256_file(staged_root / fname) for fname in artifact_files}
        manifest: dict[str, Any] = {
            "manifest_version": 1,
            "model_run_id": model_run_id,
            "model_key": model_key,
            "target_column": target_column,
            "dataset_run_id": dataset.dataset_run_id,
            "split_run_id": dataset.split_run_id,
            "sampling_mode": dataset.sampling_mode,
            "checksums": checksums,
        }
        manifest_json = json.dumps(manifest, indent=2)
        _atomic_write_text(staged_root / "manifests" / "model_manifest.json", manifest_json)

        _publish_staged_model(
            staged_root=staged_root,
            model_task_dir=model_task_dir,
            model_run_id=model_run_id,
            manifest=manifest,
            manifest_json=manifest_json,
        )

        return {
            "manifest": manifest,
            "metadata": model_metadata,
            "training_config": training_config,
            "class_distributions": dataset.class_distributions,
            "evaluation": evaluation_dict,
        }
    except Exception:
        shutil.rmtree(staged_root, ignore_errors=True)
        raise


def _render_comparison_markdown(comparison: dict[str, Any]) -> str:
    lines = [
        f"# Model Comparison Summary (`{comparison['target_column']}`)",
        "",
        f"- **Dataset Run ID:** `{comparison['dataset_run_id']}`",
        f"- **Split Run ID:** `{comparison['split_run_id']}`",
        f"- **Sampling Mode:** `{comparison['sampling_mode']}`",
        f"- **Train Cap / Test Cap per Class:** `{comparison['train_cap_per_class']}` / `{comparison['test_cap_per_class']}`",
        f"- **Sampled Train / Test Rows:** `{comparison['train_row_count']}` / `{comparison['test_row_count']}`",
        "",
        f"> **Methodology Note:** {comparison['methodology_note']}",
        "",
        "| Model | Model Run ID | Accuracy | Macro F1 | Weighted F1 | Benign FAR | Fit Time (s) | Peak RSS (MiB) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for entry in comparison["models"]:
        lines.append(
            f"| {entry['model_display_name']} | `{entry['model_run_id']}` | "
            f"{entry['accuracy']:.6f} | {entry['macro_f1']:.6f} | {entry['weighted_f1']:.6f} | "
            f"{entry['benign_far']:.6f} | {entry['fit_time_sec']} | {entry['peak_rss_mb']} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_multi_model_benchmark(
    processed_dir: Path,
    split_task_dir: Path,
    models_root_dir: Path,
    mapping_cfg: LabelMappingConfig,
    target_column: str,
    model_keys: Sequence[ModelKey] = SUPPORTED_MODELS,
    train_cap_per_class: int | None = DEFAULT_TRAIN_CAP_PER_CLASS,
    test_cap_per_class: int | None = DEFAULT_TEST_CAP_PER_CLASS,
    random_state: int = 42,
    n_jobs: int = 2,
    chunk_size: int = 50_000,
    sampling_interval_sec: float = 0.25,
    min_available_ram_mb: float = 512.0,
    reports_tables_dir: Path | None = None,
) -> dict[str, Any]:
    """Run one shared deterministic sample across multiple models and export a comparison report."""
    ensure_sufficient_available_memory(min_available_ram_mb)
    dataset = load_capped_split_dataset(
        processed_dir=processed_dir,
        split_task_dir=split_task_dir,
        mapping_cfg=mapping_cfg,
        target_column=target_column,
        train_cap_per_class=train_cap_per_class,
        test_cap_per_class=test_cap_per_class,
        random_state=random_state,
        chunk_size=chunk_size,
    )

    results: list[dict[str, Any]] = []
    comparison_rows: list[dict[str, Any]] = []
    for model_key in model_keys:
        outcome = run_model_experiment(
            processed_dir=processed_dir,
            split_task_dir=split_task_dir,
            models_root_dir=models_root_dir,
            mapping_cfg=mapping_cfg,
            target_column=target_column,
            model_key=model_key,
            train_cap_per_class=train_cap_per_class,
            test_cap_per_class=test_cap_per_class,
            random_state=random_state,
            n_jobs=n_jobs,
            chunk_size=chunk_size,
            sampling_interval_sec=sampling_interval_sec,
            min_available_ram_mb=min_available_ram_mb,
            preloaded_dataset=dataset,
        )
        results.append(outcome)
        meta = outcome["metadata"]
        ev = outcome["evaluation"]
        comparison_rows.append(
            {
                "model_key": model_key,
                "model_display_name": meta["model_display_name"],
                "model_run_id": meta["model_run_id"],
                "accuracy": ev["accuracy"],
                "macro_f1": ev["macro_f1"],
                "weighted_f1": ev["weighted_f1"],
                "benign_far": ev["benign_far"],
                "benign_false_alarms": ev["benign_false_alarms"],
                "benign_support": ev["benign_support"],
                "macro_one_vs_rest_fpr": ev["macro_one_vs_rest_fpr"],
                "fit_time_sec": meta["fit_time_sec"],
                "predict_time_sec": meta["predict_time_sec"],
                "peak_rss_mb": meta["memory_usage"]["peak_rss_mb"],
            }
        )

    comparison_summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "target_column": target_column,
        "dataset_run_id": dataset.dataset_run_id,
        "split_run_id": dataset.split_run_id,
        "sampling_mode": dataset.sampling_mode,
        "train_cap_per_class": dataset.train_cap_per_class,
        "test_cap_per_class": dataset.test_cap_per_class,
        "train_row_count": int(len(dataset.X_train)),
        "test_row_count": int(len(dataset.X_test)),
        "class_distributions": dataset.class_distributions,
        "methodology_note": results[0]["evaluation"]["methodology_note"] if results else "",
        "models": comparison_rows,
    }

    if reports_tables_dir is not None:
        reports_tables_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write_text(
            reports_tables_dir / f"model_comparison_{target_column}.json",
            json.dumps(comparison_summary, indent=2),
        )
        _atomic_write_text(
            reports_tables_dir / f"model_comparison_{target_column}.md",
            _render_comparison_markdown(comparison_summary),
        )

    return {"comparison": comparison_summary, "runs": results}


def validate_completed_model_output(model_task_dir: Path) -> dict[str, Any]:
    """Verify completion markers, manifest SHA-256, and every model artifact checksum."""
    pointer_path = model_task_dir / "CURRENT_MODEL.json"
    if not pointer_path.is_file():
        raise RuntimeError(f"Incomplete model directory {model_task_dir}: missing CURRENT_MODEL.json.")

    pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
    if pointer.get("status") != "completed":
        raise RuntimeError(f"CURRENT_MODEL.json status is not 'completed': {pointer.get('status')!r}.")

    run_dir = model_task_dir / str(pointer["active_run_relpath"])
    run_success_path = run_dir / "_SUCCESS.json"
    top_success_path = model_task_dir / "manifests" / "_SUCCESS.json"
    run_manifest_path = run_dir / "manifests" / "model_manifest.json"
    top_manifest_path = model_task_dir / "manifests" / "model_manifest.json"

    for req in (run_success_path, top_success_path, run_manifest_path, top_manifest_path):
        if not req.is_file():
            raise RuntimeError(f"Incomplete model directory: missing required file {req}.")

    run_success = json.loads(run_success_path.read_text(encoding="utf-8"))
    top_success = json.loads(top_success_path.read_text(encoding="utf-8"))
    expected_sha = str(pointer["manifest_sha256"])
    if (
        run_success.get("manifest_sha256") != expected_sha
        or top_success.get("manifest_sha256") != expected_sha
        or run_success.get("model_run_id") != pointer.get("active_model_run_id")
    ):
        raise RuntimeError("Model completion markers do not match active model run manifest or ID.")

    run_text = run_manifest_path.read_text(encoding="utf-8")
    top_text = top_manifest_path.read_text(encoding="utf-8")
    if (
        hashlib.sha256(run_text.encode("utf-8")).hexdigest() != expected_sha
        or hashlib.sha256(top_text.encode("utf-8")).hexdigest() != expected_sha
    ):
        raise RuntimeError("model_manifest.json checksum mismatch against _SUCCESS.json.")

    manifest = json.loads(run_text)
    for base_dir in (run_dir, model_task_dir):
        for fname, expected_file_sha in manifest["checksums"].items():
            fpath = base_dir / fname
            if not fpath.is_file():
                raise RuntimeError(f"Missing model artifact file: {fpath}.")
            if sha256_file(fpath) != expected_file_sha:
                raise RuntimeError(f"SHA-256 checksum mismatch for {fpath}.")

    return manifest


def load_trained_model_artifact(model_task_dir: Path) -> dict[str, Any]:
    """Validate checksums and load the serialized model pipeline bundle."""
    manifest = validate_completed_model_output(model_task_dir)
    bundle = joblib.load(model_task_dir / "model_pipeline.joblib")
    metadata = json.loads((model_task_dir / "model_metadata.json").read_text(encoding="utf-8"))
    evaluation = json.loads((model_task_dir / "evaluation.json").read_text(encoding="utf-8"))
    return {
        "manifest": manifest,
        "bundle": bundle,
        "metadata": metadata,
        "evaluation": evaluation,
    }


def evaluate_saved_model(
    model_task_dir: Path,
    processed_dir: Path,
    split_task_dir: Path,
    mapping_cfg: LabelMappingConfig,
    chunk_size: int = 50_000,
    min_available_ram_mb: float = 256.0,
) -> dict[str, Any]:
    """Validate a saved model bundle and re-evaluate it on the matching capped/uncapped test set."""
    ensure_sufficient_available_memory(min_available_ram_mb)
    loaded = load_trained_model_artifact(model_task_dir)
    meta = loaded["metadata"]
    bundle = loaded["bundle"]
    pipeline: Pipeline = bundle["pipeline"]
    feature_columns: list[str] = list(bundle["feature_columns"])
    label_names: list[str] = list(bundle["label_names"])
    target_column = str(meta["target_column"])

    dataset = load_capped_split_dataset(
        processed_dir=processed_dir,
        split_task_dir=split_task_dir,
        mapping_cfg=mapping_cfg,
        target_column=target_column,
        train_cap_per_class=meta["train_cap_per_class"],
        test_cap_per_class=meta["test_cap_per_class"],
        random_state=int(meta["random_state"]),
        chunk_size=chunk_size,
    )
    if dataset.split_run_id != meta["split_run_id"]:
        raise RuntimeError(
            f"Active split {dataset.split_run_id!r} does not match model split {meta['split_run_id']!r}."
        )

    X_te = validate_feature_frame(dataset.X_test, feature_columns)
    y_pred = pipeline.predict(X_te.to_numpy(dtype=np.float32, copy=False))
    recomputed = evaluate_predictions(
        y_true=dataset.y_test,
        y_pred=y_pred,
        label_names=label_names,
        target_column=target_column,
        sampling_mode=dataset.sampling_mode,
        methodology_note=loaded["evaluation"]["methodology_note"],
    ).to_dict()

    return {
        "model_run_id": meta["model_run_id"],
        "model_key": meta["model_key"],
        "target_column": target_column,
        "sampling_mode": dataset.sampling_mode,
        "stored_accuracy": loaded["evaluation"]["accuracy"],
        "recomputed_accuracy": recomputed["accuracy"],
        "recomputed_macro_f1": recomputed["macro_f1"],
        "recomputed_weighted_f1": recomputed["weighted_f1"],
        "recomputed_benign_far": recomputed["benign_far"],
        "matches_stored_evaluation": recomputed["confusion_matrix"]
        == loaded["evaluation"]["confusion_matrix"],
    }
