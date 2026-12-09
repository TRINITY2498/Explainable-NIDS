"""Milestone M2B: Leakage-safe scikit-learn preprocessing pipelines."""

from __future__ import annotations

import inspect
import json
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from explainable_nids.data.clean import validate_completed_cleaning_output
from explainable_nids.memory import MemoryMonitor, ensure_sufficient_available_memory
from explainable_nids.preprocessing.split import validate_completed_split_output

ModelFamily = Literal["tree", "mlp"]
SUPPORTED_MODEL_FAMILIES: tuple[ModelFamily, ...] = ("tree", "mlp")

FORBIDDEN_INPUT_COLUMNS: frozenset[str] = frozenset(
    {
        "label_15",
        "label_9",
        "raw_label",
        "source_filename",
        "source_file_id",
        "source_row_number",
    }
)


@dataclass(frozen=True)
class PipelineValidationReport:
    """Structured result from validating preprocessing pipeline contracts or train-split fitting."""

    dataset_run_id: str
    input_feature_count: int
    feature_columns: tuple[str, ...]
    imputer_keep_empty_features_supported: bool
    tree_pipeline_steps: tuple[str, ...]
    mlp_pipeline_steps: tuple[str, ...]
    fitted_on_real_train_split: bool
    split_run_id: str | None
    target_column: str | None
    train_rows_processed: int | None
    tree_removed_zero_variance_features: tuple[str, ...] | None
    mlp_removed_zero_variance_features: tuple[str, ...] | None
    output_feature_count: int | None
    peak_rss_mb: float
    execution_time_sec: float


def get_imputer_compatibility_info() -> dict[str, Any]:
    """Inspect whether installed scikit-learn SimpleImputer accepts keep_empty_features."""
    sig = inspect.signature(SimpleImputer.__init__)
    supported = "keep_empty_features" in sig.parameters
    return {
        "keep_empty_features_supported": supported,
        "keep_empty_features_requested": True,
        "strategy": "median",
    }


def _make_median_imputer() -> SimpleImputer:
    """Create median SimpleImputer with keep_empty_features=True when supported."""
    compat = get_imputer_compatibility_info()
    if compat["keep_empty_features_supported"]:
        return SimpleImputer(strategy="median", keep_empty_features=True)
    return SimpleImputer(strategy="median")


def build_tree_preprocessing_pipeline() -> Pipeline:
    """Build leakage-safe preprocessing pipeline for tree models (RF / XGBoost)."""
    return Pipeline(
        steps=[
            ("imputer", _make_median_imputer()),
            ("variance_selector", VarianceThreshold(threshold=0.0)),
        ]
    )


def build_mlp_preprocessing_pipeline() -> Pipeline:
    """Build leakage-safe preprocessing pipeline for MLP (adds train-only StandardScaler)."""
    return Pipeline(
        steps=[
            ("imputer", _make_median_imputer()),
            ("variance_selector", VarianceThreshold(threshold=0.0)),
            ("scaler", StandardScaler()),
        ]
    )


def build_preprocessing_pipeline(model_family: ModelFamily) -> Pipeline:
    """Return a fresh, unfitted sklearn Pipeline for the requested model family."""
    if model_family == "tree":
        return build_tree_preprocessing_pipeline()
    if model_family == "mlp":
        return build_mlp_preprocessing_pipeline()
    raise ValueError(
        f"Unsupported model_family {model_family!r}; expected one of {SUPPORTED_MODEL_FAMILIES}."
    )


def extract_validated_feature_columns(cleaning_manifest: dict[str, Any]) -> list[str]:
    """Validate and return the model_feature_columns list from a cleaning manifest."""
    schema = cleaning_manifest.get("schema")
    if not isinstance(schema, dict):
        raise ValueError("Cleaning manifest missing 'schema' mapping.")

    feature_cols = [str(col) for col in schema.get("model_feature_columns", [])]
    if not feature_cols:
        raise ValueError("Cleaning schema contains no model_feature_columns.")
    if len(feature_cols) != len(set(feature_cols)):
        raise ValueError("Cleaning schema contains duplicate model_feature_columns.")

    disallowed = set(feature_cols) & (
        FORBIDDEN_INPUT_COLUMNS
        | set(schema.get("target_columns", []))
        | set(schema.get("metadata_columns", []))
        | set(schema.get("lineage_columns", []))
    )
    if disallowed:
        raise ValueError(
            f"Forbidden target/metadata/lineage columns found in model_feature_columns: {sorted(disallowed)}"
        )
    return feature_cols


def validate_feature_frame(
    df: pd.DataFrame,
    expected_feature_columns: Sequence[str],
) -> pd.DataFrame:
    """Reject any target/metadata/lineage leakage and align feature columns strictly."""
    forbidden_present = sorted(set(df.columns) & FORBIDDEN_INPUT_COLUMNS)
    if forbidden_present:
        raise ValueError(
            f"Leakage error: forbidden target/metadata/lineage columns present in model input: {forbidden_present}"
        )

    expected_list = list(expected_feature_columns)
    missing = [col for col in expected_list if col not in df.columns]
    extra = [col for col in df.columns if col not in set(expected_list)]
    if missing or extra:
        raise ValueError(
            f"Input feature schema mismatch (missing={missing}, unexpected={extra})."
        )
    return df.loc[:, expected_list]


def get_selected_feature_names(pipeline: Pipeline, input_features: Sequence[str]) -> list[str]:
    """Return surviving feature names after a fitted VarianceThreshold step."""
    selector = pipeline.named_steps.get("variance_selector")
    if selector is None:
        raise KeyError("Pipeline does not define a 'variance_selector' step.")
    support = selector.get_support()
    input_list = list(input_features)
    if len(support) != len(input_list):
        raise ValueError(
            f"Feature length mismatch: selector mask length {len(support)} != {len(input_list)}."
        )
    return [name for name, keep in zip(input_list, support, strict=True) if keep]


def get_removed_zero_variance_features(pipeline: Pipeline, input_features: Sequence[str]) -> list[str]:
    """Return feature names dropped by the train-fitted VarianceThreshold step."""
    selector = pipeline.named_steps.get("variance_selector")
    if selector is None:
        raise KeyError("Pipeline does not define a 'variance_selector' step.")
    support = selector.get_support()
    input_list = list(input_features)
    if len(support) != len(input_list):
        raise ValueError(
            f"Feature length mismatch: selector mask length {len(support)} != {len(input_list)}."
        )
    return [name for name, keep in zip(input_list, support, strict=True) if not keep]


def describe_preprocessing_pipeline(pipeline: Pipeline) -> dict[str, Any]:
    """Return a JSON-serializable description of pipeline steps and key parameters."""
    steps_summary: list[dict[str, Any]] = []
    for step_name, transformer in pipeline.steps:
        steps_summary.append(
            {
                "name": step_name,
                "class": type(transformer).__name__,
                "params": transformer.get_params(deep=False),
            }
        )
    return {
        "steps": steps_summary,
        "imputer_compatibility": get_imputer_compatibility_info(),
    }


def iter_cv_preprocessed_folds(
    X_train: pd.DataFrame,
    y_train: pd.Series | np.ndarray,
    model_family: ModelFamily,
    expected_feature_columns: Sequence[str],
    n_splits: int = 5,
    random_state: int = 42,
) -> Iterator[tuple[int, Pipeline, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Yield stratified CV folds where preprocessing is fit strictly inside each training fold."""
    validated_df = validate_feature_frame(X_train, expected_feature_columns)
    y_arr = np.asarray(y_train)
    if len(validated_df) != len(y_arr):
        raise ValueError(f"X_train length ({len(validated_df)}) != y_train length ({len(y_arr)}).")

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    X_values = validated_df.to_numpy(dtype=np.float32, copy=False)

    for fold_idx, (tr_idx, val_idx) in enumerate(cv.split(X_values, y_arr)):
        fold_pipeline = build_preprocessing_pipeline(model_family)
        X_fold_tr = fold_pipeline.fit_transform(X_values[tr_idx])
        X_fold_val = fold_pipeline.transform(X_values[val_idx])
        yield fold_idx, fold_pipeline, X_fold_tr, y_arr[tr_idx], X_fold_val, y_arr[val_idx]


def _load_split_float32_matrix(
    processed_dir: Path,
    cleaning_manifest: dict[str, Any],
    indices_parquet: Path,
    feature_columns: Sequence[str],
    chunk_size: int,
    monitor: MemoryMonitor,
) -> np.ndarray:
    """Materialize selected split rows into one contiguous float32 feature matrix via chunked reads."""
    idx_table = pq.read_table(indices_parquet, columns=["source_file_id", "source_row_number"])
    idx_fids = idx_table.column(0).to_numpy(zero_copy_only=False).astype(np.int32, copy=False)
    idx_rnums = idx_table.column(1).to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
    total_selected = int(len(idx_fids))

    rows_by_file: dict[int, np.ndarray] = {}
    for fid in np.unique(idx_fids):
        mask = idx_fids == fid
        rows_by_file[int(fid)] = np.sort(idx_rnums[mask])

    del idx_table, idx_fids, idx_rnums

    X = np.empty((total_selected, len(feature_columns)), dtype=np.float32)
    cols_to_read = ["source_file_id", "source_row_number", *feature_columns]
    write_pos = 0

    for fentry in cleaning_manifest["files"]:
        file_id = int(fentry["source_file_id"])
        target_rows = rows_by_file.get(file_id)
        if target_rows is None or len(target_rows) == 0:
            continue

        parquet_path = processed_dir / fentry["features_parquet"]
        pf = pq.ParquetFile(parquet_path)
        for batch in pf.iter_batches(batch_size=chunk_size, columns=cols_to_read):
            batch_rnums = batch.column(1).to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
            pos = np.searchsorted(target_rows, batch_rnums)
            in_bounds = pos < len(target_rows)
            match_mask = np.zeros(len(batch_rnums), dtype=bool)
            if np.any(in_bounds):
                match_mask[in_bounds] = target_rows[pos[in_bounds]] == batch_rnums[in_bounds]

            matched_count = int(np.count_nonzero(match_mask))
            if matched_count > 0:
                end_pos = write_pos + matched_count
                for col_offset in range(len(feature_columns)):
                    col_vals = batch.column(2 + col_offset).to_numpy(zero_copy_only=False).astype(
                        np.float32, copy=False
                    )
                    X[write_pos:end_pos, col_offset] = col_vals[match_mask]
                write_pos = end_pos
            monitor.sample_now()

    if write_pos != total_selected:
        raise RuntimeError(
            f"Selected split alignment error: expected {total_selected} rows, loaded {write_pos}."
        )
    return X


def validate_preprocessing_pipeline_contract(
    processed_dir: Path,
    split_task_dir: Path | None = None,
    fit_on_train_split: bool = False,
    chunk_size: int = 50_000,
    sampling_interval_sec: float = 0.25,
    min_available_ram_mb: float = 256.0,
) -> PipelineValidationReport:
    """Validate feature/target separation, sklearn pipeline builders, and optional train-split fit."""
    start_time = time.perf_counter()
    ensure_sufficient_available_memory(min_available_ram_mb)

    cleaning_manifest = validate_completed_cleaning_output(processed_dir)
    clean_ptr = (processed_dir / "CURRENT_RUN.json").read_text(encoding="utf-8")

    dataset_run_id = str(json.loads(clean_ptr)["active_run_id"])
    feature_columns = extract_validated_feature_columns(cleaning_manifest)

    with MemoryMonitor(sampling_interval_sec=sampling_interval_sec) as monitor:
        tree_pipe = build_preprocessing_pipeline("tree")
        mlp_pipe = build_preprocessing_pipeline("mlp")

        # Verify zero-leakage guard rejects forbidden columns even before fitting
        leakage_probe = pd.DataFrame(
            {
                **{col: [1.0] for col in feature_columns[:2]},
                "label_15": ["BENIGN"],
            }
        )
        try:
            validate_feature_frame(leakage_probe, feature_columns)
        except ValueError:
            pass
        else:
            raise RuntimeError("validate_feature_frame failed to reject 'label_15' leakage probe.")

        split_run_id: str | None = None
        target_column: str | None = None
        train_rows_processed: int | None = None
        tree_removed: tuple[str, ...] | None = None
        mlp_removed: tuple[str, ...] | None = None
        output_feature_count: int | None = None

        if split_task_dir is not None:
            split_manifest = validate_completed_split_output(split_task_dir, processed_dir=processed_dir)
            split_run_id = str(split_manifest["split_run_id"])
            target_column = str(split_manifest["split_parameters"]["target_column"])

            if fit_on_train_split:
                train_parquet = split_task_dir / split_manifest["outputs"]["train_indices"]["relpath"]
                X_train = _load_split_float32_matrix(
                    processed_dir=processed_dir,
                    cleaning_manifest=cleaning_manifest,
                    indices_parquet=train_parquet,
                    feature_columns=feature_columns,
                    chunk_size=chunk_size,
                    monitor=monitor,
                )
                train_rows_processed = int(X_train.shape[0])
                tree_pipe.fit(X_train)
                monitor.sample_now()
                mlp_pipe.fit(X_train)
                monitor.sample_now()
                del X_train

                tree_removed = tuple(get_removed_zero_variance_features(tree_pipe, feature_columns))
                mlp_removed = tuple(get_removed_zero_variance_features(mlp_pipe, feature_columns))
                output_feature_count = len(get_selected_feature_names(tree_pipe, feature_columns))

        monitor.sample_now()

    mem_report = monitor.report()
    return PipelineValidationReport(
        dataset_run_id=dataset_run_id,
        input_feature_count=len(feature_columns),
        feature_columns=tuple(feature_columns),
        imputer_keep_empty_features_supported=bool(
            get_imputer_compatibility_info()["keep_empty_features_supported"]
        ),
        tree_pipeline_steps=tuple(name for name, _ in tree_pipe.steps),
        mlp_pipeline_steps=tuple(name for name, _ in mlp_pipe.steps),
        fitted_on_real_train_split=bool(fit_on_train_split and split_task_dir is not None),
        split_run_id=split_run_id,
        target_column=target_column,
        train_rows_processed=train_rows_processed,
        tree_removed_zero_variance_features=tree_removed,
        mlp_removed_zero_variance_features=mlp_removed,
        output_feature_count=output_feature_count,
        peak_rss_mb=mem_report.peak_rss_mb,
        execution_time_sec=round(time.perf_counter() - start_time, 3),
    )
