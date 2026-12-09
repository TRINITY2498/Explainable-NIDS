"""Deterministic class-aware capped sampling from verified M2 split Parquet indices."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from explainable_nids.config import LabelMappingConfig
from explainable_nids.data.clean import validate_completed_cleaning_output
from explainable_nids.memory import MemoryMonitor
from explainable_nids.preprocessing.pipeline import (
    extract_validated_feature_columns,
    validate_feature_frame,
)
from explainable_nids.preprocessing.split import validate_completed_split_output

DEFAULT_TRAIN_CAP_PER_CLASS = 2_000
DEFAULT_TEST_CAP_PER_CLASS = 500


@dataclass(frozen=True)
class SampledSplitDataset:
    """Bounded, leakage-checked train/test DataFrames and aligned targets/lineage."""

    target_column: str
    dataset_run_id: str
    cleaning_manifest_sha256: str
    split_run_id: str
    split_manifest_sha256: str
    feature_columns: tuple[str, ...]
    label_names: tuple[str, ...]
    X_train: pd.DataFrame
    y_train: np.ndarray
    train_file_ids: np.ndarray
    train_row_numbers: np.ndarray
    X_test: pd.DataFrame
    y_test: np.ndarray
    test_file_ids: np.ndarray
    test_row_numbers: np.ndarray
    sampling_mode: str
    train_cap_per_class: int | None
    test_cap_per_class: int | None
    random_state: int
    class_distributions: dict[str, dict[str, Any]]
    lineage_overlap_count: int


def _expected_vocabulary(target_column: str, mapping_cfg: LabelMappingConfig) -> tuple[str, ...]:
    if target_column == "label_15":
        return mapping_cfg.canonical_15_labels
    if target_column == "label_9":
        return mapping_cfg.family_9_labels
    raise ValueError(f"Unsupported target_column: {target_column!r}")


def _select_capped_indices(
    indices_parquet: Path,
    target_column: str,
    label_names: Sequence[str],
    cap_per_class: int | None,
    random_state: int,
    split_seed_tag: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, int], dict[str, int]]:
    """Deterministically select up to cap_per_class rows per class without loading features."""
    if cap_per_class is not None and cap_per_class <= 0:
        raise ValueError(f"cap_per_class must be positive or None; got {cap_per_class}.")

    table = pq.read_table(indices_parquet, columns=["source_file_id", "source_row_number", target_column])
    file_ids = table.column(0).to_numpy(zero_copy_only=False).astype(np.int32, copy=False)
    row_numbers = table.column(1).to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
    raw_targets = table.column(2).to_pylist()
    del table

    name_to_code = {name: idx for idx, name in enumerate(label_names)}
    codes = np.empty(len(raw_targets), dtype=np.int32)
    for i, val in enumerate(raw_targets):
        if val not in name_to_code:
            raise ValueError(f"Unknown target label {val!r} in {indices_parquet}.")
        codes[i] = name_to_code[val]
    del raw_targets

    available_counts: dict[str, int] = {}
    sampled_counts: dict[str, int] = {}
    selected_positions: list[np.ndarray] = []

    for class_code, class_name in enumerate(label_names):
        class_positions = np.flatnonzero(codes == class_code)
        avail = int(len(class_positions))
        available_counts[class_name] = avail
        if avail == 0:
            sampled_counts[class_name] = 0
            continue

        if cap_per_class is None or avail <= cap_per_class:
            chosen = class_positions
        else:
            rng = np.random.default_rng(np.random.SeedSequence([random_state, split_seed_tag, class_code]))
            chosen = np.sort(rng.choice(class_positions, size=cap_per_class, replace=False))
        sampled_counts[class_name] = int(len(chosen))
        selected_positions.append(chosen)

    if not selected_positions:
        raise RuntimeError(f"No rows selected from {indices_parquet}.")

    all_pos = np.sort(np.concatenate(selected_positions))
    return (
        file_ids[all_pos],
        row_numbers[all_pos],
        codes[all_pos],
        available_counts,
        sampled_counts,
    )


def _stream_selected_features(
    processed_dir: Path,
    cleaning_manifest: dict[str, Any],
    feature_columns: Sequence[str],
    sel_file_ids: np.ndarray,
    sel_row_numbers: np.ndarray,
    sel_codes: np.ndarray,
    chunk_size: int,
    monitor: MemoryMonitor | None = None,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Stream ONLY the selected lineage keys from cleaned float32 Parquet files."""
    total_selected = int(len(sel_file_ids))
    rows_by_file: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for fid in np.unique(sel_file_ids):
        mask = sel_file_ids == fid
        order = np.argsort(sel_row_numbers[mask])
        rows_by_file[int(fid)] = (
            sel_row_numbers[mask][order],
            sel_codes[mask][order],
        )

    X = np.empty((total_selected, len(feature_columns)), dtype=np.float32)
    out_fids = np.empty(total_selected, dtype=np.int32)
    out_rnums = np.empty(total_selected, dtype=np.int64)
    out_codes = np.empty(total_selected, dtype=np.int32)

    cols_to_read = ["source_file_id", "source_row_number", *feature_columns]
    write_pos = 0

    for fentry in cleaning_manifest["files"]:
        fid = int(fentry["source_file_id"])
        file_pair = rows_by_file.get(fid)
        if file_pair is None:
            continue
        target_rnums, target_codes = file_pair
        if len(target_rnums) == 0:
            continue

        parquet_path = processed_dir / fentry["features_parquet"]
        pf = pq.ParquetFile(parquet_path)
        for batch in pf.iter_batches(batch_size=chunk_size, columns=cols_to_read):
            batch_rnums = batch.column(1).to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
            pos = np.searchsorted(target_rnums, batch_rnums)
            in_bounds = pos < len(target_rnums)
            match_mask = np.zeros(len(batch_rnums), dtype=bool)
            if np.any(in_bounds):
                match_mask[in_bounds] = target_rnums[pos[in_bounds]] == batch_rnums[in_bounds]

            matched_count = int(np.count_nonzero(match_mask))
            if matched_count > 0:
                end_pos = write_pos + matched_count
                out_fids[write_pos:end_pos] = fid
                out_rnums[write_pos:end_pos] = batch_rnums[match_mask]
                out_codes[write_pos:end_pos] = target_codes[pos[match_mask]]
                for col_idx in range(len(feature_columns)):
                    col_arr = batch.column(2 + col_idx).to_numpy(zero_copy_only=False).astype(
                        np.float32, copy=False
                    )
                    X[write_pos:end_pos, col_idx] = col_arr[match_mask]
                write_pos = end_pos
            if monitor is not None:
                monitor.sample_now()

    if write_pos != total_selected:
        raise RuntimeError(
            f"Streamed feature alignment mismatch: expected {total_selected} rows, got {write_pos}."
        )

    df = pd.DataFrame(X, columns=list(feature_columns), copy=False)
    df = validate_feature_frame(df, feature_columns)
    return df, out_codes, out_fids, out_rnums


def _count_lineage_overlap(
    fids_a: np.ndarray,
    rnums_a: np.ndarray,
    fids_b: np.ndarray,
    rnums_b: np.ndarray,
) -> int:
    dt = [("file_id", "<i4"), ("row_num", "<i8")]
    keys_a = np.empty(len(fids_a), dtype=dt)
    keys_a["file_id"] = fids_a
    keys_a["row_num"] = rnums_a
    keys_b = np.empty(len(fids_b), dtype=dt)
    keys_b["file_id"] = fids_b
    keys_b["row_num"] = rnums_b
    return int(np.intersect1d(keys_a, keys_b).size)


def load_capped_split_dataset(
    processed_dir: Path,
    split_task_dir: Path,
    mapping_cfg: LabelMappingConfig,
    target_column: str,
    train_cap_per_class: int | None = DEFAULT_TRAIN_CAP_PER_CLASS,
    test_cap_per_class: int | None = DEFAULT_TEST_CAP_PER_CLASS,
    random_state: int = 42,
    chunk_size: int = 50_000,
    monitor: MemoryMonitor | None = None,
) -> SampledSplitDataset:
    """Validate M1C & M2A runs and load class-capped or uncapped train/test DataFrames."""
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive; got {chunk_size}.")

    cleaning_manifest = validate_completed_cleaning_output(processed_dir)
    split_manifest = validate_completed_split_output(split_task_dir, processed_dir=processed_dir)

    manifest_target = str(split_manifest["split_parameters"]["target_column"])
    if manifest_target != target_column:
        raise ValueError(
            f"Split manifest target_column {manifest_target!r} does not match requested {target_column!r}."
        )

    clean_ptr = json.loads((processed_dir / "CURRENT_RUN.json").read_text(encoding="utf-8"))
    split_ptr = json.loads((split_task_dir / "CURRENT_SPLIT.json").read_text(encoding="utf-8"))
    feature_columns = extract_validated_feature_columns(cleaning_manifest)

    vocab = _expected_vocabulary(target_column, mapping_cfg)
    observed_classes = tuple(name for name in vocab if name in set(split_manifest["observed_classes"]))

    train_parquet = split_task_dir / split_manifest["outputs"]["train_indices"]["relpath"]
    test_parquet = split_task_dir / split_manifest["outputs"]["test_indices"]["relpath"]

    tr_fids, tr_rnums, tr_codes, tr_avail, tr_sampled = _select_capped_indices(
        train_parquet, target_column, observed_classes, train_cap_per_class, random_state, split_seed_tag=1
    )
    te_fids, te_rnums, te_codes, te_avail, te_sampled = _select_capped_indices(
        test_parquet, target_column, observed_classes, test_cap_per_class, random_state, split_seed_tag=2
    )

    X_train, y_train, tr_fids_out, tr_rnums_out = _stream_selected_features(
        processed_dir=processed_dir,
        cleaning_manifest=cleaning_manifest,
        feature_columns=feature_columns,
        sel_file_ids=tr_fids,
        sel_row_numbers=tr_rnums,
        sel_codes=tr_codes,
        chunk_size=chunk_size,
        monitor=monitor,
    )
    X_test, y_test, te_fids_out, te_rnums_out = _stream_selected_features(
        processed_dir=processed_dir,
        cleaning_manifest=cleaning_manifest,
        feature_columns=feature_columns,
        sel_file_ids=te_fids,
        sel_row_numbers=te_rnums,
        sel_codes=te_codes,
        chunk_size=chunk_size,
        monitor=monitor,
    )

    overlap = _count_lineage_overlap(tr_fids_out, tr_rnums_out, te_fids_out, te_rnums_out)
    if overlap != 0:
        raise RuntimeError(f"Lineage leakage detected between sampled train and test: {overlap} overlap(s).")

    any_capped = any(tr_sampled[c] < tr_avail[c] or te_sampled[c] < te_avail[c] for c in observed_classes)
    sampling_mode = "class_capped_subset" if any_capped else "full_split"

    class_distributions: dict[str, dict[str, Any]] = {}
    for cls_name in observed_classes:
        class_distributions[cls_name] = {
            "full_train_rows": tr_avail[cls_name],
            "sampled_train_rows": tr_sampled[cls_name],
            "full_test_rows": te_avail[cls_name],
            "sampled_test_rows": te_sampled[cls_name],
            "train_capped": tr_sampled[cls_name] < tr_avail[cls_name],
            "test_capped": te_sampled[cls_name] < te_avail[cls_name],
        }

    return SampledSplitDataset(
        target_column=target_column,
        dataset_run_id=str(clean_ptr["active_run_id"]),
        cleaning_manifest_sha256=str(clean_ptr["manifest_sha256"]),
        split_run_id=str(split_ptr["active_split_run_id"]),
        split_manifest_sha256=str(split_ptr["manifest_sha256"]),
        feature_columns=tuple(feature_columns),
        label_names=observed_classes,
        X_train=X_train,
        y_train=y_train,
        train_file_ids=tr_fids_out,
        train_row_numbers=tr_rnums_out,
        X_test=X_test,
        y_test=y_test,
        test_file_ids=te_fids_out,
        test_row_numbers=te_rnums_out,
        sampling_mode=sampling_mode,
        train_cap_per_class=train_cap_per_class,
        test_cap_per_class=test_cap_per_class,
        random_state=random_state,
        class_distributions=class_distributions,
        lineage_overlap_count=overlap,
    )
