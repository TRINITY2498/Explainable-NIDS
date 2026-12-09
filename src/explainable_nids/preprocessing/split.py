"""Milestone M2A: Memory-conscious deterministic stratified dataset splitting."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.model_selection import StratifiedShuffleSplit

from explainable_nids.config import LabelMappingConfig
from explainable_nids.data.clean import validate_completed_cleaning_output
from explainable_nids.data.schema import sha256_file
from explainable_nids.memory import MemoryMonitor, ensure_sufficient_available_memory

DEFAULT_TEST_SIZE = 0.20
DEFAULT_RANDOM_SEED = 42
RARE_CLASS_THRESHOLD = 100

SUPPORTED_SPLIT_TASKS: dict[str, str] = {
    "label_15": "task_a_label_15",
    "label_9": "task_b_label_9",
}


@dataclass(frozen=True)
class _CollectedTargets:
    file_ids: np.ndarray
    row_numbers: np.ndarray
    target_codes: np.ndarray
    class_names: tuple[str, ...]
    observed_raw_counts: dict[str, int]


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


def _validate_target_and_params(
    target_column: str,
    test_size: float,
    random_state: int,
    chunk_size: int,
) -> tuple[str, list[str]]:
    if target_column not in SUPPORTED_SPLIT_TASKS:
        raise ValueError(
            f"Unsupported target_column {target_column!r}; expected one of {sorted(SUPPORTED_SPLIT_TASKS)}."
        )
    if not (0.0 < test_size < 1.0):
        raise ValueError(f"test_size must lie strictly in (0, 1); got {test_size}.")
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive; got {chunk_size}.")
    _ = int(random_state)
    return SUPPORTED_SPLIT_TASKS[target_column], ["source_file_id", "source_row_number", target_column]


def _expected_vocabulary(target_column: str, mapping_cfg: LabelMappingConfig) -> tuple[str, ...]:
    if target_column == "label_15":
        return mapping_cfg.canonical_15_labels
    if target_column == "label_9":
        return mapping_cfg.family_9_labels
    raise ValueError(f"Unsupported target_column: {target_column!r}")


def _validate_cleaning_schema_contract(cleaning_manifest: dict[str, Any], target_column: str) -> dict[str, Any]:
    schema = cleaning_manifest.get("schema")
    if not isinstance(schema, dict):
        raise RuntimeError("Cleaning manifest is missing 'schema' block.")

    model_features = set(schema.get("model_feature_columns", []))
    target_cols = set(schema.get("target_columns", []))
    metadata_cols = set(schema.get("metadata_columns", []))
    lineage_cols = set(schema.get("lineage_columns", []))

    if target_column not in target_cols:
        raise RuntimeError(f"Target column {target_column!r} missing from cleaning schema target_columns.")
    if not {"source_file_id", "source_row_number"}.issubset(lineage_cols):
        raise RuntimeError("Cleaning schema must define lineage_columns ['source_file_id', 'source_row_number'].")
    forbidden_overlap = model_features & (target_cols | metadata_cols | lineage_cols)
    if forbidden_overlap:
        raise RuntimeError(f"Leakage detected in cleaning schema model_feature_columns: {sorted(forbidden_overlap)}")
    return schema


def _stream_lineage_and_targets(
    processed_dir: Path,
    cleaning_manifest: dict[str, Any],
    target_column: str,
    expected_vocab: tuple[str, ...],
    chunk_size: int,
    monitor: MemoryMonitor,
) -> _CollectedTargets:
    """Read ONLY lineage and target columns in bounded Parquet batches (avoiding 77-feature RAM load)."""
    vocab_to_code = {name: idx for idx, name in enumerate(expected_vocab)}
    file_id_chunks: list[np.ndarray] = []
    row_num_chunks: list[np.ndarray] = []
    code_chunks: list[np.ndarray] = []
    observed_counts: dict[str, int] = {}

    cols_to_read = ["source_file_id", "source_row_number", target_column]
    for fentry in cleaning_manifest["files"]:
        parquet_path = processed_dir / fentry["features_parquet"]
        pf = pq.ParquetFile(parquet_path)
        for batch in pf.iter_batches(batch_size=chunk_size, columns=cols_to_read):
            file_ids = batch.column(0).to_numpy(zero_copy_only=False).astype(np.int32, copy=False)
            row_nums = batch.column(1).to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
            labels_py = batch.column(2).to_pylist()

            codes = np.empty(len(labels_py), dtype=np.int16)
            for idx, lbl in enumerate(labels_py):
                if lbl is None:
                    raise ValueError(f"Null target value encountered in {parquet_path} for {target_column!r}.")
                if lbl not in vocab_to_code:
                    raise ValueError(
                        f"Unexpected label {lbl!r} in {parquet_path} for {target_column!r}; "
                        f"not in configured canonical vocabulary."
                    )
                codes[idx] = vocab_to_code[lbl]
                observed_counts[lbl] = observed_counts.get(lbl, 0) + 1

            file_id_chunks.append(file_ids.copy())
            row_num_chunks.append(row_nums.copy())
            code_chunks.append(codes)
            monitor.sample_now()

    if not file_id_chunks:
        raise RuntimeError("No rows found in cleaned Parquet files; cannot create dataset split.")

    all_file_ids = np.concatenate(file_id_chunks)
    all_row_nums = np.concatenate(row_num_chunks)
    all_codes = np.concatenate(code_chunks)

    expected_total = int(cleaning_manifest["row_counts"]["total_cleaned_features_rows"])
    if len(all_codes) != expected_total:
        raise RuntimeError(
            f"Streamed row count {len(all_codes)} does not match cleaning manifest row count {expected_total}."
        )

    _verify_lineage_uniqueness(all_file_ids, all_row_nums)
    present_names = tuple(name for name in expected_vocab if name in observed_counts)
    return _CollectedTargets(
        file_ids=all_file_ids,
        row_numbers=all_row_nums,
        target_codes=all_codes,
        class_names=present_names,
        observed_raw_counts=observed_counts,
    )


def _make_structured_lineage(file_ids: np.ndarray, row_numbers: np.ndarray) -> np.ndarray:
    lineage = np.empty(len(file_ids), dtype=[("file_id", "<i4"), ("row_num", "<i8")])
    lineage["file_id"] = file_ids
    lineage["row_num"] = row_numbers
    return lineage


def _verify_lineage_uniqueness(file_ids: np.ndarray, row_numbers: np.ndarray) -> None:
    lineage = _make_structured_lineage(file_ids, row_numbers)
    lineage.sort()
    if len(lineage) > 1 and np.any(lineage[1:] == lineage[:-1]):
        raise RuntimeError("Duplicate (source_file_id, source_row_number) lineage key found in cleaned dataset.")


def _count_lineage_overlap(
    train_file_ids: np.ndarray,
    train_row_numbers: np.ndarray,
    test_file_ids: np.ndarray,
    test_row_numbers: np.ndarray,
) -> int:
    train_keys = _make_structured_lineage(train_file_ids, train_row_numbers)
    test_keys = _make_structured_lineage(test_file_ids, test_row_numbers)
    return int(np.intersect1d(train_keys, test_keys, assume_unique=True).size)


def _write_split_indices_parquet(
    output_path: Path,
    file_ids: np.ndarray,
    row_numbers: np.ndarray,
    labels: list[str],
    target_column: str,
    split_name: str,
    chunk_size: int,
) -> None:
    schema = pa.schema(
        [
            pa.field("source_file_id", pa.int32()),
            pa.field("source_row_number", pa.int64()),
            pa.field(target_column, pa.string()),
            pa.field("split", pa.string()),
        ]
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    total = len(file_ids)
    with pq.ParquetWriter(output_path, schema=schema, compression="snappy") as writer:
        for start in range(0, total, chunk_size):
            end = min(start + chunk_size, total)
            split_col = pa.array([split_name] * (end - start), type=pa.string())
            table = pa.Table.from_arrays(
                [
                    pa.array(file_ids[start:end], type=pa.int32()),
                    pa.array(row_numbers[start:end], type=pa.int64()),
                    pa.array(labels[start:end], type=pa.string()),
                    split_col,
                ],
                schema=schema,
            )
            writer.write_table(table)


def _build_class_distribution(
    expected_vocab: tuple[str, ...],
    train_codes: np.ndarray,
    test_codes: np.ndarray,
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    train_bins = np.bincount(train_codes, minlength=len(expected_vocab))
    test_bins = np.bincount(test_codes, minlength=len(expected_vocab))
    total_all = int(len(train_codes) + len(test_codes))

    distribution: dict[str, dict[str, Any]] = {}
    rare_classes: list[str] = []
    for code, name in enumerate(expected_vocab):
        tr = int(train_bins[code])
        te = int(test_bins[code])
        tot = tr + te
        if tot == 0:
            continue
        if tr == 0 or te == 0:
            raise RuntimeError(
                f"Stratification failed to preserve class {name!r} in both splits (train={tr}, test={te})."
            )
        if tot < RARE_CLASS_THRESHOLD:
            rare_classes.append(name)
        distribution[name] = {
            "total": tot,
            "train": tr,
            "test": te,
            "train_ratio": round(tr / tot, 6),
            "test_ratio": round(te / tot, 6),
            "dataset_share": round(tot / total_all, 6),
        }
    return distribution, rare_classes


def _render_split_markdown(manifest: dict[str, Any]) -> str:
    row_counts = manifest["row_counts"]
    params = manifest["split_parameters"]
    mem = manifest["memory_usage"]
    lines = [
        f"# Stratified Split Summary — {manifest['task_name']} (`{params['target_column']}`)",
        "",
        f"- **Split Run ID:** `{manifest['split_run_id']}`",
        f"- **Dataset Cleaning Run ID:** `{manifest['dataset_run_id']}`",
        f"- **Cleaning Manifest SHA-256:** `{manifest['cleaning_manifest_sha256']}`",
        f"- **Random Seed:** `{params['random_state']}`",
        f"- **Test Ratio:** `{params['test_size']}` (80:20 stratified)",
        f"- **Total Rows:** `{row_counts['total_rows']}`",
        f"- **Train Rows:** `{row_counts['train_rows']}`",
        f"- **Test Rows:** `{row_counts['test_rows']}`",
        f"- **Lineage Overlap:** `{row_counts['lineage_overlap_count']}`",
        f"- **Observed Classes:** `{len(manifest['class_distribution'])}`",
        f"- **Rare Classes (< {RARE_CLASS_THRESHOLD} rows):** `{manifest['rare_classes']}`",
        f"- **Peak RSS (MiB):** `{mem['peak_rss_mb']}`",
        f"- **Duration (sec):** `{manifest['execution_time_sec']}`",
        "",
        "## Per-Class Train/Test Counts",
        "",
        "| Class | Total | Train | Test | Train Ratio | Test Ratio |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, stats in manifest["class_distribution"].items():
        lines.append(
            f"| {label} | {stats['total']} | {stats['train']} | {stats['test']} | "
            f"{stats['train_ratio']:.4f} | {stats['test_ratio']:.4f} |"
        )
    lines.append("")
    return "\n".join(lines)


def _write_split_completion_markers(
    run_dir: Path,
    task_dir: Path,
    split_run_id: str,
    manifest: dict[str, Any],
    manifest_sha256: str,
) -> None:
    marker_payload = json.dumps(
        {
            "status": "completed",
            "split_run_id": split_run_id,
            "target_column": manifest["split_parameters"]["target_column"],
            "manifest_sha256": manifest_sha256,
            "dataset_run_id": manifest["dataset_run_id"],
            "total_rows": manifest["row_counts"]["total_rows"],
            "train_rows": manifest["row_counts"]["train_rows"],
            "test_rows": manifest["row_counts"]["test_rows"],
        },
        indent=2,
    )
    _atomic_write_text(run_dir / "_SUCCESS.json", marker_payload)
    _atomic_write_text(task_dir / "manifests" / "_SUCCESS.json", marker_payload)
    pointer_payload = json.dumps(
        {
            "status": "completed",
            "active_split_run_id": split_run_id,
            "active_run_relpath": f"runs/{split_run_id}",
            "target_column": manifest["split_parameters"]["target_column"],
            "manifest_sha256": manifest_sha256,
        },
        indent=2,
    )
    _atomic_write_text(task_dir / "CURRENT_SPLIT.json", pointer_payload)


def _publish_staged_split(
    staged_root: Path,
    task_dir: Path,
    reports_tables_dir: Path | None,
    split_run_id: str,
    manifest: dict[str, Any],
    manifest_json: str,
    manifest_md: str,
) -> None:
    """Publish staged split outputs into versioned runs/<split_run_id>/ with backup-rollback."""
    task_dir.mkdir(parents=True, exist_ok=True)
    runs_dir = task_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    run_dir = runs_dir / split_run_id
    backup_dir = task_dir / f".backup_{split_run_id}"
    manifest_sha256 = hashlib.sha256(manifest_json.encode("utf-8")).hexdigest()
    target_column = manifest["split_parameters"]["target_column"]
    summary_names = (f"split_{target_column}_summary.json", f"split_{target_column}_summary.md")

    shutil.move(str(staged_root), str(run_dir))

    backed_up_task: list[str] = []
    backed_up_reports: list[str] = []
    backup_dir.mkdir(parents=True, exist_ok=True)

    try:
        for name in ("train_indices.parquet", "test_indices.parquet", "manifests", "CURRENT_SPLIT.json"):
            existing = task_dir / name
            if existing.exists():
                shutil.move(str(existing), str(backup_dir / name))
                backed_up_task.append(name)

        if reports_tables_dir is not None:
            reports_tables_dir.mkdir(parents=True, exist_ok=True)
            for rname in summary_names:
                rexisting = reports_tables_dir / rname
                if rexisting.exists():
                    shutil.move(str(rexisting), str(backup_dir / rname))
                    backed_up_reports.append(rname)

        _link_or_copy_file(run_dir / "train_indices.parquet", task_dir / "train_indices.parquet")
        _link_or_copy_file(run_dir / "test_indices.parquet", task_dir / "test_indices.parquet")
        _link_or_copy_tree(run_dir / "manifests", task_dir / "manifests")

        if reports_tables_dir is not None:
            _atomic_write_text(reports_tables_dir / summary_names[0], manifest_json)
            _atomic_write_text(reports_tables_dir / summary_names[1], manifest_md)

        _write_split_completion_markers(
            run_dir=run_dir,
            task_dir=task_dir,
            split_run_id=split_run_id,
            manifest=manifest,
            manifest_sha256=manifest_sha256,
        )
    except Exception:
        for name in ("train_indices.parquet", "test_indices.parquet", "manifests", "CURRENT_SPLIT.json"):
            partial = task_dir / name
            if partial.is_dir():
                shutil.rmtree(partial, ignore_errors=True)
            elif partial.exists():
                partial.unlink(missing_ok=True)

        if reports_tables_dir is not None:
            for rname in summary_names:
                rpartial = reports_tables_dir / rname
                if rpartial.exists():
                    rpartial.unlink(missing_ok=True)

        for name in backed_up_task:
            src = backup_dir / name
            if src.exists():
                shutil.move(str(src), str(task_dir / name))

        if reports_tables_dir is not None:
            for rname in backed_up_reports:
                src = backup_dir / rname
                if src.exists():
                    shutil.move(str(src), str(reports_tables_dir / rname))

        shutil.rmtree(run_dir, ignore_errors=True)
        raise
    finally:
        shutil.rmtree(backup_dir, ignore_errors=True)


def run_stratified_split(
    processed_dir: Path,
    splits_root_dir: Path,
    mapping_cfg: LabelMappingConfig,
    target_column: str,
    test_size: float = DEFAULT_TEST_SIZE,
    random_state: int = DEFAULT_RANDOM_SEED,
    chunk_size: int = 100_000,
    sampling_interval_sec: float = 0.25,
    min_available_ram_mb: float = 256.0,
    reports_tables_dir: Path | None = None,
) -> dict[str, Any]:
    """Create a deterministic, leakage-safe 80:20 stratified split from validated M1C Parquet outputs."""
    task_name, _ = _validate_target_and_params(target_column, test_size, random_state, chunk_size)
    ensure_sufficient_available_memory(min_available_ram_mb)

    start_time = time.perf_counter()
    cleaning_manifest = validate_completed_cleaning_output(processed_dir)
    pointer = json.loads((processed_dir / "CURRENT_RUN.json").read_text(encoding="utf-8"))
    dataset_run_id = str(pointer["active_run_id"])
    cleaning_manifest_sha256 = str(pointer["manifest_sha256"])

    schema = _validate_cleaning_schema_contract(cleaning_manifest, target_column)
    expected_vocab = _expected_vocabulary(target_column, mapping_cfg)

    task_dir = splits_root_dir / target_column
    split_run_id = f"split_{uuid.uuid4().hex[:12]}"
    staged_root = task_dir / f".staging_{split_run_id}"
    if staged_root.exists():
        shutil.rmtree(staged_root)
    staged_root.mkdir(parents=True, exist_ok=True)

    try:
        with MemoryMonitor(sampling_interval_sec=sampling_interval_sec) as monitor:
            collected = _stream_lineage_and_targets(
                processed_dir=processed_dir,
                cleaning_manifest=cleaning_manifest,
                target_column=target_column,
                expected_vocab=expected_vocab,
                chunk_size=chunk_size,
                monitor=monitor,
            )

            total_rows = len(collected.target_codes)
            splitter = StratifiedShuffleSplit(
                n_splits=1,
                test_size=test_size,
                random_state=random_state,
            )
            train_idx, test_idx = next(splitter.split(np.zeros(total_rows, dtype=np.int8), collected.target_codes))
            train_idx = np.sort(train_idx)
            test_idx = np.sort(test_idx)
            monitor.sample_now()

            if len(train_idx) + len(test_idx) != total_rows:
                raise RuntimeError("Split row counts do not sum to total dataset rows.")

            train_codes = collected.target_codes[train_idx]
            test_codes = collected.target_codes[test_idx]
            distribution, rare_classes = _build_class_distribution(expected_vocab, train_codes, test_codes)

            train_file_ids = collected.file_ids[train_idx]
            train_row_numbers = collected.row_numbers[train_idx]
            test_file_ids = collected.file_ids[test_idx]
            test_row_numbers = collected.row_numbers[test_idx]

            overlap = _count_lineage_overlap(
                train_file_ids,
                train_row_numbers,
                test_file_ids,
                test_row_numbers,
            )
            if overlap != 0:
                raise RuntimeError(f"Train/test lineage overlap detected: {overlap} key(s).")

            train_labels = [expected_vocab[c] for c in train_codes]
            test_labels = [expected_vocab[c] for c in test_codes]

            train_parquet = staged_root / "train_indices.parquet"
            test_parquet = staged_root / "test_indices.parquet"
            _write_split_indices_parquet(
                train_parquet, train_file_ids, train_row_numbers, train_labels, target_column, "train", chunk_size
            )
            _write_split_indices_parquet(
                test_parquet, test_file_ids, test_row_numbers, test_labels, target_column, "test", chunk_size
            )
            monitor.sample_now()

        mem_report = monitor.report()
        elapsed_sec = round(time.perf_counter() - start_time, 3)
        train_sha = sha256_file(train_parquet)
        test_sha = sha256_file(test_parquet)

        manifest: dict[str, Any] = {
            "manifest_version": 1,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "split_run_id": split_run_id,
            "task_name": task_name,
            "dataset_run_id": dataset_run_id,
            "cleaning_manifest_sha256": cleaning_manifest_sha256,
            "split_parameters": {
                "target_column": target_column,
                "strategy": "StratifiedShuffleSplit",
                "test_size": float(test_size),
                "train_size": round(1.0 - float(test_size), 6),
                "random_state": int(random_state),
                "lineage_columns": ["source_file_id", "source_row_number"],
                "rare_class_threshold": RARE_CLASS_THRESHOLD,
            },
            "row_counts": {
                "total_rows": total_rows,
                "train_rows": int(len(train_idx)),
                "test_rows": int(len(test_idx)),
                "lineage_overlap_count": overlap,
                "train_fraction": round(len(train_idx) / total_rows, 6),
                "test_fraction": round(len(test_idx) / total_rows, 6),
            },
            "feature_schema": {
                "model_feature_columns": list(schema["model_feature_columns"]),
                "target_columns": list(schema["target_columns"]),
                "metadata_columns": list(schema["metadata_columns"]),
                "lineage_columns": list(schema["lineage_columns"]),
            },
            "observed_classes": list(collected.class_names),
            "rare_classes": rare_classes,
            "class_distribution": distribution,
            "outputs": {
                "train_indices": {
                    "relpath": "train_indices.parquet",
                    "rows": int(len(train_idx)),
                    "sha256": train_sha,
                },
                "test_indices": {
                    "relpath": "test_indices.parquet",
                    "rows": int(len(test_idx)),
                    "sha256": test_sha,
                },
            },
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
            "execution_time_sec": elapsed_sec,
        }

        manifest_json = json.dumps(manifest, indent=2)
        manifest_md = _render_split_markdown(manifest)
        manifests_dir = staged_root / "manifests"
        _atomic_write_text(manifests_dir / "split_manifest.json", manifest_json)
        _atomic_write_text(manifests_dir / "split_manifest.md", manifest_md)

        _publish_staged_split(
            staged_root=staged_root,
            task_dir=task_dir,
            reports_tables_dir=reports_tables_dir,
            split_run_id=split_run_id,
            manifest=manifest,
            manifest_json=manifest_json,
            manifest_md=manifest_md,
        )
        return manifest
    except Exception:
        shutil.rmtree(staged_root, ignore_errors=True)
        raise


def _read_lineage_arrays(parquet_path: Path) -> tuple[np.ndarray, np.ndarray]:
    table = pq.read_table(parquet_path, columns=["source_file_id", "source_row_number"])
    return (
        table.column(0).to_numpy(zero_copy_only=False).astype(np.int32, copy=False),
        table.column(1).to_numpy(zero_copy_only=False).astype(np.int64, copy=False),
    )


def validate_completed_split_output(
    split_task_dir: Path,
    processed_dir: Path | None = None,
) -> dict[str, Any]:
    """Verify marker integrity, checksums, row totals, and train/test lineage disjointness."""
    pointer_path = split_task_dir / "CURRENT_SPLIT.json"
    if not pointer_path.is_file():
        raise RuntimeError(f"Incomplete split output in {split_task_dir}: missing CURRENT_SPLIT.json.")

    pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
    if pointer.get("status") != "completed":
        raise RuntimeError(f"CURRENT_SPLIT.json status is not 'completed': {pointer.get('status')!r}.")

    run_dir = split_task_dir / str(pointer["active_run_relpath"])
    run_success_path = run_dir / "_SUCCESS.json"
    top_success_path = split_task_dir / "manifests" / "_SUCCESS.json"
    top_manifest_path = split_task_dir / "manifests" / "split_manifest.json"
    run_manifest_path = run_dir / "manifests" / "split_manifest.json"

    for required in (run_success_path, top_success_path, top_manifest_path, run_manifest_path):
        if not required.is_file():
            raise RuntimeError(f"Incomplete split output: missing required file {required}.")

    run_success = json.loads(run_success_path.read_text(encoding="utf-8"))
    top_success = json.loads(top_success_path.read_text(encoding="utf-8"))
    expected_sha = str(pointer["manifest_sha256"])
    if (
        run_success.get("manifest_sha256") != expected_sha
        or top_success.get("manifest_sha256") != expected_sha
        or run_success.get("split_run_id") != pointer.get("active_split_run_id")
    ):
        raise RuntimeError("Split completion markers do not match active run manifest checksum or run ID.")

    top_text = top_manifest_path.read_text(encoding="utf-8")
    run_text = run_manifest_path.read_text(encoding="utf-8")
    if (
        hashlib.sha256(top_text.encode("utf-8")).hexdigest() != expected_sha
        or hashlib.sha256(run_text.encode("utf-8")).hexdigest() != expected_sha
    ):
        raise RuntimeError("split_manifest.json checksum mismatch against _SUCCESS.json.")

    manifest = json.loads(run_text)
    outputs = manifest["outputs"]

    for base_dir in (run_dir, split_task_dir):
        for key in ("train_indices", "test_indices"):
            entry = outputs[key]
            pq_path = base_dir / entry["relpath"]
            if not pq_path.is_file():
                raise RuntimeError(f"Missing split Parquet file: {pq_path}.")
            if int(pq.read_metadata(pq_path).num_rows) != entry["rows"]:
                raise RuntimeError(f"Row count mismatch in {pq_path}.")
            if sha256_file(pq_path) != entry["sha256"]:
                raise RuntimeError(f"SHA-256 checksum mismatch in {pq_path}.")

    row_counts = manifest["row_counts"]
    if row_counts["train_rows"] + row_counts["test_rows"] != row_counts["total_rows"]:
        raise RuntimeError("Split manifest train_rows + test_rows != total_rows.")

    train_fids, train_rnums = _read_lineage_arrays(run_dir / outputs["train_indices"]["relpath"])
    test_fids, test_rnums = _read_lineage_arrays(run_dir / outputs["test_indices"]["relpath"])
    overlap = _count_lineage_overlap(train_fids, train_rnums, test_fids, test_rnums)
    if overlap != 0:
        raise RuntimeError(f"Train/test lineage overlap detected during validation: {overlap} key(s).")

    if processed_dir is not None:
        cleaning_manifest = validate_completed_cleaning_output(processed_dir)
        clean_ptr = json.loads((processed_dir / "CURRENT_RUN.json").read_text(encoding="utf-8"))
        if manifest["dataset_run_id"] != clean_ptr["active_run_id"]:
            raise RuntimeError(
                f"Split dataset_run_id {manifest['dataset_run_id']!r} does not match active cleaning run "
                f"{clean_ptr['active_run_id']!r}."
            )
        if manifest["cleaning_manifest_sha256"] != clean_ptr["manifest_sha256"]:
            raise RuntimeError("Split cleaning_manifest_sha256 does not match active cleaning manifest.")
        clean_total = int(cleaning_manifest["row_counts"]["total_cleaned_features_rows"])
        if row_counts["total_rows"] != clean_total:
            raise RuntimeError(f"Split total_rows {row_counts['total_rows']} != cleaned rows {clean_total}.")

    return manifest
