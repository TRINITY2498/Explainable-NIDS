"""Chunked, memory-safe CICIDS2017 data cleaning and Parquet export (Milestone 1C)."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import uuid
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from explainable_nids.config import LabelMappingConfig
from explainable_nids.data.schema import (
    FWD_HEADER_LENGTH_NAME,
    RawColumnSpec,
    RawHeaderInspection,
    canonicalize_zero_float64,
    coerce_numeric_preserving_inf,
    inspect_csv_header,
    normalize_label_text,
    read_csv_text_chunks,
    sha256_file,
)
from explainable_nids.memory import (
    MemoryMonitor,
    MemoryUsageReport,
    ensure_sufficient_available_memory,
)

SUPPORTED_CANONICAL_RELEASE = "CICIDS2017_MachineLearningCVE"
FLOAT32_MAX = float(np.finfo(np.float32).max)
LINEAGE_COLUMNS = ("source_file_id", "source_row_number")
TARGET_COLUMNS = ("label_15", "label_9")
RESERVED_SCHEMA_COLUMNS = frozenset(
    {
        *LINEAGE_COLUMNS,
        *TARGET_COLUMNS,
        "source_filename",
        "raw_label",
    }
)


@dataclass
class _FeatureCleaningStats:
    """Streaming NaN/Inf and float32 precision statistics for one model feature."""

    name: str
    raw_position: int
    nan_before_inf_count: int = 0
    pos_inf_converted_to_nan_count: int = 0
    neg_inf_converted_to_nan_count: int = 0
    total_nan_after_conversion_count: int = 0
    finite_value_count: int = 0
    nonzero_finite_count: int = 0
    overflow_count: int = 0
    underflow_to_zero_count: int = 0
    sum_abs_error: float = 0.0
    max_abs_error: float = 0.0
    max_rel_error: float = 0.0

    def update(
        self,
        arr64: np.ndarray,
        arr32: np.ndarray,
        nan_before: int,
        pos_inf: int,
        neg_inf: int,
    ) -> None:
        self.nan_before_inf_count += nan_before
        self.pos_inf_converted_to_nan_count += pos_inf
        self.neg_inf_converted_to_nan_count += neg_inf
        self.total_nan_after_conversion_count += int(np.isnan(arr32).sum())

        finite_mask = np.isfinite(arr64)
        finite_count = int(finite_mask.sum())
        self.finite_value_count += finite_count
        if finite_count == 0:
            return

        vals64 = arr64[finite_mask]
        vals32_as_64 = arr32[finite_mask].astype(np.float64)
        abs_err = np.abs(vals64 - vals32_as_64)

        self.sum_abs_error += float(abs_err.sum())
        chunk_max_abs = float(abs_err.max())
        if chunk_max_abs > self.max_abs_error:
            self.max_abs_error = chunk_max_abs

        nz_mask = vals64 != 0.0
        nz_count = int(nz_mask.sum())
        self.nonzero_finite_count += nz_count
        if nz_count > 0:
            rel_err = abs_err[nz_mask] / np.abs(vals64[nz_mask])
            chunk_max_rel = float(rel_err.max())
            if chunk_max_rel > self.max_rel_error:
                self.max_rel_error = chunk_max_rel
            self.underflow_to_zero_count += int((arr32[finite_mask][nz_mask] == 0.0).sum())

    def to_dict(self) -> dict[str, Any]:
        mean_abs_error = (
            self.sum_abs_error / self.finite_value_count if self.finite_value_count > 0 else 0.0
        )
        return {
            "name": self.name,
            "raw_position": self.raw_position,
            "nan_before_inf_count": self.nan_before_inf_count,
            "pos_inf_converted_to_nan_count": self.pos_inf_converted_to_nan_count,
            "neg_inf_converted_to_nan_count": self.neg_inf_converted_to_nan_count,
            "total_nan_after_conversion_count": self.total_nan_after_conversion_count,
            "finite_value_count": self.finite_value_count,
            "overflow_count": self.overflow_count,
            "underflow_to_zero_count": self.underflow_to_zero_count,
            "max_abs_precision_loss": self.max_abs_error,
            "mean_abs_precision_loss": mean_abs_error,
            "max_rel_precision_loss": self.max_rel_error,
        }


def _validate_existing_audit_report(
    audit_report_path: Path,
    canonical_release: str,
    target_files: list[Path],
    file_checksums: dict[str, str],
) -> dict[str, Any]:
    """Validate that an existing audit report matches current inputs and passed structural checks."""
    if not audit_report_path.is_file():
        raise FileNotFoundError(f"Audit report not found: {audit_report_path}")

    report = json.loads(audit_report_path.read_text(encoding="utf-8"))
    audited_release = report.get("provenance", {}).get("canonical_release")
    if audited_release != canonical_release:
        raise ValueError(
            f"Audit report release {audited_release!r} does not match expected {canonical_release!r}."
        )

    if report.get("dataset_summary", {}).get("any_fwd_header_length_discrepancy", False):
        raise ValueError(
            f"Audit report {audit_report_path} recorded a Fwd Header Length discrepancy; aborting cleaning."
        )

    unmapped_rows = int(report.get("labels", {}).get("total_unmapped_rows", 0))
    if unmapped_rows > 0:
        raise ValueError(
            f"Audit report {audit_report_path} recorded {unmapped_rows} unmapped label row(s); "
            "resolve configs/label_mapping.yaml before cleaning."
        )

    audited_files = {
        entry["filename"]: entry["sha256"]
        for entry in report.get("provenance", {}).get("files", [])
    }
    for csv_path in target_files:
        if csv_path.name not in audited_files:
            raise ValueError(
                f"Input file {csv_path.name!r} is missing from audit report {audit_report_path}."
            )
        if audited_files[csv_path.name] != file_checksums[csv_path.name]:
            raise ValueError(
                f"Checksum mismatch for {csv_path.name!r}: file changed since audit report {audit_report_path}."
            )

    return report


def _plan_retained_columns(
    header: RawHeaderInspection,
) -> tuple[tuple[RawColumnSpec, ...], tuple[RawColumnSpec, ...], dict[str, Any]]:
    """Validate duplicate header rules and return retained feature & identifier specs."""
    if header.label_column_internal is None:
        raise ValueError(f"CSV file has no Label column: {header.file_path}")

    for grp in header.duplicate_groups:
        if grp.normalized_name != FWD_HEADER_LENGTH_NAME:
            raise ValueError(
                f"Unexpected duplicate column {grp.normalized_name!r} at positions "
                f"{grp.positions} in {header.file_path}; refusing to drop silently."
            )

    fwd_positions = header.fwd_header_length_positions
    if len(fwd_positions) > 2:
        raise ValueError(
            f"Expected at most 2 Fwd Header Length columns in {header.file_path}, "
            f"found {len(fwd_positions)} at positions {fwd_positions}."
        )

    dropped_fwd_pos = fwd_positions[1] if len(fwd_positions) == 2 else None
    retained_features = tuple(
        col
        for col in header.columns
        if col.role == "feature" and col.position != dropped_fwd_pos
    )
    reserved_collisions = [
        col.normalized_name
        for col in retained_features
        if col.normalized_name in RESERVED_SCHEMA_COLUMNS
    ]
    if reserved_collisions:
        raise ValueError(
            f"Reserved target/lineage/metadata column name(s) cannot appear as model features "
            f"in {header.file_path}: {reserved_collisions}."
        )
    identifiers = tuple(col for col in header.columns if col.role == "identifier")

    fwd_decision = {
        "present_count": len(fwd_positions),
        "positions": list(fwd_positions),
        "raw_names": [header.columns[p].raw_name for p in fwd_positions],
        "retained_position": fwd_positions[0] if fwd_positions else None,
        "dropped_duplicate_position": dropped_fwd_pos,
        "verified_identical": None if len(fwd_positions) < 2 else True,
    }
    return retained_features, identifiers, fwd_decision


def _verify_fwd_header_length_chunk(
    chunk: pd.DataFrame,
    header: RawHeaderInspection,
    chunk_idx: int,
    row_offset: int,
) -> None:
    """Verify duplicate Fwd Header Length columns match element-wise before dropping the second."""
    fwd_positions = header.fwd_header_length_positions
    if len(fwd_positions) < 2:
        return

    col_a = header.columns[fwd_positions[0]].internal_name
    col_b = header.columns[fwd_positions[1]].internal_name

    arr_a, _, _, _, unp_a = coerce_numeric_preserving_inf(chunk[col_a])
    arr_b, _, _, _, unp_b = coerce_numeric_preserving_inf(chunk[col_b])
    if unp_a > 0 or unp_b > 0:
        raise ValueError(
            f"Unparseable non-numeric values in duplicate {FWD_HEADER_LENGTH_NAME!r} columns "
            f"of {header.file_path.name} (chunk {chunk_idx})."
        )

    matches = (arr_a == arr_b) | (np.isnan(arr_a) & np.isnan(arr_b))
    if not bool(np.all(matches)):
        bad_local = int(np.flatnonzero(~matches)[0])
        raise ValueError(
            f"Duplicate {FWD_HEADER_LENGTH_NAME!r} mismatch in {header.file_path.name} at "
            f"source_row_number={row_offset + bad_local} (chunk {chunk_idx}): "
            f"{arr_a[bad_local]} != {arr_b[bad_local]}. Aborting without guessing."
        )


def _clean_single_file_to_staging(
    csv_path: Path,
    file_id: int,
    header: RawHeaderInspection,
    retained_features: tuple[RawColumnSpec, ...],
    identifiers: tuple[RawColumnSpec, ...],
    fwd_decision: dict[str, Any],
    mapping_cfg: LabelMappingConfig,
    chunk_size: int,
    memory_monitor: MemoryMonitor,
    staged_features_dir: Path,
    staged_metadata_dir: Path,
    global_feature_stats: dict[str, _FeatureCleaningStats],
) -> dict[str, Any]:
    """Stream-clean one CSV into staged features/ and metadata/ Parquet files."""
    feature_names = [col.normalized_name for col in retained_features]
    identifier_names = [col.normalized_name for col in identifiers]

    feature_schema = pa.schema(
        [
            ("source_file_id", pa.int32()),
            ("source_row_number", pa.int64()),
            *[(fname, pa.float32()) for fname in feature_names],
            ("label_15", pa.string()),
            ("label_9", pa.string()),
        ]
    )
    metadata_schema = pa.schema(
        [
            ("source_file_id", pa.int32()),
            ("source_row_number", pa.int64()),
            ("source_filename", pa.string()),
            *[(iname, pa.string()) for iname in identifier_names],
            ("raw_label", pa.string()),
        ]
    )

    feat_parquet_rel = f"features/{csv_path.stem}.parquet"
    meta_parquet_rel = f"metadata/{csv_path.stem}.parquet"
    feat_parquet_path = staged_features_dir / f"{csv_path.stem}.parquet"
    meta_parquet_path = staged_metadata_dir / f"{csv_path.stem}.parquet"

    label_col = header.label_column_internal
    assert label_col is not None

    row_count = 0
    chunk_count = 0
    raw_label_counts: dict[str, int] = defaultdict(int)
    label_15_counts: dict[str, int] = defaultdict(int)
    label_9_counts: dict[str, int] = defaultdict(int)

    nan_before_total = 0
    pos_inf_total = 0
    neg_inf_total = 0
    nan_after_total = 0

    with (
        pq.ParquetWriter(feat_parquet_path, feature_schema, compression="snappy") as feat_writer,
        pq.ParquetWriter(meta_parquet_path, metadata_schema, compression="snappy") as meta_writer,
    ):
        for chunk_idx, chunk in enumerate(read_csv_text_chunks(csv_path, header, chunk_size)):
            chunk_count += 1
            n_rows = len(chunk)

            _verify_fwd_header_length_chunk(chunk, header, chunk_idx, row_count)

            file_ids_arr = np.full(n_rows, file_id, dtype=np.int32)
            row_nums_arr = np.arange(row_count, row_count + n_rows, dtype=np.int64)

            feature_arrays: list[pa.Array] = [
                pa.array(file_ids_arr, type=pa.int32()),
                pa.array(row_nums_arr, type=pa.int64()),
            ]

            for col_spec in retained_features:
                raw_arr, nan_b, pos_inf, neg_inf, unparseable = coerce_numeric_preserving_inf(
                    chunk[col_spec.internal_name]
                )
                if unparseable > 0:
                    raise ValueError(
                        f"Numeric conversion failure in {csv_path.name} column "
                        f"{col_spec.normalized_name!r} (chunk {chunk_idx}): "
                        f"{unparseable} unparseable value(s)."
                    )

                arr64 = np.where(np.isinf(raw_arr), np.nan, raw_arr)
                overflow_mask = np.isfinite(arr64) & (np.abs(arr64) > FLOAT32_MAX)
                overflow_count = int(overflow_mask.sum())
                if overflow_count > 0:
                    max_mag = float(np.abs(arr64[overflow_mask]).max())
                    raise ValueError(
                        f"Float32 overflow detected in {csv_path.name} column "
                        f"{col_spec.normalized_name!r} (chunk {chunk_idx}): "
                        f"{overflow_count} value(s) exceed float32 max ({FLOAT32_MAX:.3e}), "
                        f"max |value|={max_mag:.6e}."
                    )

                arr64 = canonicalize_zero_float64(arr64)
                arr32 = arr64.astype(np.float32)

                nan_before_total += nan_b
                pos_inf_total += pos_inf
                neg_inf_total += neg_inf
                nan_after_total += int(np.isnan(arr32).sum())

                global_feature_stats[col_spec.normalized_name].update(
                    arr64=arr64,
                    arr32=arr32,
                    nan_before=nan_b,
                    pos_inf=pos_inf,
                    neg_inf=neg_inf,
                )
                feature_arrays.append(pa.array(arr32, type=pa.float32()))

            raw_labels_list = chunk[label_col].astype(str).tolist()
            label_15_list: list[str] = []
            label_9_list: list[str] = []

            for local_i, raw_val in enumerate(raw_labels_list):
                raw_label_counts[raw_val] += 1
                trimmed = normalize_label_text(raw_val)
                try:
                    c15, f9 = mapping_cfg.map_raw_label(trimmed)
                except KeyError as exc:
                    raise ValueError(
                        f"Unknown or unmapped raw label {raw_val!r} in {csv_path.name} at "
                        f"source_row_number={row_count + local_i}. Aborting cleaning."
                    ) from exc
                label_15_list.append(c15)
                label_9_list.append(f9)
                label_15_counts[c15] += 1
                label_9_counts[f9] += 1

            feature_arrays.append(pa.array(label_15_list, type=pa.string()))
            feature_arrays.append(pa.array(label_9_list, type=pa.string()))
            feat_batch = pa.RecordBatch.from_arrays(feature_arrays, schema=feature_schema)
            feat_writer.write_batch(feat_batch)

            meta_arrays: list[pa.Array] = [
                pa.array(file_ids_arr, type=pa.int32()),
                pa.array(row_nums_arr, type=pa.int64()),
                pa.array([csv_path.name] * n_rows, type=pa.string()),
            ]
            for id_col in identifiers:
                meta_arrays.append(pa.array(chunk[id_col.internal_name].astype(str).tolist(), type=pa.string()))
            meta_arrays.append(pa.array(raw_labels_list, type=pa.string()))
            meta_batch = pa.RecordBatch.from_arrays(meta_arrays, schema=metadata_schema)
            meta_writer.write_batch(meta_batch)

            row_count += n_rows
            memory_monitor.sample_now()

    feat_written_rows = int(pq.read_metadata(feat_parquet_path).num_rows)
    meta_written_rows = int(pq.read_metadata(meta_parquet_path).num_rows)
    if feat_written_rows != row_count or meta_written_rows != row_count:
        raise RuntimeError(
            f"Row-count verification failed for {csv_path.name}: raw={row_count}, "
            f"features_parquet={feat_written_rows}, metadata_parquet={meta_written_rows}."
        )

    return {
        "source_file_id": file_id,
        "filename": csv_path.name,
        "sha256": sha256_file(csv_path),
        "file_size_bytes": csv_path.stat().st_size,
        "encoding": header.encoding,
        "chunk_count": chunk_count,
        "raw_row_count": row_count,
        "cleaned_features_row_count": feat_written_rows,
        "cleaned_metadata_row_count": meta_written_rows,
        "features_parquet": feat_parquet_rel,
        "metadata_parquet": meta_parquet_rel,
        "duplicate_column_decision": fwd_decision,
        "missing_and_inf": {
            "nan_before_inf_count": nan_before_total,
            "pos_inf_converted_to_nan_count": pos_inf_total,
            "neg_inf_converted_to_nan_count": neg_inf_total,
            "total_nan_after_conversion_count": nan_after_total,
        },
        "labels": {
            "observed_raw": dict(sorted(raw_label_counts.items())),
            "canonical_15": dict(sorted(label_15_counts.items())),
            "family_9": dict(sorted(label_9_counts.items())),
        },
    }


def _build_cleaning_markdown(manifest: dict[str, Any]) -> str:
    """Format the cleaning manifest into a deterministic Markdown summary."""
    totals = manifest["row_counts"]
    schema = manifest["schema"]
    missing = manifest["missing_and_inf_summary"]
    mem = manifest["memory_usage"]

    lines = [
        "# CICIDS2017 Data Cleaning & Parquet Export Summary",
        "",
        f"- **Canonical Release:** `{manifest['provenance']['canonical_release']}`",
        f"- **Files Cleaned:** {len(manifest['files'])}",
        f"- **Total Raw Rows:** {totals['total_raw_rows']}",
        f"- **Total Cleaned Feature Rows:** {totals['total_cleaned_features_rows']}",
        f"- **Total Cleaned Metadata Rows:** {totals['total_cleaned_metadata_rows']}",
        f"- **Rows Dropped / Deduplicated / Imputed:** 0 / 0 / 0 (all rows preserved, no imputation)",
        f"- **Model Feature Columns (`float32`):** {len(schema['model_feature_columns'])}",
        f"- **Separated Identifier Columns:** {schema['identifier_columns']}",
        "",
        "## Per-File Cleaning & Verification",
        "",
        "| File ID | Filename | Raw Rows | Feature Rows | Metadata Rows | Dup FwdHdrLen | Dropped Pos |",
        "| ---: | :--- | ---: | ---: | ---: | :---: | :---: |",
    ]

    for f in manifest["files"]:
        dup = f["duplicate_column_decision"]
        dropped = dup["dropped_duplicate_position"]
        lines.append(
            f"| {f['source_file_id']} | `{f['filename']}` | {f['raw_row_count']} | "
            f"{f['cleaned_features_row_count']} | {f['cleaned_metadata_row_count']} | "
            f"{'Yes (verified identical)' if dup['present_count'] == 2 else 'No'} | "
            f"{dropped if dropped is not None else 'N/A'} |"
        )

    lines.extend(
        [
            "",
            "## Missing & Infinity Conversion Summary (No Imputation)",
            "",
            f"- **Original `NaN` count (before `±inf` conversion):** {missing['nan_before_inf_count']}",
            f"- **`+inf` converted to `NaN`:** {missing['pos_inf_converted_to_nan_count']}",
            f"- **`-inf` converted to `NaN`:** {missing['neg_inf_converted_to_nan_count']}",
            f"- **Total `NaN` after conversion:** {missing['total_nan_after_conversion_count']}",
            "",
            "## Float32 Conversion & Precision Summary",
            "",
            f"- **Total `float32` overflows:** {manifest['float32_conversion']['total_overflow_count']}",
            f"- **Total `float32` underflows to zero:** {manifest['float32_conversion']['total_underflow_to_zero_count']}",
            f"- **Global max absolute precision loss:** {manifest['float32_conversion']['global_max_abs_precision_loss']:.6e}",
            f"- **Global max relative precision loss:** {manifest['float32_conversion']['global_max_rel_precision_loss']:.6e}",
            "",
            "## Label Distribution (15-Class & 9-Family)",
            "",
            "### Canonical 15-Class Counts",
            "",
        ]
    )

    for lbl, cnt in manifest["labels"]["canonical_15"].items():
        lines.append(f"- `{lbl}`: {cnt}")

    lines.extend(["", "### 9-Family Counts", ""])
    for fam, cnt in manifest["labels"]["family_9"].items():
        lines.append(f"- `{fam}`: {cnt}")

    lines.extend(
        [
            "",
            "## Measured Process Memory Usage (`psutil`)",
            "",
            f"- **Measurement Method:** {mem['method']}",
            f"- **Sampling Interval (s):** {mem['sampling_interval_sec']}",
            f"- **Initial RSS (MiB):** {mem['initial_rss_mb']}",
            f"- **Peak RSS (MiB):** {mem['peak_rss_mb']}",
            f"- **Final RSS (MiB):** {mem['final_rss_mb']}",
            f"- **Samples Collected:** {mem['sample_count']}",
            f"- **Host Total RAM (MiB):** {mem['host_total_mb']}",
            f"- **Host Available RAM at Start / End (MiB):** {mem['host_available_at_start_mb']} / {mem['host_available_at_end_mb']}",
            "",
        ]
    )
    return "\n".join(lines)


def _atomic_write_text(dest: Path, content: str) -> None:
    """Write text to a sibling temporary file and atomically replace destination."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", dir=str(dest.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
        os.replace(tmp_path, dest)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _link_or_copy_tree(src_dir: Path, dest_dir: Path) -> None:
    """Materialize a staged tree using NTFS hardlinks when possible, falling back to copy."""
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


def _write_completion_markers(
    run_dir: Path,
    processed_dir: Path,
    run_id: str,
    manifest: dict[str, Any],
    manifest_sha256: str,
) -> None:
    """Publish completion markers strictly last after all data and manifests exist."""
    marker_payload = json.dumps(
        {
            "status": "completed",
            "run_id": run_id,
            "manifest_sha256": manifest_sha256,
            "file_count": len(manifest["files"]),
            "total_raw_rows": manifest["row_counts"]["total_raw_rows"],
            "total_cleaned_features_rows": manifest["row_counts"]["total_cleaned_features_rows"],
            "total_cleaned_metadata_rows": manifest["row_counts"]["total_cleaned_metadata_rows"],
        },
        indent=2,
    )
    _atomic_write_text(run_dir / "_SUCCESS.json", marker_payload)
    _atomic_write_text(processed_dir / "manifests" / "_SUCCESS.json", marker_payload)
    pointer_payload = json.dumps(
        {
            "status": "completed",
            "active_run_id": run_id,
            "active_run_relpath": f"runs/{run_id}",
            "manifest_sha256": manifest_sha256,
        },
        indent=2,
    )
    _atomic_write_text(processed_dir / "CURRENT_RUN.json", pointer_payload)


def _publish_staged_outputs(
    staged_root: Path,
    processed_dir: Path,
    reports_tables_dir: Path,
    manifest: dict[str, Any],
    manifest_json: str,
    manifest_md: str,
) -> None:
    """Publish staged outputs into a versioned run directory with backup-rollback and final markers."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    reports_tables_dir.mkdir(parents=True, exist_ok=True)

    run_id = f"run_{uuid.uuid4().hex[:12]}"
    runs_dir = processed_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    run_dir = runs_dir / run_id
    backup_dir = processed_dir / f".backup_{run_id}"
    manifest_sha256 = hashlib.sha256(manifest_json.encode("utf-8")).hexdigest()

    # Step 1: Move staged bundle into versioned run directory (single directory move on same drive)
    shutil.move(str(staged_root), str(run_dir))

    # Step 2: Back up any previously published top-level outputs so failure preserves them
    backed_up_processed: list[str] = []
    backed_up_reports: list[str] = []
    backup_dir.mkdir(parents=True, exist_ok=True)

    try:
        for name in ("features", "metadata", "manifests", "CURRENT_RUN.json"):
            existing = processed_dir / name
            if existing.exists():
                shutil.move(str(existing), str(backup_dir / name))
                backed_up_processed.append(name)

        for rname in ("cleaning_summary.json", "cleaning_summary.md"):
            rexisting = reports_tables_dir / rname
            if rexisting.exists():
                shutil.move(str(rexisting), str(backup_dir / rname))
                backed_up_reports.append(rname)

        # Step 3: Populate top-level views and reports, writing completion markers strictly LAST
        for subdir in ("features", "metadata", "manifests"):
            _link_or_copy_tree(run_dir / subdir, processed_dir / subdir)

        _atomic_write_text(reports_tables_dir / "cleaning_summary.json", manifest_json)
        _atomic_write_text(reports_tables_dir / "cleaning_summary.md", manifest_md)
        _write_completion_markers(
            run_dir=run_dir,
            processed_dir=processed_dir,
            run_id=run_id,
            manifest=manifest,
            manifest_sha256=manifest_sha256,
        )
    except Exception:
        # Roll back partial top-level outputs and remove incomplete versioned run
        for name in ("features", "metadata", "manifests", "CURRENT_RUN.json"):
            partial = processed_dir / name
            if partial.is_dir():
                shutil.rmtree(partial, ignore_errors=True)
            elif partial.exists():
                partial.unlink(missing_ok=True)

        for rname in ("cleaning_summary.json", "cleaning_summary.md"):
            rpartial = reports_tables_dir / rname
            if rpartial.exists():
                rpartial.unlink(missing_ok=True)

        for name in backed_up_processed:
            src = backup_dir / name
            if src.exists():
                shutil.move(str(src), str(processed_dir / name))

        for rname in backed_up_reports:
            src = backup_dir / rname
            if src.exists():
                shutil.move(str(src), str(reports_tables_dir / rname))

        shutil.rmtree(run_dir, ignore_errors=True)
        raise
    finally:
        shutil.rmtree(backup_dir, ignore_errors=True)


def validate_completed_cleaning_output(processed_dir: Path) -> dict[str, Any]:
    """Verify that processed_dir holds a complete, marker-verified cleaning output."""
    pointer_path = processed_dir / "CURRENT_RUN.json"
    if not pointer_path.is_file():
        raise RuntimeError(f"Incomplete processed dataset in {processed_dir}: missing CURRENT_RUN.json.")

    pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
    if pointer.get("status") != "completed":
        raise RuntimeError(f"CURRENT_RUN.json status is not 'completed': {pointer.get('status')!r}")

    run_dir = processed_dir / str(pointer["active_run_relpath"])
    run_success_path = run_dir / "_SUCCESS.json"
    top_success_path = processed_dir / "manifests" / "_SUCCESS.json"
    manifest_path = processed_dir / "manifests" / "cleaning_manifest.json"
    run_manifest_path = run_dir / "manifests" / "cleaning_manifest.json"

    for required in (run_success_path, top_success_path, manifest_path, run_manifest_path):
        if not required.is_file():
            raise RuntimeError(f"Incomplete processed dataset: missing required file {required}.")

    run_success = json.loads(run_success_path.read_text(encoding="utf-8"))
    top_success = json.loads(top_success_path.read_text(encoding="utf-8"))
    expected_sha = pointer["manifest_sha256"]
    if (
        run_success.get("manifest_sha256") != expected_sha
        or top_success.get("manifest_sha256") != expected_sha
        or run_success.get("run_id") != pointer.get("active_run_id")
    ):
        raise RuntimeError("Completion markers do not match active run manifest checksum.")

    manifest_text = manifest_path.read_text(encoding="utf-8")
    run_manifest_text = run_manifest_path.read_text(encoding="utf-8")
    actual_sha = hashlib.sha256(manifest_text.encode("utf-8")).hexdigest()
    run_actual_sha = hashlib.sha256(run_manifest_text.encode("utf-8")).hexdigest()
    if actual_sha != expected_sha or run_actual_sha != expected_sha:
        raise RuntimeError("cleaning_manifest.json checksum mismatch against _SUCCESS.json.")

    manifest = json.loads(run_manifest_text)
    for fentry in manifest["files"]:
        for base_dir in (run_dir, processed_dir):
            feat_file = base_dir / fentry["features_parquet"]
            meta_file = base_dir / fentry["metadata_parquet"]
            if not feat_file.is_file() or not meta_file.is_file():
                raise RuntimeError(f"Missing Parquet output for {fentry['filename']} under {base_dir}.")
            if int(pq.read_metadata(feat_file).num_rows) != fentry["cleaned_features_row_count"]:
                raise RuntimeError(f"Row count mismatch in {feat_file}.")
            if int(pq.read_metadata(meta_file).num_rows) != fentry["cleaned_metadata_row_count"]:
                raise RuntimeError(f"Row count mismatch in {meta_file}.")

    return manifest


def run_dataset_cleaning(
    raw_dir: Path,
    processed_dir: Path,
    reports_tables_dir: Path,
    mapping_cfg: LabelMappingConfig,
    canonical_release: str = SUPPORTED_CANONICAL_RELEASE,
    allow_mixed_releases: bool = False,
    audit_report_path: Path | None = None,
    chunk_size: int = 100_000,
    sampling_interval_sec: float = 0.25,
    min_available_ram_mb: float = 256.0,
    csv_files: list[Path] | None = None,
) -> dict[str, Any]:
    """Stream-clean canonical CICIDS2017 CSVs to float32 Parquet with atomic publication."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if allow_mixed_releases:
        raise ValueError("allow_mixed_releases=True is disallowed for canonical dataset cleaning.")
    if canonical_release != SUPPORTED_CANONICAL_RELEASE:
        raise ValueError(
            f"Unsupported canonical_release {canonical_release!r}; "
            f"expected {SUPPORTED_CANONICAL_RELEASE!r}."
        )

    ensure_sufficient_available_memory(min_available_ram_mb)

    target_files = sorted(csv_files) if csv_files is not None else sorted(raw_dir.glob("*.csv"))
    if not target_files:
        raise FileNotFoundError(f"No CSV files found in {raw_dir}.")

    file_checksums = {p.name: sha256_file(p) for p in target_files}
    audit_validated = False
    if audit_report_path is not None:
        _validate_existing_audit_report(
            audit_report_path=audit_report_path,
            canonical_release=canonical_release,
            target_files=target_files,
            file_checksums=file_checksums,
        )
        audit_validated = True

    # Pre-flight header & cross-file schema consistency check before writing anything
    inspections: list[RawHeaderInspection] = []
    planned_columns: list[tuple[tuple[RawColumnSpec, ...], tuple[RawColumnSpec, ...], dict[str, Any]]] = []
    expected_feature_names: list[str] | None = None
    expected_identifier_names: list[str] | None = None

    for csv_path in target_files:
        header = inspect_csv_header(csv_path)
        retained_features, identifiers, fwd_decision = _plan_retained_columns(header)
        f_names = [c.normalized_name for c in retained_features]
        i_names = [c.normalized_name for c in identifiers]

        if expected_feature_names is None:
            expected_feature_names = f_names
            expected_identifier_names = i_names
        else:
            if f_names != expected_feature_names or i_names != expected_identifier_names:
                raise ValueError(
                    f"Cross-file schema mismatch in {csv_path.name}: "
                    "refusing to mix incompatible schemas."
                )

        inspections.append(header)
        planned_columns.append((retained_features, identifiers, fwd_decision))

    assert expected_feature_names is not None
    assert expected_identifier_names is not None

    first_features = planned_columns[0][0]
    global_feature_stats: dict[str, _FeatureCleaningStats] = {
        col.normalized_name: _FeatureCleaningStats(name=col.normalized_name, raw_position=col.position)
        for col in first_features
    }

    processed_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".enids_clean_staging_",
        dir=str(processed_dir.parent),
    ) as tmp_str:
        staged_root_holder = Path(tmp_str)
        staged_root = staged_root_holder / "bundle"
        staged_features_dir = staged_root / "features"
        staged_metadata_dir = staged_root / "metadata"
        staged_manifests_dir = staged_root / "manifests"
        staged_features_dir.mkdir(parents=True)
        staged_metadata_dir.mkdir(parents=True)
        staged_manifests_dir.mkdir(parents=True)

        file_manifests: list[dict[str, Any]] = []
        with MemoryMonitor(sampling_interval_sec=sampling_interval_sec) as monitor:
            for fid, csv_path in enumerate(target_files):
                retained_features, identifiers, fwd_decision = planned_columns[fid]
                f_manifest = _clean_single_file_to_staging(
                    csv_path=csv_path,
                    file_id=fid,
                    header=inspections[fid],
                    retained_features=retained_features,
                    identifiers=identifiers,
                    fwd_decision=fwd_decision,
                    mapping_cfg=mapping_cfg,
                    chunk_size=chunk_size,
                    memory_monitor=monitor,
                    staged_features_dir=staged_features_dir,
                    staged_metadata_dir=staged_metadata_dir,
                    global_feature_stats=global_feature_stats,
                )
                file_manifests.append(f_manifest)
            monitor.sample_now()

        mem_report: MemoryUsageReport = monitor.report()

        global_raw_labels: dict[str, int] = defaultdict(int)
        global_15: dict[str, int] = defaultdict(int)
        global_9: dict[str, int] = defaultdict(int)
        for fm in file_manifests:
            for k, v in fm["labels"]["observed_raw"].items():
                global_raw_labels[k] += v
            for k, v in fm["labels"]["canonical_15"].items():
                global_15[k] += v
            for k, v in fm["labels"]["family_9"].items():
                global_9[k] += v

        per_feature_dicts = [global_feature_stats[name].to_dict() for name in expected_feature_names]

        manifest: dict[str, Any] = {
            "provenance": {
                "canonical_release": canonical_release,
                "audit_report_validated": audit_validated,
                "audit_report_filename": audit_report_path.name if audit_report_path else None,
                "files": [
                    {
                        "source_file_id": fm["source_file_id"],
                        "filename": fm["filename"],
                        "sha256": fm["sha256"],
                        "size_bytes": fm["file_size_bytes"],
                    }
                    for fm in file_manifests
                ],
            },
            "configuration": {
                "chunk_size": chunk_size,
                "numeric_dtype": "float32",
                "inf_policy": "convert_pos_and_neg_inf_to_nan",
                "imputation_applied": False,
                "constant_features_removed": False,
                "deduplication_applied": False,
            },
            "schema": {
                "model_feature_columns": expected_feature_names,
                "target_columns": list(TARGET_COLUMNS),
                "metadata_columns": [
                    "source_filename",
                    *expected_identifier_names,
                    "raw_label",
                ],
                "lineage_columns": list(LINEAGE_COLUMNS),
                "identifier_columns": expected_identifier_names,
            },
            "row_counts": {
                "total_raw_rows": sum(fm["raw_row_count"] for fm in file_manifests),
                "total_cleaned_features_rows": sum(fm["cleaned_features_row_count"] for fm in file_manifests),
                "total_cleaned_metadata_rows": sum(fm["cleaned_metadata_row_count"] for fm in file_manifests),
            },
            "missing_and_inf_summary": {
                "nan_before_inf_count": sum(fm["missing_and_inf"]["nan_before_inf_count"] for fm in file_manifests),
                "pos_inf_converted_to_nan_count": sum(
                    fm["missing_and_inf"]["pos_inf_converted_to_nan_count"] for fm in file_manifests
                ),
                "neg_inf_converted_to_nan_count": sum(
                    fm["missing_and_inf"]["neg_inf_converted_to_nan_count"] for fm in file_manifests
                ),
                "total_nan_after_conversion_count": sum(
                    fm["missing_and_inf"]["total_nan_after_conversion_count"] for fm in file_manifests
                ),
            },
            "float32_conversion": {
                "total_overflow_count": sum(d["overflow_count"] for d in per_feature_dicts),
                "total_underflow_to_zero_count": sum(d["underflow_to_zero_count"] for d in per_feature_dicts),
                "global_max_abs_precision_loss": max(
                    (d["max_abs_precision_loss"] for d in per_feature_dicts),
                    default=0.0,
                ),
                "global_max_rel_precision_loss": max(
                    (d["max_rel_precision_loss"] for d in per_feature_dicts),
                    default=0.0,
                ),
                "per_feature": per_feature_dicts,
            },
            "labels": {
                "observed_raw": dict(sorted(global_raw_labels.items())),
                "canonical_15": dict(sorted(global_15.items())),
                "family_9": dict(sorted(global_9.items())),
                "rare_classes_under_100_rows": {
                    k: v for k, v in sorted(global_15.items()) if v < 100
                },
            },
            "memory_usage": asdict(mem_report),
            "files": file_manifests,
        }

        manifest_json = json.dumps(manifest, indent=2)
        manifest_md = _build_cleaning_markdown(manifest)
        (staged_manifests_dir / "cleaning_manifest.json").write_text(manifest_json, encoding="utf-8")
        (staged_manifests_dir / "cleaning_manifest.md").write_text(manifest_md, encoding="utf-8")

        _publish_staged_outputs(
            staged_root=staged_root,
            processed_dir=processed_dir,
            reports_tables_dir=reports_tables_dir,
            manifest=manifest,
            manifest_json=manifest_json,
            manifest_md=manifest_md,
        )

    return manifest
