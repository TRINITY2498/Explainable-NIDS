"""Chunk-based CICIDS2017 data-quality, schema, duplicate, and label auditor."""

from __future__ import annotations

import hashlib
import json
import tempfile
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from explainable_nids.config import LabelMappingConfig
from explainable_nids.data.schema import (
    RawHeaderInspection,
    inspect_csv_header,
    normalize_label_text,
)
from explainable_nids.memory import (
    MemoryMonitor,
    MemoryUsageReport,
    ensure_sufficient_available_memory,
)

# Compact 22-byte-per-row index record for out-of-core candidate duplicate discovery
HASH_INDEX_DTYPE = np.dtype(
    [
        ("h1", "<u8"),
        ("h2", "<u8"),
        ("file_id", "<u2"),
        ("row_in_file", "<u4"),
    ]
)

_TUPLE_NAN = ("__ENIDS_NAN__",)


@dataclass
class _ColumnRunningStats:
    """Streaming per-column statistics aggregated across chunks without full RAM buffering."""

    position: int
    raw_name: str
    normalized_name: str
    role: str
    dtypes_observed: set[str]
    nan_before_inf: int = 0
    pos_inf_count: int = 0
    neg_inf_count: int = 0
    unparseable_non_numeric_count: int = 0
    nan_after_inf_conversion: int = 0
    negative_count: int = 0
    non_null_after_inf: int = 0
    min_value: float | None = None
    max_value: float | None = None

    def to_dict(self) -> dict[str, Any]:
        is_constant_candidate = False
        if self.role == "feature":
            if self.non_null_after_inf == 0:
                is_constant_candidate = True
            elif self.min_value is not None and self.max_value is not None:
                is_constant_candidate = self.min_value == self.max_value

        return {
            "position": self.position,
            "raw_name": self.raw_name,
            "normalized_name": self.normalized_name,
            "role": self.role,
            "dtypes_observed": sorted(self.dtypes_observed),
            "nan_before_inf_count": self.nan_before_inf,
            "pos_inf_count": self.pos_inf_count,
            "neg_inf_count": self.neg_inf_count,
            "unparseable_non_numeric_count": self.unparseable_non_numeric_count,
            "total_missing_after_inf_to_nan": self.nan_after_inf_conversion,
            "negative_count": self.negative_count,
            "non_null_after_inf_count": self.non_null_after_inf,
            "min_value": self.min_value,
            "max_value": self.max_value,
            "is_constant_candidate": is_constant_candidate,
        }


def _sha256_file(path: Path, block_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(block_size):
            digest.update(chunk)
    return digest.hexdigest()


def _canonicalize_zero_float64(arr: np.ndarray) -> np.ndarray:
    """Normalize -0.0 to +0.0 while keeping NaN, +inf, and -inf distinct."""
    return np.where(arr == 0.0, 0.0, arr)


def _coerce_numeric_preserving_inf(
    series: pd.Series,
) -> tuple[np.ndarray, int, int, int, int]:
    """Canonicalize a decoded textual feature column to float64, keeping +inf/-inf/NaN distinct.

    Returns:
        (float64_arr, nan_before, pos_inf, neg_inf, unparseable_count)
    """
    if pd.api.types.is_numeric_dtype(series.dtype):
        vals = _canonicalize_zero_float64(series.to_numpy(dtype=np.float64, copy=True))
        nan_before = int(np.isnan(vals).sum())
        pos_inf = int(np.isposinf(vals).sum())
        neg_inf = int(np.isneginf(vals).sum())
        return vals, nan_before, pos_inf, neg_inf, 0

    as_str = series.astype("string").str.strip()
    is_missing_str = as_str.isna() | (as_str == "") | as_str.str.lower().isin({"nan", "na", "null", "none"})
    nan_before = int(is_missing_str.sum())

    lower = as_str.str.lower()
    is_pos_inf = lower.isin({"inf", "+inf", "infinity", "+infinity"})
    is_neg_inf = lower.isin({"-inf", "-infinity"})
    pos_inf = int(is_pos_inf.sum())
    neg_inf = int(is_neg_inf.sum())

    numeric = pd.to_numeric(as_str, errors="coerce").to_numpy(dtype=np.float64, copy=True)
    numeric[is_pos_inf.to_numpy(dtype=bool, na_value=False)] = np.inf
    numeric[is_neg_inf.to_numpy(dtype=bool, na_value=False)] = -np.inf
    numeric = _canonicalize_zero_float64(numeric)

    unparseable_mask = np.isnan(numeric) & (
        ~(is_missing_str | is_pos_inf | is_neg_inf).to_numpy(dtype=bool, na_value=False)
    )
    unparseable = int(unparseable_mask.sum())
    return numeric, nan_before, pos_inf, neg_inf, unparseable


def _compute_split_hashes(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Compute two 64-bit candidate hashes per row using disjoint column halves."""
    if df.shape[1] == 0:
        zeros = np.zeros(len(df), dtype=np.uint64)
        return zeros, zeros

    if df.shape[1] == 1:
        col = df.iloc[:, 0]
        h1 = pd.util.hash_pandas_object(df, index=False).to_numpy(dtype=np.uint64)
        if pd.api.types.is_numeric_dtype(col.dtype):
            arr = col.to_numpy(dtype=np.float64, copy=False)
            shifted = pd.Series(arr * np.float64(1.000003) + np.float64(0.125))
            h2 = pd.util.hash_pandas_object(shifted, index=False).to_numpy(dtype=np.uint64)
        else:
            salted = col.astype(str) + "\x01"
            h2 = pd.util.hash_pandas_object(salted, index=False).to_numpy(dtype=np.uint64)
        return h1, h2

    mid = df.shape[1] // 2
    left_df = df.iloc[:, :mid]
    right_df = df.iloc[:, mid:]
    h1 = pd.util.hash_pandas_object(left_df, index=False).to_numpy(dtype=np.uint64)
    h2 = pd.util.hash_pandas_object(right_df, index=False).to_numpy(dtype=np.uint64)
    return h1, h2


def _read_csv_chunks(csv_path: Path, header: RawHeaderInspection, chunk_size: int):
    """Stream CSV chunks as raw decoded textual fields before any numeric parsing."""
    return pd.read_csv(
        csv_path,
        header=0,
        names=header.internal_names,
        dtype=str,
        keep_default_na=False,
        na_filter=False,
        chunksize=chunk_size,
        encoding=header.encoding,
        low_memory=False,
    )


def _canonicalize_chunk_for_audit(
    chunk: pd.DataFrame,
    header: RawHeaderInspection,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict[str, int]]]:
    """Build raw decoded-text view and float64 model-feature view for a single chunk."""
    raw_hash_cols: dict[str, pd.Series] = {}
    feat_hash_cols: dict[str, np.ndarray] = {}
    chunk_col_metrics: dict[str, dict[str, int]] = {}

    for col_spec in header.columns:
        iname = col_spec.internal_name
        series = chunk[iname]

        # Raw CSV record view preserves exact decoded textual fields before numeric parsing.
        raw_hash_cols[iname] = series.astype(str)

        if col_spec.role == "feature":
            raw_arr, nan_b, pos_inf, neg_inf, unparseable = _coerce_numeric_preserving_inf(series)
            # Feature-vector view normalizes ±inf -> NaN (no statistical imputation).
            feat_hash_cols[iname] = np.where(np.isinf(raw_arr), np.nan, raw_arr)

            chunk_col_metrics[iname] = {
                "nan_before_inf": nan_b,
                "pos_inf": pos_inf,
                "neg_inf": neg_inf,
                "unparseable": unparseable,
            }
        else:
            nan_count = int((series.astype("string").str.strip() == "").sum())
            chunk_col_metrics[iname] = {
                "nan_before_inf": nan_count,
                "pos_inf": 0,
                "neg_inf": 0,
                "unparseable": 0,
            }

    raw_hash_df = pd.DataFrame(raw_hash_cols, index=chunk.index)
    feat_hash_df = pd.DataFrame(feat_hash_cols, index=chunk.index)
    return raw_hash_df, feat_hash_df, chunk_col_metrics


def _build_exact_raw_tuple(
    row_pos: int,
    header: RawHeaderInspection,
    chunk: pd.DataFrame,
) -> tuple[str, ...]:
    """Construct an immutable exact-equality tuple of decoded textual CSV fields by position."""
    return tuple(str(chunk[col_spec.internal_name].iat[row_pos]) for col_spec in header.columns)


def _build_exact_feature_tuple(
    row_pos: int,
    feature_cols: tuple[str, ...],
    feat_hash_df: pd.DataFrame,
) -> tuple[Any, ...]:
    """Construct an immutable exact-equality tuple over candidate model features."""
    items: list[Any] = []
    for iname in feature_cols:
        val = float(feat_hash_df[iname].iat[row_pos])
        items.append(_TUPLE_NAN if np.isnan(val) else (0.0 if val == 0.0 else val))
    return tuple(items)


def _find_candidate_rows_by_file(bin_path: Path) -> dict[int, set[int]]:
    """Return {file_id: {row_in_file, ...}} for rows whose 128-bit hash occurs >= 2 times."""
    arr = np.fromfile(bin_path, dtype=HASH_INDEX_DTYPE)
    if len(arr) <= 1:
        return {}

    sorted_arr = np.sort(arr, order=["h1", "h2"])
    same_next = (sorted_arr["h1"][:-1] == sorted_arr["h1"][1:]) & (
        sorted_arr["h2"][:-1] == sorted_arr["h2"][1:]
    )
    in_candidate_group = np.zeros(len(sorted_arr), dtype=bool)
    in_candidate_group[:-1] |= same_next
    in_candidate_group[1:] |= same_next

    cand = sorted_arr[in_candidate_group]
    by_file: dict[int, set[int]] = defaultdict(set)
    for fid, row_idx in zip(cand["file_id"].tolist(), cand["row_in_file"].tolist()):
        by_file[int(fid)].add(int(row_idx))
    return dict(by_file)


def _empty_scope_counts() -> dict[str, int]:
    return {
        "duplicate_groups": 0,
        "excess_duplicate_rows": 0,
        "total_rows_in_duplicate_groups": 0,
    }


def _summarize_verified_duplicate_classes(
    class_occurrences: list[Counter[tuple[int, int]]],
    num_files: int,
) -> dict[str, Any]:
    """Compute exact non-overlapping and per-scope group & excess-row duplicate counts."""
    per_file_within_chunk = [_empty_scope_counts() for _ in range(num_files)]
    per_file_within_file = [_empty_scope_counts() for _ in range(num_files)]

    within_chunk_sum = _empty_scope_counts()
    within_file_sum = _empty_scope_counts()
    global_counts = _empty_scope_counts()
    cross_file = {
        "duplicate_groups": 0,
        "additional_excess_rows_across_files": 0,
        "rows_in_cross_file_groups": 0,
    }

    for occ_counts in class_occurrences:
        total_global = sum(occ_counts.values())
        if total_global < 2:
            continue

        # Global exact counts (computed directly from global equivalence class)
        global_counts["duplicate_groups"] += 1
        global_counts["excess_duplicate_rows"] += total_global - 1
        global_counts["total_rows_in_duplicate_groups"] += total_global

        # Within-chunk exact counts
        by_file_totals: Counter[int] = Counter()
        for (fid, _chunk_idx), c_chunk in occ_counts.items():
            by_file_totals[fid] += c_chunk
            if c_chunk >= 2:
                per_file_within_chunk[fid]["duplicate_groups"] += 1
                per_file_within_chunk[fid]["excess_duplicate_rows"] += c_chunk - 1
                per_file_within_chunk[fid]["total_rows_in_duplicate_groups"] += c_chunk

                within_chunk_sum["duplicate_groups"] += 1
                within_chunk_sum["excess_duplicate_rows"] += c_chunk - 1
                within_chunk_sum["total_rows_in_duplicate_groups"] += c_chunk

        # Within-file exact counts
        for fid, c_file in by_file_totals.items():
            if c_file >= 2:
                per_file_within_file[fid]["duplicate_groups"] += 1
                per_file_within_file[fid]["excess_duplicate_rows"] += c_file - 1
                per_file_within_file[fid]["total_rows_in_duplicate_groups"] += c_file

                within_file_sum["duplicate_groups"] += 1
                within_file_sum["excess_duplicate_rows"] += c_file - 1
                within_file_sum["total_rows_in_duplicate_groups"] += c_file

        # Cross-file exact counts
        n_distinct_files = len(by_file_totals)
        if n_distinct_files >= 2:
            cross_file["duplicate_groups"] += 1
            cross_file["additional_excess_rows_across_files"] += n_distinct_files - 1
            cross_file["rows_in_cross_file_groups"] += total_global

    return {
        "within_chunk_sum": within_chunk_sum,
        "within_file_sum": within_file_sum,
        "cross_file": cross_file,
        "global": global_counts,
        "per_file_within_chunk": per_file_within_chunk,
        "per_file_within_file": per_file_within_file,
    }


def _summarize_verified_conflicts(
    feature_label_buckets: list[dict[str, Counter[tuple[int, int]]]],
    id_to_filename: list[str],
    max_examples: int = 10,
) -> dict[str, Any]:
    """Summarize verified conflicting-label feature groups across scopes."""
    num_files = len(id_to_filename)
    per_file_conflicts = [{"conflicting_groups": 0, "conflicting_rows": 0} for _ in range(num_files)]
    within_chunk_groups = 0
    within_chunk_rows = 0
    within_file_groups_sum = 0
    within_file_rows_sum = 0
    cross_file_groups = 0
    cross_file_rows = 0
    global_groups = 0
    global_rows = 0
    examples: list[dict[str, Any]] = []

    for label_map in feature_label_buckets:
        if len(label_map) < 2:
            continue

        total_rows = sum(sum(c.values()) for c in label_map.values())
        global_groups += 1
        global_rows += total_rows

        chunk_labels: dict[tuple[int, int], set[str]] = defaultdict(set)
        chunk_rows: Counter[tuple[int, int]] = Counter()
        file_labels: dict[int, set[str]] = defaultdict(set)
        file_rows: Counter[int] = Counter()

        for lbl, occ_counts in label_map.items():
            for (fid, chunk_idx), cnt in occ_counts.items():
                chunk_labels[(fid, chunk_idx)].add(lbl)
                chunk_rows[(fid, chunk_idx)] += cnt
                file_labels[fid].add(lbl)
                file_rows[fid] += cnt

        for key, lbls in chunk_labels.items():
            if len(lbls) >= 2:
                within_chunk_groups += 1
                within_chunk_rows += chunk_rows[key]

        for fid, lbls in file_labels.items():
            if len(lbls) >= 2:
                per_file_conflicts[fid]["conflicting_groups"] += 1
                per_file_conflicts[fid]["conflicting_rows"] += file_rows[fid]
                within_file_groups_sum += 1
                within_file_rows_sum += file_rows[fid]

        if len(file_labels) >= 2:
            cross_file_groups += 1
            cross_file_rows += total_rows

        if len(examples) < max_examples:
            examples.append(
                {
                    "row_count": total_rows,
                    "labels": sorted(label_map.keys()),
                    "files": sorted(id_to_filename[fid] for fid in file_labels),
                }
            )

    return {
        "within_chunk": {
            "conflicting_groups": within_chunk_groups,
            "conflicting_rows": within_chunk_rows,
        },
        "within_file_sum": {
            "conflicting_groups": within_file_groups_sum,
            "conflicting_rows": within_file_rows_sum,
        },
        "cross_file": {
            "conflicting_groups": cross_file_groups,
            "rows_in_cross_file_conflicting_groups": cross_file_rows,
        },
        "global": {
            "conflicting_groups": global_groups,
            "conflicting_rows": global_rows,
            "examples": examples,
        },
        "per_file": per_file_conflicts,
    }


def _audit_single_file_phase1(
    csv_path: Path,
    file_id: int,
    mapping_cfg: LabelMappingConfig,
    chunk_size: int,
    memory_monitor: MemoryMonitor,
    raw_hash_handle,
    feat_hash_handle,
) -> tuple[dict[str, Any], RawHeaderInspection]:
    """Stream-audit a single CSV file and write 22-byte candidate hash indices to disk."""
    header = inspect_csv_header(csv_path)
    file_size_bytes = csv_path.stat().st_size
    sha256 = _sha256_file(csv_path)

    col_stats: dict[str, _ColumnRunningStats] = {
        col.internal_name: _ColumnRunningStats(
            position=col.position,
            raw_name=col.raw_name,
            normalized_name=col.normalized_name,
            role=col.role,
            dtypes_observed=set(),
        )
        for col in header.columns
    }

    row_count = 0
    chunk_count = 0
    observed_raw_labels: dict[str, int] = defaultdict(int)
    canonical_15_counts: dict[str, int] = defaultdict(int)
    family_9_counts: dict[str, int] = defaultdict(int)
    unmapped_raw_labels: dict[str, int] = defaultdict(int)

    fwd_positions = header.fwd_header_length_positions
    fwd_internal_names = [header.columns[p].internal_name for p in fwd_positions]
    fwd_mismatch_count = 0
    fwd_mismatch_samples: list[dict[str, Any]] = []

    label_col = header.label_column_internal

    for chunk_idx, chunk in enumerate(_read_csv_chunks(csv_path, header, chunk_size)):
        chunk_count += 1
        chunk_rows = len(chunk)

        raw_hash_df, feat_hash_df, chunk_metrics = _canonicalize_chunk_for_audit(chunk, header)

        for col_spec in header.columns:
            iname = col_spec.internal_name
            stats = col_stats[iname]
            m = chunk_metrics[iname]
            if col_spec.role == "feature":
                stats.dtypes_observed.add("float64_with_unparseable" if m["unparseable"] > 0 else "float64")
            else:
                stats.dtypes_observed.add("string")
            stats.nan_before_inf += m["nan_before_inf"]
            stats.pos_inf_count += m["pos_inf"]
            stats.neg_inf_count += m["neg_inf"]
            stats.unparseable_non_numeric_count += m["unparseable"]

            if col_spec.role == "feature":
                arr = feat_hash_df[iname].to_numpy(dtype=np.float64, copy=False)
                is_nan_after = np.isnan(arr)
                nan_after = int(is_nan_after.sum())
                non_null_after = chunk_rows - nan_after
                stats.nan_after_inf_conversion += nan_after
                stats.non_null_after_inf += non_null_after

                if non_null_after > 0:
                    valid_vals = arr[~is_nan_after]
                    stats.negative_count += int((valid_vals < 0).sum())
                    cmin = float(valid_vals.min())
                    cmax = float(valid_vals.max())
                    stats.min_value = cmin if stats.min_value is None else min(stats.min_value, cmin)
                    stats.max_value = cmax if stats.max_value is None else max(stats.max_value, cmax)
            else:
                stats.nan_after_inf_conversion += m["nan_before_inf"]
                stats.non_null_after_inf += chunk_rows - m["nan_before_inf"]

        # Duplicate Fwd Header Length verification
        if len(fwd_internal_names) > 1:
            base_s = feat_hash_df[fwd_internal_names[0]]
            for dup_iname in fwd_internal_names[1:]:
                dup_s = feat_hash_df[dup_iname]
                mismatch_mask = (base_s != dup_s) & ~(base_s.isna() & dup_s.isna())
                n_mismatch = int(mismatch_mask.sum())
                if n_mismatch > 0:
                    fwd_mismatch_count += n_mismatch
                    if len(fwd_mismatch_samples) < 5:
                        bad_idx = mismatch_mask[mismatch_mask].index[: 5 - len(fwd_mismatch_samples)]
                        for idx in bad_idx:
                            fwd_mismatch_samples.append(
                                {
                                    "chunk_index": chunk_idx,
                                    "row_index": int(idx),
                                    "first_value": None if pd.isna(base_s.loc[idx]) else float(base_s.loc[idx]),
                                    "duplicate_value": None if pd.isna(dup_s.loc[idx]) else float(dup_s.loc[idx]),
                                }
                            )

        # Label audit
        if label_col is not None:
            raw_series = chunk[label_col].astype(str)
            for raw_val in raw_series:
                observed_raw_labels[raw_val] += 1
                trimmed = normalize_label_text(raw_val)
                try:
                    c15, f9 = mapping_cfg.map_raw_label(trimmed)
                except KeyError:
                    unmapped_raw_labels[raw_val] += 1
                else:
                    canonical_15_counts[c15] += 1
                    family_9_counts[f9] += 1

        # Phase 1 candidate hash emission
        row_indices = np.arange(row_count, row_count + chunk_rows, dtype=np.uint32)
        raw_h1, raw_h2 = _compute_split_hashes(raw_hash_df)
        feat_h1, feat_h2 = _compute_split_hashes(feat_hash_df)

        raw_rec = np.empty(chunk_rows, dtype=HASH_INDEX_DTYPE)
        raw_rec["h1"] = raw_h1
        raw_rec["h2"] = raw_h2
        raw_rec["file_id"] = np.uint16(file_id)
        raw_rec["row_in_file"] = row_indices
        raw_rec.tofile(raw_hash_handle)

        feat_rec = np.empty(chunk_rows, dtype=HASH_INDEX_DTYPE)
        feat_rec["h1"] = feat_h1
        feat_rec["h2"] = feat_h2
        feat_rec["file_id"] = np.uint16(file_id)
        feat_rec["row_in_file"] = row_indices
        feat_rec.tofile(feat_hash_handle)

        row_count += chunk_rows
        memory_monitor.sample_now()

    fwd_check = {
        "present_count": len(fwd_positions),
        "has_duplicate": len(fwd_positions) > 1,
        "positions": list(fwd_positions),
        "raw_names": [header.columns[p].raw_name for p in fwd_positions],
        "mismatch_count": fwd_mismatch_count,
        "is_identical": (fwd_mismatch_count == 0) if len(fwd_positions) > 1 else None,
        "discrepancy_detected": fwd_mismatch_count > 0,
        "sample_mismatches": fwd_mismatch_samples,
    }

    file_report = {
        "filename": csv_path.name,
        "path": str(csv_path),
        "file_size_bytes": file_size_bytes,
        "sha256": sha256,
        "encoding": header.encoding,
        "row_count": row_count,
        "chunk_count": chunk_count,
        "column_count": len(header.columns),
        "raw_header_columns": [
            {
                "position": c.position,
                "raw_name": c.raw_name,
                "normalized_name": c.normalized_name,
                "role": c.role,
            }
            for c in header.columns
        ],
        "duplicate_header_groups": [
            {
                "normalized_name": grp.normalized_name,
                "positions": list(grp.positions),
                "raw_names": list(grp.raw_names),
            }
            for grp in header.duplicate_groups
        ],
        "fwd_header_length_check": fwd_check,
        "identifier_columns": [
            header.columns[p].normalized_name
            for p, c in enumerate(header.columns)
            if c.role == "identifier"
        ],
        "labels": {
            "observed_raw": dict(sorted(observed_raw_labels.items())),
            "canonical_15": dict(sorted(canonical_15_counts.items())),
            "family_9": dict(sorted(family_9_counts.items())),
            "unmapped_raw": dict(sorted(unmapped_raw_labels.items())),
        },
        "columns": [col_stats[c.internal_name].to_dict() for c in header.columns],
    }

    return file_report, header


def _verify_candidates_phase2(
    target_files: list[Path],
    headers: list[RawHeaderInspection],
    raw_candidates: dict[int, set[int]],
    feat_candidates: dict[int, set[int]],
    chunk_size: int,
    memory_monitor: MemoryMonitor,
) -> dict[str, Any]:
    """Stream only files with candidate rows and verify exact value-tuple equality."""
    raw_buckets: dict[tuple[int, int], dict[tuple[Any, ...], Counter[tuple[int, int]]]] = defaultdict(dict)
    feat_buckets: dict[tuple[int, int], dict[tuple[Any, ...], dict[str, Counter[tuple[int, int]]]]] = defaultdict(dict)

    verified_raw_rows = 0
    verified_feat_rows = 0

    for fid, csv_path in enumerate(target_files):
        raw_set = raw_candidates.get(fid, set())
        feat_set = feat_candidates.get(fid, set())
        if not raw_set and not feat_set:
            continue

        header = headers[fid]
        feature_cols = header.feature_internal_columns
        label_col = header.label_column_internal
        row_offset = 0

        for chunk_idx, chunk in enumerate(_read_csv_chunks(csv_path, header, chunk_size)):
            chunk_len = len(chunk)
            chunk_end = row_offset + chunk_len
            local_raw_rows = [r - row_offset for r in raw_set if row_offset <= r < chunk_end]
            local_feat_rows = [r - row_offset for r in feat_set if row_offset <= r < chunk_end]

            if local_raw_rows or local_feat_rows:
                raw_hash_df, feat_hash_df, _ = _canonicalize_chunk_for_audit(chunk, header)

                if local_raw_rows:
                    raw_h1, raw_h2 = _compute_split_hashes(raw_hash_df)
                    for rpos in local_raw_rows:
                        verified_raw_rows += 1
                        hkey = (int(raw_h1[rpos]), int(raw_h2[rpos]))
                        raw_tup = _build_exact_raw_tuple(rpos, header, chunk)
                        bucket = raw_buckets[hkey]
                        if raw_tup not in bucket:
                            bucket[raw_tup] = Counter()
                        bucket[raw_tup][(fid, chunk_idx)] += 1

                if local_feat_rows:
                    feat_h1, feat_h2 = _compute_split_hashes(feat_hash_df)
                    for rpos in local_feat_rows:
                        verified_feat_rows += 1
                        hkey = (int(feat_h1[rpos]), int(feat_h2[rpos]))
                        feat_tup = _build_exact_feature_tuple(rpos, feature_cols, feat_hash_df)
                        if label_col is not None:
                            trimmed_lbl = normalize_label_text(str(chunk[label_col].iat[rpos]))
                        else:
                            trimmed_lbl = "<NO_LABEL_COLUMN>"

                        bucket = feat_buckets[hkey]
                        if feat_tup not in bucket:
                            bucket[feat_tup] = {}
                        if trimmed_lbl not in bucket[feat_tup]:
                            bucket[feat_tup][trimmed_lbl] = Counter()
                        bucket[feat_tup][trimmed_lbl][(fid, chunk_idx)] += 1

            row_offset = chunk_end
            memory_monitor.sample_now()

    raw_collisions = sum(max(0, len(bucket) - 1) for bucket in raw_buckets.values())
    feat_collisions = sum(max(0, len(bucket) - 1) for bucket in feat_buckets.values())

    raw_classes = [occ for bucket in raw_buckets.values() for occ in bucket.values()]
    matching_label_classes = [
        occ
        for bucket in feat_buckets.values()
        for label_map in bucket.values()
        for occ in label_map.values()
    ]
    feature_label_groups = [
        label_map
        for bucket in feat_buckets.values()
        for label_map in bucket.values()
    ]

    return {
        "raw_classes": raw_classes,
        "matching_label_classes": matching_label_classes,
        "feature_label_groups": feature_label_groups,
        "verification_stats": {
            "raw_candidate_rows_verified": verified_raw_rows,
            "feature_candidate_rows_verified": verified_feat_rows,
            "raw_hash_collisions_detected": raw_collisions,
            "feature_hash_collisions_detected": feat_collisions,
        },
    }


def _build_markdown_report(report: dict[str, Any]) -> str:
    """Format an audit summary dictionary into deterministic Markdown."""
    summary = report["dataset_summary"]
    dups = report["duplicates"]
    raw_d = dups["exact_raw_record_duplicates"]
    feat_match = dups["model_feature_vector_duplicates"]["matching_label_duplicates"]
    conflicts = dups["model_feature_vector_duplicates"]["conflicting_label_feature_groups"]
    hashing = dups["hashing_and_verification"]
    labels = report["labels"]
    mem = report["memory_usage"]

    lines = [
        "# CICIDS2017 Dataset Audit Report",
        "",
        f"- **Canonical Release:** `{report['provenance']['canonical_release']}`",
        f"- **Files Audited:** {summary['file_count']}",
        f"- **Total Rows:** {summary['total_rows']}",
        f"- **Chunk Size:** {summary['chunk_size']}",
        f"- **Unmapped Label Records:** {labels['total_unmapped_rows']}",
        f"- **Fwd Header Length Discrepancy Detected:** {summary['any_fwd_header_length_discrepancy']}",
        "",
        "## File Provenance & Schema Checks",
        "",
        "| File | Rows | Cols | Encoding | Dup FwdHdrLen | Identical | Raw Dup Groups (File) | Raw Excess (File) | Feat+Lbl Groups (File) |",
        "| :--- | ---: | ---: | :--- | :---: | :---: | ---: | ---: | ---: |",
    ]

    for f in report["files"]:
        fwd = f["fwd_header_length_check"]
        identical_str = "N/A" if fwd["is_identical"] is None else ("Yes" if fwd["is_identical"] else "NO (DIFF)")
        raw_wf = f["exact_raw_record_duplicates"]["within_file"]
        feat_wf = f["model_feature_vector_duplicates"]["matching_label_within_file"]
        lines.append(
            f"| `{f['filename']}` | {f['row_count']} | {f['column_count']} | `{f['encoding']}` | "
            f"{'Yes' if fwd['has_duplicate'] else 'No'} | {identical_str} | "
            f"{raw_wf['duplicate_groups']} | {raw_wf['excess_duplicate_rows']} | {feat_wf['duplicate_groups']} |"
        )

    lines.extend(
        [
            "",
            "## Duplicate Analysis (Two Distinct Concepts)",
            "",
            f"- **Scope Overlap Note:** {dups['scope_overlap_explanation']}",
            f"- **Hashing & Verification:** {hashing['verification_guarantee']} "
            f"(raw verified={hashing['raw_candidate_rows_verified']}, raw collisions={hashing['raw_hash_collisions_detected']}; "
            f"feature verified={hashing['feature_candidate_rows_verified']}, feature collisions={hashing['feature_hash_collisions_detected']})",
            "",
            "### 1. Exact Raw-Record Duplicates (All Original Positional Columns, Identifiers & Raw Labels)",
            "",
            f"- **Within-Chunk Sum:** groups={raw_d['within_chunk_sum']['duplicate_groups']}, "
            f"excess_rows={raw_d['within_chunk_sum']['excess_duplicate_rows']}, "
            f"total_rows={raw_d['within_chunk_sum']['total_rows_in_duplicate_groups']}",
            f"- **Within-File Sum:** groups={raw_d['within_file_sum']['duplicate_groups']}, "
            f"excess_rows={raw_d['within_file_sum']['excess_duplicate_rows']}, "
            f"total_rows={raw_d['within_file_sum']['total_rows_in_duplicate_groups']}",
            f"- **Cross-File (Keys Spanning >=2 Files):** groups={raw_d['cross_file']['duplicate_groups']}, "
            f"additional_excess_rows={raw_d['cross_file']['additional_excess_rows_across_files']}, "
            f"rows_in_cross_file_groups={raw_d['cross_file']['rows_in_cross_file_groups']}",
            f"- **Global (Computed Directly):** groups={raw_d['global']['duplicate_groups']}, "
            f"excess_rows={raw_d['global']['excess_duplicate_rows']}, "
            f"total_rows={raw_d['global']['total_rows_in_duplicate_groups']}",
            "",
            "### 2A. Model Feature-Vector Duplicates — Matching Label (Excludes Identifiers; NOT Exact Raw Duplicates)",
            "",
            f"- **Within-Chunk Sum:** groups={feat_match['within_chunk_sum']['duplicate_groups']}, "
            f"excess_rows={feat_match['within_chunk_sum']['excess_duplicate_rows']}",
            f"- **Within-File Sum:** groups={feat_match['within_file_sum']['duplicate_groups']}, "
            f"excess_rows={feat_match['within_file_sum']['excess_duplicate_rows']}",
            f"- **Cross-File (Keys Spanning >=2 Files):** groups={feat_match['cross_file']['duplicate_groups']}, "
            f"additional_excess_rows={feat_match['cross_file']['additional_excess_rows_across_files']}, "
            f"rows_in_cross_file_groups={feat_match['cross_file']['rows_in_cross_file_groups']}",
            f"- **Global (Computed Directly):** groups={feat_match['global']['duplicate_groups']}, "
            f"excess_rows={feat_match['global']['excess_duplicate_rows']}, "
            f"total_rows={feat_match['global']['total_rows_in_duplicate_groups']}",
            "",
            "### 2B. Conflicting-Label Feature Groups (Identical Model Features, Different Labels)",
            "",
            f"- **Within-Chunk:** groups={conflicts['within_chunk']['conflicting_groups']}, rows={conflicts['within_chunk']['conflicting_rows']}",
            f"- **Within-File Sum:** groups={conflicts['within_file_sum']['conflicting_groups']}, rows={conflicts['within_file_sum']['conflicting_rows']}",
            f"- **Cross-File:** groups={conflicts['cross_file']['conflicting_groups']}, rows={conflicts['cross_file']['rows_in_cross_file_conflicting_groups']}",
            f"- **Global (Computed Directly):** groups={conflicts['global']['conflicting_groups']}, rows={conflicts['global']['conflicting_rows']}",
            "",
            "## Label Distribution (15-Class & 9-Family)",
            "",
            "### Canonical 15-Class Counts",
            "",
        ]
    )

    for lbl, cnt in labels["canonical_15"].items():
        lines.append(f"- `{lbl}`: {cnt}")

    lines.extend(["", "### 9-Family Counts", ""])
    for fam, cnt in labels["family_9"].items():
        lines.append(f"- `{fam}`: {cnt}")

    if labels["unmapped_raw"]:
        lines.extend(["", "### Unmapped Raw Labels (Action Required)", ""])
        for raw_lbl, cnt in labels["unmapped_raw"].items():
            lines.append(f"- `{raw_lbl!r}`: {cnt}")

    lines.extend(
        [
            "",
            "## Data-Quality Anomalies (Observation Only — No Imputation or Removal)",
            "",
            f"- **Columns with `±inf` values:** {len(summary['columns_with_inf'])} -> {summary['columns_with_inf']}",
            f"- **Columns with `NaN` (before inf conversion):** {len(summary['columns_with_nan_before_inf'])} -> {summary['columns_with_nan_before_inf']}",
            f"- **Columns with suspicious negative values:** {len(summary['columns_with_negative_values'])} -> {summary['columns_with_negative_values']}",
            f"- **Constant-feature candidates (full-audit observation only):** {len(summary['constant_feature_candidates'])} -> {summary['constant_feature_candidates']}",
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


def run_dataset_audit(
    raw_dir: Path,
    mapping_cfg: LabelMappingConfig,
    output_dir: Path,
    canonical_release: str = "CICIDS2017_MachineLearningCVE",
    chunk_size: int = 100_000,
    sampling_interval_sec: float = 0.25,
    min_available_ram_mb: float = 256.0,
    report_stem: str = "data_audit_report",
    csv_files: list[Path] | None = None,
) -> dict[str, Any]:
    """Run a chunked, two-phase verified audit over CSV files and write JSON + Markdown reports."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")

    ensure_sufficient_available_memory(min_available_ram_mb)

    target_files = sorted(csv_files) if csv_files is not None else sorted(raw_dir.glob("*.csv"))
    if not target_files:
        raise FileNotFoundError(f"No CSV files found in {raw_dir}.")

    output_dir.mkdir(parents=True, exist_ok=True)

    file_reports: list[dict[str, Any]] = []
    headers: list[RawHeaderInspection] = []
    global_observed_raw: dict[str, int] = defaultdict(int)
    global_c15: dict[str, int] = defaultdict(int)
    global_f9: dict[str, int] = defaultdict(int)
    global_unmapped: dict[str, int] = defaultdict(int)

    cols_with_inf: set[str] = set()
    cols_with_nan_before: set[str] = set()
    cols_with_neg: set[str] = set()
    feature_min: dict[str, float | None] = {}
    feature_max: dict[str, float | None] = {}
    feature_non_null: dict[str, int] = defaultdict(int)

    id_to_filename = [p.name for p in target_files]

    with tempfile.TemporaryDirectory(prefix="enids_audit_") as tmp_dir:
        raw_hash_path = Path(tmp_dir) / "raw_hashes.bin"
        feat_hash_path = Path(tmp_dir) / "feat_hashes.bin"

        with MemoryMonitor(sampling_interval_sec=sampling_interval_sec) as monitor:
            with raw_hash_path.open("wb") as raw_h_out, feat_hash_path.open("wb") as feat_h_out:
                for fid, csv_path in enumerate(target_files):
                    f_report, header = _audit_single_file_phase1(
                        csv_path=csv_path,
                        file_id=fid,
                        mapping_cfg=mapping_cfg,
                        chunk_size=chunk_size,
                        memory_monitor=monitor,
                        raw_hash_handle=raw_h_out,
                        feat_hash_handle=feat_h_out,
                    )
                    file_reports.append(f_report)
                    headers.append(header)

                    for k, v in f_report["labels"]["observed_raw"].items():
                        global_observed_raw[k] += v
                    for k, v in f_report["labels"]["canonical_15"].items():
                        global_c15[k] += v
                    for k, v in f_report["labels"]["family_9"].items():
                        global_f9[k] += v
                    for k, v in f_report["labels"]["unmapped_raw"].items():
                        global_unmapped[k] += v

                    for col in f_report["columns"]:
                        cname = col["normalized_name"]
                        if col["pos_inf_count"] > 0 or col["neg_inf_count"] > 0:
                            cols_with_inf.add(cname)
                        if col["nan_before_inf_count"] > 0:
                            cols_with_nan_before.add(cname)
                        if col["role"] == "feature":
                            if col["negative_count"] > 0:
                                cols_with_neg.add(cname)
                            feature_non_null[cname] += col["non_null_after_inf_count"]
                            if col["min_value"] is not None:
                                prev_min = feature_min.get(cname)
                                feature_min[cname] = (
                                    col["min_value"] if prev_min is None else min(prev_min, col["min_value"])
                                )
                            if col["max_value"] is not None:
                                prev_max = feature_max.get(cname)
                                feature_max[cname] = (
                                    col["max_value"] if prev_max is None else max(prev_max, col["max_value"])
                                )

            raw_candidates = _find_candidate_rows_by_file(raw_hash_path)
            feat_candidates = _find_candidate_rows_by_file(feat_hash_path)
            monitor.sample_now()

            verified = _verify_candidates_phase2(
                target_files=target_files,
                headers=headers,
                raw_candidates=raw_candidates,
                feat_candidates=feat_candidates,
                chunk_size=chunk_size,
                memory_monitor=monitor,
            )

            raw_summary = _summarize_verified_duplicate_classes(verified["raw_classes"], len(target_files))
            feat_match_summary = _summarize_verified_duplicate_classes(
                verified["matching_label_classes"], len(target_files)
            )
            conflict_summary = _summarize_verified_conflicts(verified["feature_label_groups"], id_to_filename)

            for fid, f_report in enumerate(file_reports):
                f_report["exact_raw_record_duplicates"] = {
                    "within_chunk_sum": raw_summary["per_file_within_chunk"][fid],
                    "within_file": raw_summary["per_file_within_file"][fid],
                }
                f_report["model_feature_vector_duplicates"] = {
                    "matching_label_within_chunk_sum": feat_match_summary["per_file_within_chunk"][fid],
                    "matching_label_within_file": feat_match_summary["per_file_within_file"][fid],
                    "conflicting_label_within_file": conflict_summary["per_file"][fid],
                }

            monitor.sample_now()

        mem_report: MemoryUsageReport = monitor.report()

    constant_candidates = sorted(
        cname
        for cname, non_null in feature_non_null.items()
        if non_null == 0 or (feature_min.get(cname) is not None and feature_min[cname] == feature_max[cname])
    )
    total_rows = sum(f["row_count"] for f in file_reports)
    rare_classes_15 = {k: v for k, v in sorted(global_c15.items()) if v < 100}

    report: dict[str, Any] = {
        "provenance": {
            "canonical_release": canonical_release,
            "raw_dir": str(raw_dir),
            "files": [
                {"filename": f["filename"], "sha256": f["sha256"], "size_bytes": f["file_size_bytes"]}
                for f in file_reports
            ],
        },
        "dataset_summary": {
            "file_count": len(file_reports),
            "total_rows": total_rows,
            "chunk_size": chunk_size,
            "any_fwd_header_length_discrepancy": any(
                f["fwd_header_length_check"]["discrepancy_detected"] for f in file_reports
            ),
            "columns_with_inf": sorted(cols_with_inf),
            "columns_with_nan_before_inf": sorted(cols_with_nan_before),
            "columns_with_negative_values": sorted(cols_with_neg),
            "constant_feature_candidates": constant_candidates,
        },
        "duplicates": {
            "scope_overlap_explanation": (
                "within_chunk is a subset of within_file, and within_file groups overlap with cross_file groups "
                "whenever a duplicate key appears >=2 times in one file and also appears in another file. "
                "Therefore, global group and excess-row counts are computed directly over verified global equivalence "
                "classes and are NEVER obtained by summing within_chunk, within_file, or cross_file counts."
            ),
            "hashing_and_verification": {
                "phase_1_candidate_hashing": (
                    "128-bit split-column hashing via pandas.util.hash_pandas_object on two disjoint column halves "
                    "(22-byte-per-row out-of-core index records). Raw-record hashing operates on decoded textual CSV "
                    "fields prior to numeric parsing or float conversion (preserving whitespace, '80' vs '80.0' vs '80.00', "
                    "integers >2^53, empty strings vs 'NaN', identifier columns, duplicate-header positions, and raw labels). "
                    "Model-feature hashing canonicalizes numeric features to float64 with -0.0 normalized to +0.0, "
                    "±inf normalized to NaN, and identifier metadata excluded."
                ),
                "phase_2_collision_handling": (
                    "All hash groups with count >= 2 are re-read selectively by (file_id, row_in_file) and grouped by "
                    "exact immutable value tuples. Hash inequality guarantees non-equality; equality is asserted ONLY "
                    "after exact tuple verification, and any hash collisions are explicitly counted and separated."
                ),
                "verification_guarantee": "Exact value-tuple verified after 128-bit candidate bucketing",
                **verified["verification_stats"],
            },
            "exact_raw_record_duplicates": {
                "definition": (
                    "Compares all original CSV cell values as decoded textual fields at exact original positions prior to "
                    "numeric parsing or float conversion (preserving whitespace, textual numeric representations, "
                    "empty fields vs 'NaN', identifier metadata, duplicate-header positions, and raw unstripped labels)."
                ),
                "within_chunk_sum": raw_summary["within_chunk_sum"],
                "within_file_sum": raw_summary["within_file_sum"],
                "cross_file": raw_summary["cross_file"],
                "global": raw_summary["global"],
            },
            "model_feature_vector_duplicates": {
                "definition": (
                    "Compares candidate model feature columns only (excluding identifier metadata; ±inf normalized to NaN). "
                    "Distinct from exact raw-record duplicates."
                ),
                "matching_label_duplicates": {
                    "definition": "Identical candidate model feature vector with matching trimmed label.",
                    "within_chunk_sum": feat_match_summary["within_chunk_sum"],
                    "within_file_sum": feat_match_summary["within_file_sum"],
                    "cross_file": feat_match_summary["cross_file"],
                    "global": feat_match_summary["global"],
                },
                "conflicting_label_feature_groups": {
                    "definition": (
                        "Identical candidate model feature vector paired with >= 2 distinct trimmed labels. "
                        "Not counted as exact raw-record duplicates."
                    ),
                    "within_chunk": conflict_summary["within_chunk"],
                    "within_file_sum": conflict_summary["within_file_sum"],
                    "cross_file": conflict_summary["cross_file"],
                    "global": conflict_summary["global"],
                },
            },
        },
        "labels": {
            "observed_raw": dict(sorted(global_observed_raw.items())),
            "canonical_15": dict(sorted(global_c15.items())),
            "family_9": dict(sorted(global_f9.items())),
            "unmapped_raw": dict(sorted(global_unmapped.items())),
            "total_unmapped_rows": sum(global_unmapped.values()),
            "rare_classes_under_100_rows": rare_classes_15,
        },
        "memory_usage": asdict(mem_report),
        "files": file_reports,
    }

    json_path = output_dir / f"{report_stem}.json"
    md_path = output_dir / f"{report_stem}.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(_build_markdown_report(report), encoding="utf-8")

    return report
