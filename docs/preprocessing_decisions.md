# Preprocessing & Data-Integrity Decisions

This document records all dataset-handling rules to ensure reproducibility, zero data leakage, and safe execution on a Windows 11 host with 8 GB RAM (`E:\Explainable NIDS`).

## 1. Dataset Provenance
- **Canonical release:** `CICIDS2017_MachineLearningCVE` (8 CSV files).
- **No silent mixing:** Do not combine `MachineLearningCVE` and `TrafficLabelling` CSVs in the same experiment without independent schema and provenance validation.
- **Audit logging:** Record exact filenames, file sizes, SHA-256 hashes, and release identifier in M1B audit reports. Datasets are placed manually in `data/raw/` (never auto-downloaded).

## 2. Duplicate Columns (`Fwd Header Length`)
- Raw `MachineLearningCVE` CSVs are known to contain two columns named `Fwd Header Length` (with whitespace/suffix variations depending on parser).
- **Rule:** Explicitly inspect both columns across every row in each file.
  - If they are element-wise identical: retain one, drop the duplicate, and record verification evidence in the audit output.
  - If any discrepancy exists: **halt immediately and report the discrepancy**—never arbitrarily select one column.

## 3. Missing & Infinite Values
- **Rule (`±inf -> NaN`):** Convert `+inf` and `-inf` to `NaN` during Milestone 1 audit/cleaning, while logging separate per-column counts of original `NaN`, `+inf`, and `-inf` beforehand.
- **No Milestone 1 imputation:** Do **not** run mean/median/mode or any statistical imputation in Milestone 1. Imputation (if needed) must be fitted strictly on training data in Milestone 2.

## 4. Duplicate Rows (Two Distinct Concepts)
- **Concept 1 — Exact Raw-Record Duplicates:** Compare all original CSV cell values as decoded textual fields at exact original positions **prior to numeric parsing or float conversion**, preserving whitespace, textual numeric formatting (`"80"` vs `"80.0"` vs `"80.00"`), integers $> 2^{53}$, empty fields vs `"NaN"`, identifier metadata (`Flow ID`, `Source IP`, `Destination IP`, `Timestamp`), duplicate-header positions, and raw unstripped labels. Records differing only in identifiers or textual formatting are **not** exact raw-record duplicates.
- **Concept 2 — Model Feature-Vector Duplicates:** Compare candidate model features only (excluding identifier metadata; `±inf` normalized to `NaN`), separated into:
  - *Matching-label feature duplicates* (same feature vector + matching trimmed label)
  - *Conflicting-label feature groups* (same feature vector + `>= 2` distinct trimmed labels)
  - Neither is reported as an exact raw-record duplicate.
- **Counting Definitions & Scope Overlap:** Distinguish `duplicate_groups`, `excess_duplicate_rows` ($\sum (c - 1)$), and `total_rows_in_duplicate_groups` ($\sum c$) across `within_chunk`, `within_file`, `cross_file`, and `global`. Because `within_chunk` overlaps `within_file` and `within_file` overlaps `cross_file`, `global` counts are computed directly on verified global equivalence classes and are never obtained by summing overlapping counts.
- **Candidate Hashing + Exact Verification:** Phase 1 uses 128-bit split-column hashing out-of-core to locate candidate rows (`hash count >= 2`); Phase 2 re-streams candidate rows and verifies exact immutable value-tuple equality, detecting and reporting any hash collisions.
- **No silent deletion:** Do not drop duplicates in Milestone 1 unless an explicit, documented policy is approved after inspecting M1B audit results.

## 5. Constant / Zero-Variance Features
- **Rule:** Identify zero-variance columns during Milestone 1 audit for diagnostic reporting only.
- **Leakage prevention:** Do **not** remove constant features using full-dataset statistics in Milestone 1. Final constant-feature removal must be decided strictly from the training split in Milestone 2.

## 6. Suspicious Negative Values
- **Rule:** Audit and report negative values in features expected to be non-negative (e.g., `Flow Duration`, packet/byte counts, IATs, header lengths) as data-quality anomalies.
- **No automatic row deletion:** Do not delete rows due to negative values without a documented, feature-specific justification.

## 7. Identifier Metadata Separation & Column Group Contract
- The cleaning manifest defines four **pairwise-disjoint** semantic column groups under `schema`:
  1. `model_feature_columns`: eligible numeric predictive features (`float32`) only.
  2. `target_columns`: `["label_15", "label_9"]` only.
  3. `metadata_columns`: `["source_filename", ...identifier_columns..., "raw_label"]` (identifiers such as `Flow ID`, `Source IP`, `Destination IP`, `Timestamp`, plus `source_filename` and `raw_label`).
  4. `lineage_columns`: `["source_file_id", "source_row_number"]`.
- **Physical join keys vs. semantic membership:** `lineage_columns` physically appear in both `features/*.parquet` (`lineage_columns + model_feature_columns + target_columns`) and `metadata/*.parquet` (`lineage_columns + metadata_columns`) to guarantee 1-to-1 row alignment, but they never appear in `model_feature_columns` or `metadata_columns`. Reserved target/lineage/metadata names are rejected if encountered as feature columns in raw CSVs.

## 8. Memory Efficiency, Streaming Parquet & Publication Contract
- **Storage format:** In Milestone 1C, eligible numeric features are validated against `float32` bounds (aborting on `float32` overflow or unparseable numeric strings), normalized (`-0.0 -> +0.0`, `±inf -> NaN` without imputation), and cast to `float32` while quantifying per-column precision loss (`max_abs`, `mean_abs`, `max_rel`, underflow count).
- **Authoritative publication contract:** CSVs are streamed per file in bounded chunks (`chunksize`) using `pyarrow.parquet.ParquetWriter` into a temporary staging bundle (`.enids_clean_staging_*`), moved as one directory into a versioned run directory (`data/processed/runs/<run_id>/`), and linked/copied into top-level `data/processed/{features,metadata,manifests}` and `reports/tables/cleaning_summary.{json,md}` under backup-rollback protection. **`CURRENT_RUN.json` and the validated versioned run directory (`runs/<run_id>/` with `_SUCCESS.json` and matching `cleaning_manifest.json` SHA-256) are authoritative.** Top-level `features/`, `metadata/`, and `manifests/` directories are **convenience materializations** and must never independently be treated as a committed dataset during publication.
- **Rollback & completion validation:** Completion markers (`runs/<run_id>/_SUCCESS.json`, `manifests/_SUCCESS.json`, and `CURRENT_RUN.json`) are written atomically via temp-file `os.replace` strictly **last**. Any failure during staging or publication rolls back top-level outputs and reports to the previous valid run, deletes the incomplete run directory, and cleans temporary/backup directories. `validate_completed_cleaning_output` verifies `CURRENT_RUN.json`, both `_SUCCESS.json` markers, manifest SHA-256 checksums, and Parquet row counts in both the authoritative `runs/<run_id>/` bundle and top-level materializations before accepting a run.
- **Actual memory measurement:** `psutil` samples process Resident Set Size (RSS) at a documented interval and per-chunk checkpoints, logging host available RAM before runs. Target thresholds remain engineering targets verified by measurement, not guarantees.

## 9. Split Limitations (Context for Milestone 2)
- While a stratified 80:20 train/test split is required for baseline comparability, random row-level stratification on flow datasets can split temporally adjacent flows from the same attack burst across train and test. This limitation will be documented alongside Milestone 2/3 results.
