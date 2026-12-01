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

## 4. Duplicate Rows
- **Rule:** Audit exact duplicate rows and detect conflicting-label records (identical feature vectors assigned different labels).
- **Reporting granularity:** Explicitly distinguish and report duplicate counts:
  1. Within individual processing chunks (if chunked)
  2. Across each complete CSV file
  3. Across all files in the canonical release
- **No silent deletion:** Do not drop duplicates in Milestone 1 unless an explicit, documented policy is approved after inspecting M1B audit results.

## 5. Constant / Zero-Variance Features
- **Rule:** Identify zero-variance columns during Milestone 1 audit for diagnostic reporting only.
- **Leakage prevention:** Do **not** remove constant features using full-dataset statistics in Milestone 1. Final constant-feature removal must be decided strictly from the training split in Milestone 2.

## 6. Suspicious Negative Values
- **Rule:** Audit and report negative values in features expected to be non-negative (e.g., `Flow Duration`, packet/byte counts, IATs, header lengths) as data-quality anomalies.
- **No automatic row deletion:** Do not delete rows due to negative values without a documented, feature-specific justification.

## 7. Identifier Metadata vs. Model Features
- Non-predictive identifiers (if present in a release, e.g., `Flow ID`, `Source IP`, `Destination IP`, `Source Port` if treated carefully, `Timestamp`) must **never** be fed as model training features, as they leak capture-day/host identity.
- If present in raw files, preserve them separately as audit metadata rather than silently discarding provenance.

## 8. Memory Efficiency & `psutil` RSS Monitoring
- **Storage format:** Downcast verified numeric features to `float32` when writing cleaned Parquet outputs in M1C (never before checking `±inf` overflow/precision impacts).
- **Execution style:** Process CSVs per file and in bounded chunks (`chunksize`) with limited concurrency.
- **Actual memory measurement:** Use `psutil` to sample process Resident Set Size (RSS) at a documented sampling interval (e.g., per chunk / fixed timer) and log available host RAM prior to starting full runs. Target thresholds (e.g., keeping processing well under 8 GB total host RAM) are engineering targets verified by measurement, not guarantees.

## 9. Split Limitations (Context for Milestone 2)
- While a stratified 80:20 train/test split is required for baseline comparability, random row-level stratification on flow datasets can split temporally adjacent flows from the same attack burst across train and test. This limitation will be documented alongside Milestone 2/3 results.
