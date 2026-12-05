# Processed Dataset Artifacts (`data/processed/`)

Cleaned `float32` Parquet files and separated metadata/manifests are generated here during **Milestone 1C**.

## Publication Contract
- **Authoritative artifacts:** `CURRENT_RUN.json` and the referenced versioned directory `runs/<run_id>/` (verified via `_SUCCESS.json` and manifest SHA-256 checksums via `validate_completed_cleaning_output`).
- **Convenience materializations:** Top-level `features/`, `metadata/`, and `manifests/` mirror the active completed run and must not independently be treated as a committed dataset without validating `CURRENT_RUN.json` and `_SUCCESS.json`.

All `.parquet`, `.csv`, `.json`, and run subdirectories generated here are excluded from Git by `.gitignore` (only this `README.md` is tracked).
