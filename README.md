# Explainable-NIDS: ML-Based Network Intrusion Detection with Explainable AI

A research-driven Network Intrusion Detection System (NIDS) centered on the **CICIDS2017** dataset, leakage-safe preprocessing, multi-model benchmarking (Random Forest, XGBoost, MLP), **TreeSHAP** and **LIME** explainability, SHAP additivity verification, explanation stability, and SHAP–LIME agreement using Jaccard similarity.

> **Project Independence:** `Explainable-NIDS` is strictly independent from *SentinelSOC*. It does not include incident management, alert triage, case management, security orchestration, automated incident response, or LLM-based report generation.

## Workspace & Target Environment

- **Verified Workspace Path:** `E:\Explainable NIDS`
- **OS / Python:** Windows 11, Python 3.12
- **Hardware Context:** 8 GB physical RAM (requires chunked/per-file CSV processing, `float32` storage, bounded samples, limited worker threads, and measured `psutil` RSS tracking)

## Repository Layout (Milestone 1A)

- `configs/` — Dataset paths and explicit 15-class / 9-family label mappings
- `docs/` — Architecture, label taxonomy, and preprocessing decision records
- `data/raw/` — Manually placed canonical CICIDS2017 CSVs (gitignored)
- `data/processed/` — Cleaned `float32` Parquet outputs (gitignored; generated in M1C)
- `src/explainable_nids/` — Modular research package
- `tests/` — Automated unit and data-integrity tests

## Setup (Milestone 1)

```powershell
cd "E:\Explainable NIDS"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
pytest
```

## CLI Commands

- **Available (Milestone 1B):** `python -m explainable_nids.cli audit` — Chunked raw CSV audit (schema, duplicates, conflicting labels, `±inf`/`NaN`, label mapping, and `psutil` RSS report)
- **Available (Milestone 1C):** `python -m explainable_nids.cli clean` — Streaming `float32` Parquet export (`data/processed/{features,metadata,manifests}` and `reports/tables/cleaning_summary.{json,md}`) without imputation, deduplication, or constant-feature removal

## Current Status

- **Milestone 1A (Complete):** Repository scaffolding, Git hygiene, configuration, documentation, minimal package initialization, and configuration tests.
- **Milestone 1B (Complete):** Per-file/chunked data audit utilities, raw header inspection, two-concept duplicate verification, `psutil` RSS monitoring, and `audit` CLI.
- **Milestone 1C (Active):** Streaming data cleaning, identifier metadata separation, `float32` Parquet export with overflow/precision checks, atomic staging, and `clean` CLI.
