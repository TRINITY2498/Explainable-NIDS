# Explainable-NIDS: ML-Based Network Intrusion Detection with Explainable AI

A research-driven offline Network Intrusion Detection System (NIDS) centered on the **CICIDS2017** (`MachineLearningCVE`) dataset, leakage-safe data auditing and preprocessing, multi-model benchmarking (**Random Forest**, **XGBoost**, **MLP**), **TreeSHAP** and **LIME** explainability, explanation stability, SHAP–LIME Jaccard agreement, and a dedicated **Research & XAI Inspection Dashboard**.

> **Project Independence & Frozen Scope:** `Explainable-NIDS` is strictly independent from *SentinelSOC*. It excludes IoT/ESP32/Raspberry Pi/MQTT/edge monitoring, LLMs, PostgreSQL, SOC alert triage, case management, automated incident response, and real-time packet detection.

## Frozen Final Scope

1. CICIDS2017 (`MachineLearningCVE`) data preparation, audit, and streaming `float32` Parquet cleaning (`M1` complete)
2. Deterministic stratified 80:20 splitting (`M2A` complete) & leakage-safe preprocessing (`M2B` synthetically tested; full-scale real fit pending)
3. Random Forest, XGBoost, and MLP (`M3` implemented & executed on deterministic class-capped subsets; full-dataset training pending)
4. SHAP (`TreeExplainer` + `PermutationExplainer`), LIME cross-check, additivity checks, stability, and Jaccard agreement (`M4` implemented & executed on bounded `5`-instance test samples)
5. Research & XAI Inspection Dashboard (`dashboard/` — frontend visual prototype only, not connected to backend/real artifacts)

## Workspace & Target Environment

- **Verified Workspace Path:** `E:\Explainable NIDS`
- **OS / Python / Node:** Windows 11, Python 3.12.0, Node.js v22.15.0 / npm 10.9.2
- **Hardware Context:** 8 GB physical RAM (requires chunked CSV streaming, `float32` Parquet storage, bounded memory footprints, and measured `psutil` RSS tracking)

## Repository Layout

- `configs/` — Dataset paths and explicit 15-class / 9-family label mappings (`observed_raw_aliases` verified)
- `docs/` — Architecture, label taxonomy, preprocessing decisions, and [final_project_report.md](docs/final_project_report.md)
- `data/raw/` — Manually placed canonical CICIDS2017 CSVs (gitignored)
- `data/processed/` — Cleaned `float32` Parquet outputs and `CURRENT_RUN.json` (gitignored)
- `reports/tables/` — Reproducible audit, cleaning, split, class-capped model comparison, and bounded XAI summary manifests (JSON & Markdown)
- `src/explainable_nids/` — Modular research Python package (`M1`–`M4` implemented; real M3/M4 runs are explicitly bounded/subset-scoped)
- `tests/` — Automated unit and data-integrity tests (`57` tests passing)
- `dashboard/` — Standalone React + Vite + TypeScript Research & XAI Inspection Dashboard prototype

## Setup & Commands (Windows PowerShell)

```powershell
cd "E:\Explainable NIDS"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
.\.venv\Scripts\pytest.exe
```

### CLI Commands (M1–M4 Implemented)

- **Dataset Audit (M1B):** `.\.venv\Scripts\python.exe -m explainable_nids.cli audit --chunk-size 5000 --sampling-interval 0.25 --min-available-ram-mb 256`
- **Dataset Cleaning (M1C):** `.\.venv\Scripts\python.exe -m explainable_nids.cli clean --audit-report "E:\Explainable NIDS\reports\tables\data_audit_report.json" --chunk-size 5000 --sampling-interval 0.25 --min-available-ram-mb 1024`
- **Stratified 80:20 Split (M2A):** `.\.venv\Scripts\python.exe -m explainable_nids.cli split --target-column both --chunk-size 50000 --min-available-ram-mb 512`
- **Split Validation (M2A):** `.\.venv\Scripts\python.exe -m explainable_nids.cli validate-split --target-column both`
- **Preprocessing Contract Validation (M2B):** `.\.venv\Scripts\python.exe -m explainable_nids.cli validate-preprocessing --target-column label_15 --min-available-ram-mb 512`
- **Class-Capped Model Training (M3):** `.\.venv\Scripts\python.exe -m explainable_nids.cli train --target-column label_9 --models all --train-cap-per-class 2000 --test-cap-per-class 500`
- **Saved Model Artifact Verification (M3):** `.\.venv\Scripts\python.exe -m explainable_nids.cli evaluate --target-column label_9 --models all`
- **Bounded XAI Execution & Validation (M4):** `.\.venv\Scripts\python.exe -m explainable_nids.xai.cli explain --target-column both --models all --explain-instances 5` and `validate-xai --target-column both --models all`

### Dashboard Prototype (`dashboard/`)

```powershell
cd "E:\Explainable NIDS\dashboard"
npm install
npm run dev
```

## Current Implementation Status

- **Implemented & Full-Dataset Validated (M1A–M1C & M2A):** Auditing (`2,830,743` rows, `0` unmapped), streaming `float32` cleaning (`run_1a7f44031798`), and deterministic 80:20 baseline splits (`label_15` `split_e6bb165ed962`; `label_9` `split_5d7b23b8726f`; `2,264,594` train / `566,149` test; `0` row-lineage overlap).
- **Implemented & Synthetically Tested (M2B — Full-Scale Real Fit Pending):** Tree/MLP preprocessing pipelines validated on synthetic fixtures and `run_1a7f44031798` schema checks (`validate-preprocessing`). Full-scale preprocessing fitting on `2,264,594` training rows (`864.88 MiB` available RAM during verification) and duplicate-feature-group leakage analysis remain pending.
- **Implemented & Bounded-Subset Executed (M3 & M4 — Not Full-Dataset Benchmarks):**
  - **M3 (`train-cap=2000`, `test-cap=500`):** All 6 saved RF/XGBoost/MLP models trained and parity-verified (`13,355`/`3,338` for `label_9`; `21,356`/`5,337` for `label_15`); MLP runs reached `max_iter=50` with `ConvergenceWarning`.
  - **M4 (`5` test instances per model/task):** TreeSHAP additivity verified (`3.33e-16` to `4.06e-06`), MLP PermutationExplainer marked `unavailable` for TreeSHAP additivity, LIME cross-checks, multi-seed/perturbation stability, and low SHAP–LIME Jaccard agreement (`0.0722`–`0.2079` at `k=5`) recorded under `artifacts/xai/` and `reports/tables/xai_quality_summary.{json,md}`.
- **Implemented Visual Prototype (`dashboard/`):** Standalone dark-themed Research & XAI Inspection UI (not yet connected to backend API or real experiment manifests).
- **Full-Dataset Validation Pending:** Uncapped `2.26M`-row M2B/M3/M4 training/XAI and duplicate-group sensitivity analysis remain pending higher-memory execution (`> 8 GB` RAM or external compute). See [demo_runbook.md](docs/demo_runbook.md).
