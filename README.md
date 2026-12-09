# Explainable-NIDS: ML-Based Network Intrusion Detection with Explainable AI

A research-driven offline Network Intrusion Detection System (NIDS) centered on the **CICIDS2017** (`MachineLearningCVE`) dataset, leakage-safe data auditing and preprocessing, multi-model benchmarking (**Random Forest**, **XGBoost**, **MLP**), **TreeSHAP** and **LIME** explainability, explanation stability, SHAP–LIME Jaccard agreement, and a dedicated **Research & XAI Inspection Dashboard**.

> **Project Independence & Frozen Scope:** `Explainable-NIDS` is strictly independent from *SentinelSOC*. It excludes IoT/ESP32/Raspberry Pi/MQTT/edge monitoring, LLMs, PostgreSQL, SOC alert triage, case management, automated incident response, and real-time packet detection.

## Frozen Final Scope

1. CICIDS2017 (`MachineLearningCVE`) data preparation, audit, and streaming `float32` Parquet cleaning
2. Random Forest (planned M3)
3. XGBoost (planned M3)
4. MLP (planned M3)
5. SHAP global and local explanations (planned M4)
6. LIME cross-check (planned M4)
7. Explanation stability (planned M4)
8. SHAP–LIME Jaccard agreement (planned M4)
9. Research & XAI Inspection Dashboard (`dashboard/` — frontend visual prototype complete)

## Workspace & Target Environment

- **Verified Workspace Path:** `E:\Explainable NIDS`
- **OS / Python / Node:** Windows 11, Python 3.12.0, Node.js v22.15.0 / npm 10.9.2
- **Hardware Context:** 8 GB physical RAM (requires chunked CSV streaming, `float32` Parquet storage, bounded memory footprints, and measured `psutil` RSS tracking)

## Repository Layout

- `configs/` — Dataset paths and explicit 15-class / 9-family label mappings (`observed_raw_aliases` verified)
- `docs/` — Architecture, label taxonomy, preprocessing decisions, and [final_project_report.md](docs/final_project_report.md)
- `data/raw/` — Manually placed canonical CICIDS2017 CSVs (gitignored)
- `data/processed/` — Cleaned `float32` Parquet outputs and `CURRENT_RUN.json` (gitignored)
- `reports/tables/` — Reproducible audit and cleaning summary manifests (JSON & Markdown)
- `src/explainable_nids/` — Modular research Python package (M1A–M1C complete)
- `tests/` — Automated unit and data-integrity tests (`29` tests passing)
- `dashboard/` — Standalone React + Vite + TypeScript Research & XAI Inspection Dashboard prototype

## Setup & Commands (Windows PowerShell)

```powershell
cd "E:\Explainable NIDS"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
.\.venv\Scripts\pytest.exe
```

### CLI Commands (M1B & M1C Implemented)

- **Dataset Audit:** `.\.venv\Scripts\python.exe -m explainable_nids.cli audit --chunk-size 5000 --sampling-interval 0.25 --min-available-ram-mb 256`
- **Dataset Cleaning:** `.\.venv\Scripts\python.exe -m explainable_nids.cli clean --audit-report "E:\Explainable NIDS\reports\tables\data_audit_report.json" --chunk-size 5000 --sampling-interval 0.25 --min-available-ram-mb 1024`

### Dashboard Prototype (`dashboard/`)

```powershell
cd "E:\Explainable NIDS\dashboard"
npm install
npm run dev
```

## Current Implementation Status

- **Implemented & Verified (M1A–M1C):** Scaffolding, configuration, chunked raw-vs-feature duplicate & quality audit (`2,830,743` rows, `0` unmapped, `603.06 MiB` peak RSS), and streaming `float32` Parquet cleaner (`run_1a7f44031798`, `125.36 MiB` peak RSS, `29` passing pytest tests).
- **Implemented Visual Prototype:** Standalone dark-themed Research & XAI Inspection Dashboard (`dashboard/`, not yet connected to backend API/manifests).
- **Planned / Incomplete (M2–M4):** Stratified 80:20 train/test split & train-only preprocessing (`M2`), RF/XGBoost/MLP training & FAR/F1 evaluation (`M3`), and TreeSHAP/LIME/stability/Jaccard verification (`M4`).
