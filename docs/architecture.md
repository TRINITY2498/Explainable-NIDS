# System Architecture & Project Scope

## 1. Identity & Strict Independence from SentinelSOC

**Explainable-NIDS** (`E:\Explainable NIDS`) is a research-driven ML Network Intrusion Detection System focused on **CICIDS2017**, leakage-safe preprocessing, model benchmarking (Random Forest, XGBoost, MLP), **TreeSHAP**, **LIME**, SHAP additivity checks, explanation stability, and SHAP–LIME agreement (Jaccard similarity).

It is strictly independent from **SentinelSOC**:
- **No SOC platform features:** No incident management, alert triage queues, case management, threat-intel aggregation, security orchestration, or automated incident response.
- **No LLM / Ollama integration:** Permanently excluded from project scope.
- **No PostgreSQL:** Excluded from project scope; core research runs strictly on local files (Parquet/JSON/CSV).
- **No IoT / Edge scope:** IoT integration, ESP32, Raspberry Pi, MQTT, and edge device monitoring are permanently excluded from project scope.
- **UI naming:** The standalone React frontend (`dashboard/`) is scoped strictly as a **Research & XAI Inspection Dashboard**.

## 2. Frozen Project Scope & Layered Architecture

1. **Data Audit & Cleaning (`src/explainable_nids/data/`)**
   - Single canonical CICIDS2017 CSV release (`MachineLearningCVE`) with provenance tracking.
   - Per-file/chunked processing and `psutil` RSS memory measurement for 8 GB Windows 11 compatibility.
   - Explicit accounting for `±inf -> NaN`, two-concept duplicate detection, zero-variance observations, negative-value anomalies, duplicate `Fwd Header Length` verification, and identifier metadata separation.
   - `float32` Parquet export without statistical imputation or full-dataset feature removal.
2. **Leakage-Safe Splitting & Preprocessing (`src/explainable_nids/preprocessing/` — M2A Real Splits Validated; M2B Implemented & Synthetically Tested)**
   - Deterministic stratified 80:20 baseline train/test splits (`split.py`) stored as lineage-keyed Parquet (`train_indices.parquet` / `test_indices.parquet`) under versioned `artifacts/splits/<target_column>/runs/<split_run_id>/` with `CURRENT_SPLIT.json` + `_SUCCESS.json` completion markers and JSON/Markdown summaries in `reports/tables/`. Zero `(source_file_id, source_row_number)` overlap establishes row-level separation only, not duplicate-feature-group separation.
   - Imputation, variance selection, and scaling (`pipeline.py`) restricted strictly to the 77 `model_feature_columns` (explicitly rejecting `label_15`, `label_9`, `raw_label`, `source_filename`, `source_file_id`, `source_row_number`) and fitted **strictly on training data** (or inside each CV training fold via `iter_cv_preprocessed_folds`). Full-scale pipeline fitting on the `2,264,594` real training rows has not yet been executed (host RAM available during verification: `864.88 MiB`).
3. **Model Training & Evaluation (`src/explainable_nids/models/` — M3 Implemented; Executed on Class-Capped Subsets)**
   - Reusable RF, XGBoost (`hist`), and MLP training pipelines, deterministic class-aware capped sampling (`2,000` train / `500` test max per class; rare classes preserved 100%), exact Benign FAR & one-vs-rest FPR evaluation, and SHA-256 checksummed artifact publication under `artifacts/models/`. Full-dataset training remains pending higher-RAM execution.
4. **Explainable AI & Faithfulness Suite (`src/explainable_nids/xai/` — M4 Implemented; Executed on Bounded 5-Instance Test Samples)**
   - `TreeExplainer` for RF/XGBoost (with additivity checks in probability/log-odds space) + `PermutationExplainer` for MLP (marking TreeSHAP additivity `unavailable`).
   - `LimeTabularExplainer` (training background only), `Jaccard@5`/`@10`, multi-seed LIME stability, and bounded perturbation stability published under `artifacts/xai/` and `reports/tables/xai_quality_summary.{json,md}`.
5. **Research & XAI Inspection Dashboard (`dashboard/` — Visual Prototype Only)**
   - Standalone React + Vite + TypeScript frontend visualizing pipeline status, dataset quality, model benchmarks, SHAP/LIME attributions, and explanation quality (**not connected** to a backend or real experiment manifests).

## 3. Milestone Roadmap

- **Milestone 1 (Complete: M1A, M1B, M1C):** Scaffolding & configs (M1A) -> Chunked audit & `psutil` RSS profiling (M1B) -> Streaming cleaning & `float32` Parquet export (M1C).
- **Dashboard Prototype (Complete):** Visual Research & XAI Inspection Dashboard in `dashboard/`.
- **Milestone 2 (M2A Validated; M2B Synthetically Tested; Full-Scale Real Fit Pending):**
  - M2A deterministic real-data 15-class and 9-family baseline stratified splits implemented and validated (`0` row-lineage overlap; duplicate-group leakage and group-aware/duplicate-ablation sensitivity analysis remain pending).
  - M2B leakage-safe `scikit-learn` tree & MLP pipelines and CLI subcommands implemented and tested on synthetic fixtures (plus schema contract verification on `run_1a7f44031798`). Full-scale preprocessing fitting on `2,264,594` real training rows is not yet executed (`864.88 MiB` available RAM during verification).
- **Milestone 3 (Implemented & Executed on Class-Capped Subsets; Full-Dataset Training Pending):** RF, XGBoost, and MLP training + evaluation on `2,000`/`500` per-class capped subsets (`label_9` and `label_15`), including SHA-256 artifact manifests (`ConvergenceWarning` noted for MLP at `max_iter=50`).
- **Milestone 4 (Implemented & Executed on Bounded 5-Instance Samples):** TreeSHAP + PermutationExplainer + LIME + additivity + multi-seed/perturbation stability + Jaccard@5/@10 across all 6 saved models (`reports/tables/xai_quality_summary.{json,md}`). Full-dataset XAI and backend dashboard wiring remain pending.
