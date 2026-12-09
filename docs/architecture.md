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
2. **Leakage-Safe Splitting & Preprocessing (`src/explainable_nids/preprocessing/` — Planned M2)**
   - Deterministic stratified 80:20 train/test split (documenting session/temporal burst limitations).
   - Imputation, scaling, and constant-feature removal fitted **strictly on training data**.
   - Exported `feature_schema.json` contract.
3. **Model Training & Evaluation (`src/explainable_nids/models/`, `evaluation/` — Planned M3)**
   - Random Forest, XGBoost, and MLP evaluated on both 15-class and 9-family formulations.
   - Metrics: Accuracy, Macro F1, Weighted F1, per-class F1, confusion matrices, and validated False Alarm Rate (FAR).
4. **Explainable AI & Faithfulness Suite (`src/explainable_nids/xai/` — Planned M4)**
   - TreeSHAP (global & local) for tree models + separately justified method for MLP.
   - SHAP additivity verification in the matching model output space.
   - LIME tabular local cross-check, SHAP–LIME Jaccard@k agreement, and perturbation/seed stability.
5. **Research & XAI Inspection Dashboard (`dashboard/` — Visual Prototype Complete)**
   - Standalone React + Vite + TypeScript frontend visualizing pipeline status, dataset quality, model benchmarks, SHAP/LIME attributions, and explanation quality (not connected to a backend yet).

## 3. Milestone Roadmap

- **Milestone 1 (Complete: M1A, M1B, M1C):** Scaffolding & configs (M1A) -> Chunked audit & `psutil` RSS profiling (M1B) -> Streaming cleaning & `float32` Parquet export (M1C).
- **Dashboard Prototype (Complete):** Visual Research & XAI Inspection Dashboard in `dashboard/`.
- **Milestone 2 (Planned):** Leakage-safe stratified 80:20 split & train-only preprocessing pipeline.
- **Milestone 3 (Planned):** RF, XGBoost, and MLP training, tuning (train-CV only), and FAR/F1 evaluation.
- **Milestone 4 (Planned):** TreeSHAP, additivity checks, LIME, Jaccard agreement, and stability analysis.
