# System Architecture & Project Scope

## 1. Identity & Strict Independence from SentinelSOC

**Explainable-NIDS** (`E:\Explainable NIDS`) is a research-driven ML Network Intrusion Detection System focused on **CICIDS2017**, leakage-safe preprocessing, model benchmarking (Random Forest, XGBoost, MLP), **TreeSHAP**, **LIME**, SHAP additivity checks, explanation stability, and SHAP–LIME agreement (Jaccard similarity).

It is strictly independent from **SentinelSOC**:
- **No SOC platform features:** No incident management, alert triage queues, case management, threat-intel aggregation, security orchestration, or automated incident response.
- **No LLM / Ollama integration:** Excluded from project scope.
- **No PostgreSQL in core pipeline:** Core research runs strictly on local files (Parquet/JSON/CSV); SQLite may be considered only if an optional downstream extension explicitly needs persistent prediction logging.
- **UI naming:** Any optional visualization frontend built after Phase A must be scoped strictly as a **Research & XAI Inspection Dashboard**.

## 2. Layered Architecture

### Phase A: Core Offline Research Pipeline (Essential)
1. **Data Audit & Cleaning (`src/explainable_nids/data/`)**
   - Single canonical CICIDS2017 CSV release (`MachineLearningCVE`) with provenance tracking.
   - Per-file/chunked processing and `psutil` RSS memory measurement for 8 GB Windows 11 compatibility.
   - Explicit accounting for `±inf -> NaN`, duplicates, zero-variance observations, negative-value anomalies, duplicate `Fwd Header Length` verification, and identifier metadata separation.
   - `float32` Parquet export without statistical imputation or full-dataset feature removal.
2. **Leakage-Safe Splitting & Preprocessing (`src/explainable_nids/preprocessing/`)**
   - Deterministic stratified 80:20 train/test split (documenting session/temporal burst limitations).
   - Imputation, scaling, and constant-feature removal fitted **strictly on training data**.
   - Exported `feature_schema.json` contract.
3. **Model Training & Evaluation (`src/explainable_nids/models/`, `evaluation/`)**
   - Random Forest, XGBoost, and MLP evaluated on both 15-class and 9-family formulations.
   - Metrics: Accuracy, Macro F1, Weighted F1, per-class F1, confusion matrices, and validated False Alarm Rate (FAR).
4. **Explainable AI & Faithfulness Suite (`src/explainable_nids/xai/`)**
   - TreeSHAP (global & local) for tree models + separately justified method for MLP.
   - SHAP additivity verification in the matching model output space.
   - LIME tabular local cross-check, SHAP–LIME Jaccard@k agreement, and perturbation/seed stability.

### Phase B: Optional Experimental Extensions (Post-Core Only)
- **FastAPI Inference & XAI Service (`api/`)** enforcing `feature_schema.json`.
- **Research & XAI Inspection Dashboard (`dashboard/`)** in React (non-SOC).
- **Isolated Lab IoT/Edge Testbed (`edge/`):** ESP32 MQTT traffic generation, Raspberry Pi/Linux edge inference benchmarking, live flow schema parity testing, and concept drift monitoring—confined strictly to authorized isolated lab networks.

## 3. Milestone Roadmap

- **Milestone 1 (Staged: M1A, M1B, M1C):** Scaffolding & configs (M1A) -> Data audit & `psutil` RSS profiling (M1B) -> Deterministic cleaning & `float32` Parquet export (M1C).
- **Milestone 2:** Leakage-safe stratified 80:20 split & train-only preprocessing pipeline.
- **Milestone 3:** RF, XGBoost, and MLP training, tuning (train-CV only), and FAR/F1 evaluation.
- **Milestone 4:** TreeSHAP, additivity checks, LIME, Jaccard agreement, and stability analysis.
- **Milestones 5–7 (Optional):** FastAPI service, Research & XAI Inspection Dashboard, and isolated lab edge/IoT/drift extensions.
