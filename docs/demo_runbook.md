# Explainable-NIDS — Final Academic Demonstration Runbook

**Workspace:** `E:\Explainable NIDS`  
**Scope:** Research-driven ML Network Intrusion Detection with Explainable AI on **CICIDS2017 (`MachineLearningCVE`)** — strictly independent from *SentinelSOC* (no SOC/incident response, LLM, PostgreSQL, or IoT/edge scope).

---

## Verified Milestone Status & Honest Limitations

- **M1A–M1C (Implemented & Full-Dataset Validated):** Canonical `MachineLearningCVE` audit (`8` CSVs, `2,830,743` rows, `0` unmapped labels, `603.06 MiB` peak RSS) and streaming `float32` Parquet export (`run_1a7f44031798`, `77` numeric model features, `0` overflows, `0` dropped/deduplicated/imputed rows, `125.36 MiB` peak RSS).
- **M2A (Implemented & Full-Dataset Validated):** Deterministic stratified 80:20 baseline splits (`seed=42`, rare classes preserved):
  - `label_15`: `split_e6bb165ed962` — `2,830,743` total (`2,264,594` train / `566,149` test), `0` row-lineage overlap (`386.55 MiB` peak RSS).
  - `label_9`: `split_5d7b23b8726f` — `2,830,743` total (`2,264,594` train / `566,149` test), `0` row-lineage overlap (`389.81 MiB` peak RSS).
- **M2B (Implemented & Synthetically Tested; Full-Scale Real Fit Pending):** `scikit-learn` tree & MLP preprocessing pipelines validated across synthetic fixtures and M1C schema contract checks (`validate-preprocessing`). **Full-scale preprocessing fitting on all `2,264,594` real training rows remains pending** (available host RAM during verification: `864.88 MiB`). **Duplicate-feature-group leakage analysis across splits also remains pending** (`overlap=0` proves row-level separation only).
- **M3 (Implemented & Class-Capped Real-Data Executed):** All 6 models (`rf`, `xgboost`, `mlp` × `label_9`, `label_15`) trained on deterministic **class-capped subsets** (`max 2,000 train / 500 test per class`, `seed=42`; rare classes `Bot`, `Web Attack`, `Infiltration`, `Sql Injection`, `Heartbleed` preserved 100%) — **NOT full-dataset benchmarks**. Both MLP runs stopped at `max_iter=50` with sklearn `ConvergenceWarning`.
- **M4 (Implemented & Bounded Real-Model Executed):** All 6 saved models explained across **`5` deterministic class-diverse test instances** per model/task (`60` training background rows for LIME with `500` perturbations; `15` background rows for MLP `PermutationExplainer`). **SHAP–LIME Jaccard agreement is relatively low** (`0.0722`–`0.2079` at `k=5`, `0.0786`–`0.2877` at `k=10`), reflecting algorithmic divergence between local tree/permutation attributions and LIME linear surrogates.
- **Dashboard (`dashboard/`):** Standalone React + Vite visual prototype (**not connected** to a backend API or real experiment artifacts).

---

## Live Demonstration Sequence (Windows PowerShell, Read-Only Validation)

> Do **not** re-run full dataset auditing, full cleaning, or model retraining during the live demo; verify existing signed manifests and synthetic `pytest` coverage instead.

### 1. Automated Unit & Data-Integrity Test Suite (`57` Tests)

```powershell
cd "E:\Explainable NIDS"
.\.venv\Scripts\pytest.exe -v
```

- **Expected Output:** `57 passed` across synthetic M1–M4 tests (plus 4 expected MLP `ConvergenceWarning` notes at `max_iter=50`).
- **Limitation:** Uses synthetic fixtures rather than all `2.83M` CICIDS2017 rows so tests run in ~14s on 8 GB RAM.

### 2. M1 Audit & Cleaning Manifest Verification (`run_1a7f44031798`)

```powershell
.\.venv\Scripts\python.exe -c "from pathlib import Path; from explainable_nids.data.clean import validate_completed_cleaning_output; m = validate_completed_cleaning_output(Path('data/processed')); print('Clean valid:', m['row_counts'])"
```

- **Expected Output:** `Clean valid: {'total_raw_rows': 2830743, 'total_cleaned_features_rows': 2830743, 'total_cleaned_metadata_rows': 2830743, ...}`. Inspect [data_audit_report.md](file:///E:/Explainable%20NIDS/reports/tables/data_audit_report.md) (`403,550` verified raw-duplicate rows / `308,381` excess, `0` collisions) and [cleaning_summary.md](file:///E:/Explainable%20NIDS/reports/tables/cleaning_summary.md) (`5,734` post-conversion `NaN`s, `0` overflows).

### 3. M2 Stratified Split & Preprocessing Contract Verification

```powershell
.\.venv\Scripts\python.exe -m explainable_nids.cli validate-split --target-column both
.\.venv\Scripts\python.exe -m explainable_nids.cli validate-preprocessing --target-column label_15
```

- **Expected Output:**
  - `Split valid (label_15): split_run_id=split_e6bb165ed962, total=2830743, train=2264594, test=566149, overlap=0.`
  - `Split valid (label_9): split_run_id=split_5d7b23b8726f, total=2830743, train=2264594, test=566149, overlap=0.`
  - `Preprocessing valid: dataset_run_id=run_1a7f44031798, features=77, keep_empty_features=True, tree_steps=['imputer', 'variance_selector'], mlp_steps=['imputer', 'variance_selector', 'scaler'], fitted_on_real_split=False, ...`
- **Limitation:** `overlap=0` confirms row-level separation only (duplicate-feature-group leakage remains pending); `fitted_on_real_split=False` reflects pending full-scale fit (`864.88 MiB` available RAM during verification).

### 4. M3 Six Saved Subset Models Evaluation Parity (`train=2,000/cls`, `test=500/cls` cap)

```powershell
.\.venv\Scripts\python.exe -m explainable_nids.cli evaluate --target-column label_9 --models all --min-available-ram-mb 256
.\.venv\Scripts\python.exe -m explainable_nids.cli evaluate --target-column label_15 --models all --min-available-ram-mb 256
```

- **Expected Results (`matches_stored=True` for all 6):**
  - **`label_9` (`13,355` train / `3,338` test):**
    - `rf` (`model_rf_c1cc7ea09b`): Acc `0.9955`, Macro F1 `0.9782`, Weighted F1 `0.9955`, Benign FAR `0.0160` (`432.05 MiB` peak RSS)
    - `xgboost` (`model_xgboost_7c17ed0f40`): Acc `0.9976`, Macro F1 `0.9897`, Weighted F1 `0.9976`, Benign FAR `0.0060` (`440.09 MiB` peak RSS)
    - `mlp` (`model_mlp_8f41e6f666`): Acc `0.9703`, Macro F1 `0.9217`, Weighted F1 `0.9701`, Benign FAR `0.0720` (`432.13 MiB` peak RSS; `ConvergenceWarning` at `50` iters)
  - **`label_15` (`21,356` train / `5,337` test):**
    - `rf` (`model_rf_f9973ef711`): Acc `0.9691`, Macro F1 `0.8897`, Weighted F1 `0.9677`, Benign FAR `0.0140` (`470.84 MiB` peak RSS)
    - `xgboost` (`model_xgboost_a5c092177e`): Acc `0.9696`, Macro F1 `0.9230`, Weighted F1 `0.9686`, Benign FAR `0.0100` (`463.73 MiB` peak RSS)
    - `mlp` (`model_mlp_3f78dd52ba`): Acc `0.9552`, Macro F1 `0.8249`, Weighted F1 `0.9451`, Benign FAR `0.0760` (`444.96 MiB` peak RSS; `ConvergenceWarning` at `50` iters)
- **Limitation:** Class-capped subsets rebalance frequent vs. attack priors relative to raw CICIDS2017 (`~80%` Benign).

### 5. M4 Six Bounded XAI Runs Validation (`5` test instances / model-task)

```powershell
.\.venv\Scripts\python.exe -m explainable_nids.xai.cli validate-xai --target-column both --models all
```

- **Expected Validated Summary ([xai_quality_summary.md](file:///E:/Explainable%20NIDS/reports/tables/xai_quality_summary.md)):**
  - `label_9 / rf` (`xai_rf_34f53c7cf4`): TreeSHAP additivity `passed (3.33e-16)`, Jaccard@5 `0.2079`, Jaccard@10 `0.2877`, LIME seed J@5 `0.3651`, SHAP pert J@5 `0.5714` (`497.43 MiB`)
  - `label_9 / xgboost` (`xai_xgboost_e735b796a4`): TreeSHAP additivity `passed (2.03e-06)` (log-odds margin), Jaccard@5 `0.2024`, Jaccard@10 `0.2583`, LIME seed J@5 `0.3929`, SHAP pert J@5 `0.6214` (`504.32 MiB`)
  - `label_9 / mlp` (`xai_mlp_be8b0cb3f4`): PermutationExplainer additivity `unavailable`, Jaccard@5 `0.1389`, Jaccard@10 `0.1650`, LIME seed J@5 `0.2302`, SHAP pert J@5 `0.5000` (`506.70 MiB`)
  - `label_15 / rf` (`xai_rf_19e48c291c`): TreeSHAP additivity `passed (4.44e-16)`, Jaccard@5 `0.1722`, Jaccard@10 `0.2599`, LIME seed J@5 `0.4246`, SHAP pert J@5 `0.6381` (`531.05 MiB`)
  - `label_15 / xgboost` (`xai_xgboost_5b90ecfad4`): TreeSHAP additivity `passed (4.06e-06)` (log-odds margin), Jaccard@5 `0.2079`, Jaccard@10 `0.1928`, LIME seed J@5 `0.5079`, SHAP pert J@5 `0.5548` (`471.97 MiB`)
  - `label_15 / mlp` (`xai_mlp_e9ecee9020`): PermutationExplainer additivity `unavailable`, Jaccard@5 `0.0722`, Jaccard@10 `0.0786`, LIME seed J@5 `0.3722`, SHAP pert J@5 `0.4246` (`470.41 MiB`)
- **Limitation:** Bounded to `5` test instances per combination; SHAP–LIME Top-k Jaccard overlap is low (`0.07`–`0.29`), showing structural divergence between tree/permutation Shapley values and local LIME surrogates.

### 6. Live Local FastAPI Backend & Connected Dashboard

Start the two processes in **two separate PowerShell terminals** (do not bind `0.0.0.0`; local loopback `127.0.0.1` only):

**PowerShell Terminal 1 — Start FastAPI Backend (`127.0.0.1:8000`):**

```powershell
cd "E:\Explainable NIDS"
.\.venv\Scripts\python.exe -m uvicorn explainable_nids.api.app:app --host 127.0.0.1 --port 8000
```

**PowerShell Terminal 2 — Start React/Vite Dashboard (`127.0.0.1:5173`):**

```powershell
cd "E:\Explainable NIDS\dashboard"
npm run dev
```

Open `http://127.0.0.1:5173` (Vite proxies `/api/*` to `http://127.0.0.1:8000`):
- Confirm the top banner reads **Local Explainable-NIDS Research Backend** with `API Connected (Offline)` and snapshot status `current`.
- Walk through all six pages (**Overview**, **Dataset Explorer**, **Model Experiments**, **XAI Explorer**, **Explanation Quality**, **Research Reports**), toggling `15-Class` / `9-Family`, switching models (`RF`, `XGBoost`, `MLP`), switching explained instances (`#1`–`#5`), and previewing Markdown/JSON reports.

#### Troubleshooting Backend & Snapshot Issues

- **`Backend Unreachable` / `/api` errors in UI:** Ensure Terminal 1 (`uvicorn explainable_nids.api.app:app --host 127.0.0.1 --port 8000`) is running before refreshing `http://127.0.0.1:5173`. Verify directly with `Invoke-RestMethod http://127.0.0.1:8000/api/health`.
- **Snapshot Warning (`outdated` / `missing`):** Run `npm run sync-snapshot` inside `E:\Explainable NIDS\dashboard` to regenerate `dashboard/src/data/verifiedSnapshot.json` from `reports/tables/` and `artifacts/`.
- **Offline Boundary:** Keep both servers on `127.0.0.1`; this is an offline read-only research API (not real-time traffic capture or SentinelSOC).
