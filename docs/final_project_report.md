# ML-Based Network Intrusion Detection with Explainable AI (Explainable-NIDS)

**Phase 1 Implementation & Progress Report**
**Workspace:** `E:\Explainable NIDS`
**Target Platform:** Windows 11, Python 3.12, 8 GB Physical RAM
**Project Status:** Phase 1 (Data Auditing, Cleaning & Validation) Complete; Dashboard Visual Prototype Complete; Milestones M2–M4 (Leakage-Safe Splitting, ML Training & XAI Evaluation) Planned / Incomplete

---

## 1. Abstract

Network Intrusion Detection Systems (NIDS) increasingly rely on machine learning classifiers to identify malicious flow patterns across high-volume traffic. However, benchmark datasets such as CICIDS2017 suffer from encoding anomalies, infinite/missing rate values, duplicate and conflicting-label flow records, extreme class imbalance, and severe data-leakage risks if preprocessing is applied prior to splitting. Furthermore, predictive accuracy alone does not establish whether a model relies on meaningful network-flow semantics or spurious artifacts, nor whether different post-hoc explanation methods agree.

This **Phase 1 implementation and progress report** documents **Explainable-NIDS**, a reproducible, research-driven offline NIDS foundation centered on the original **CICIDS2017 (`MachineLearningCVE`)** release (`8` CSV files, `2,830,743` flow records). Under strict memory constraints (`7,985.69 MiB` physical RAM), **Milestone 1 (M1A–M1C)** has been implemented, tested (`29` automated `pytest` tests passing), and executed on the complete real dataset as the reproducible auditing and cleaning foundation for a planned leakage-safe NIDS pipeline. Byte-level inspection resolved all `2,180` unmapped `Web Attack` records caused by literal UTF-8 `U+FFFD` (`0xEF 0xBF 0xBD`) encoding sequences, bringing unmapped labels to `0` without broad Unicode rewrites. The streaming cleaner exported all `2,830,743` records into `float32` Parquet feature tables (`77` candidate features, `0` dropped rows, `0` rows removed through deduplication; existing duplicate records were intentionally retained, `0` imputed values, `0` `float32` overflows, with single-precision rounding loss measured and documented up to `392.0` absolute / `5.960454e-08` relative) paired with separated lineage and metadata Parquet tables (`125.36 MiB` peak RSS). A standalone React + TypeScript **Research & XAI Inspection Dashboard** visual prototype has also been built. Downstream modeling (Random Forest, XGBoost, MLP) and Explainable AI evaluation (TreeSHAP, LIME, additivity verification, explanation stability, and Jaccard@k agreement) belong to **Milestones M2–M4**, which remain incomplete; therefore, a complete ML-based intrusion detector or explainability system has not yet been delivered, and no ML metrics or XAI results are reported or fabricated.

---

## 2. Introduction

Modern enterprise and institutional networks face diverse intrusion vectors—including Denial-of-Service (DoS/DDoS), credential brute-forcing, port scanning, web exploitation, botnets, and rare post-exploitation or cryptographic vulnerabilities. Classical signature-based intrusion detection may fail to detect previously unseen or sufficiently obfuscated attacks, motivating statistical and machine learning models trained on bidirectional flow summaries (packet counts, inter-arrival times, header lengths, TCP flag counts, and window sizes).

Evaluating **CICIDS2017** NIDS pipelines presents two central methodological risks highlighted in dataset auditing and explainability research:
1. **Methodological Leakage and Silent Data Corruption Risk:** Performing global scaling or imputation prior to train/test splitting, dropping duplicate columns (such as `Fwd Header Length`) without checking element-wise equivalence, silently discarding rare classes or `±inf` records, or omitting provenance checks can inflate evaluation scores and compromise scientific validity.
2. **Unverified Post-Hoc Explanations Risk:** Applying SHAP or LIME without checking output-space additivity, multi-seed repeatability, or inter-explainer consensus makes it difficult to assess whether feature attributions are trustworthy.

**Explainable-NIDS** addresses both gaps through an incremental, test-verified engineering architecture built specifically for an offline cybersecurity research workflow on resource-constrained hardware (`8 GB` RAM). This project is strictly independent from *SentinelSOC* and excludes IoT/edge telemetry, LLMs, PostgreSQL, real-time capture, and automated incident-response orchestration.

---

## 3. Problem Statement

Given the canonical `CICIDS2017_MachineLearningCVE` network flow dataset (`2,830,743` records across `8` capture files and `15` original classes with extreme class imbalance down to `11` samples for `Heartbleed`):
1. How can the full dataset be audited, verified, and converted into a memory-safe ML representation on an `8 GB` Windows 11 laptop without row loss or silent label drops, while quantifying floating-point precision loss, verifying the absence of float32 overflow, and reserving leakage-safe train/test preprocessing for M2?
2. How do tree-based ensembles (**Random Forest**, **XGBoost**) and neural networks (**MLP**) compare across both the **15-class** and **9-family** formulations using Accuracy, Macro F1, Weighted F1, and False Alarm Rate (FAR)? *(Planned M2–M3)*
3. How faithful, stable, and mutually consistent are **TreeSHAP** and **LIME** local feature attributions across attack families when verified via SHAP additivity residuals, perturbation/seed stability, and **Jaccard@k** similarity? *(Planned M4)*

---

## 4. Motivation

- **Scientific Integrity Over Inflated Benchmarks:** CICIDS2017 contains over `308,381` excess duplicate records and `698` conflicting-label feature groups (`7,020` rows). Auditing and documenting these properties openly—rather than silently deleting rows or leaking test statistics—is essential for credible final-year research.
- **Rare-Class Visibility:** On highly imbalanced flow datasets dominated by `BENIGN` traffic (`80.30%`), high overall accuracy or weighted F1 can coexist with poor minority-class detection on rare categories such as `Heartbleed` (`11` rows), `Web Attack - Sql Injection` (`21` rows), and `Infiltration` (`36` rows). Reporting Macro F1 and class-wise recall alongside Weighted F1 and Benign FAR is therefore essential to prevent majority classes from masking rare-attack misses.
- **Trustworthy Explainability:** If SHAP and LIME disagree wildly on top contributing flow features, or if LIME rankings fluctuate across random seeds, explanations cannot support security analysis. Quantifying additivity, stability, and SHAP–LIME agreement turns XAI from a qualitative screenshot into a measurable engineering criterion.

---

## 5. Objectives

1. **Data Provenance & Auditing (Completed — M1A/M1B):** Build a deterministic, chunked CSV auditor that inspects pre-pandas raw headers, verifies duplicate `Fwd Header Length` columns, separates raw-record vs. feature-vector duplicates, quantifies `±inf`/`NaN`/negative/constant-column anomalies, maps all observed raw labels without silent drops, and measures `psutil` RSS.
2. **Leakage-Safe Streaming Cleaning (Completed — M1C):** Convert verified CSVs to `float32` Parquet feature tables and separated metadata/lineage tables using streaming PyArrow writers, atomic versioned publication (`CURRENT_RUN.json` + `_SUCCESS.json`), and `float32` overflow/precision quantification—with zero imputation and zero row deletion.
3. **Leakage-Safe Splitting & Preprocessing (Planned — M2):** Implement a deterministic stratified `80:20` train/test split and fit imputation, scaling, and train-only constant-feature removal strictly on the training split.
4. **Multi-Model Benchmarking (Planned — M3):** Train and evaluate Random Forest, XGBoost, and MLP across 15-class and 9-family taxonomies using Accuracy, Macro F1, Weighted F1, and validated FAR.
5. **Explainable AI & Faithfulness Evaluation (Planned — M4):** Compute global and local TreeSHAP (plus a separately justified method for MLP), verify SHAP additivity in the matching output space, cross-check with LIME Tabular, and measure explanation stability and SHAP–LIME Jaccard@k agreement.
6. **Research Visualization Interface (Visual Prototype Complete):** Deliver a dark-themed React + TypeScript **Research & XAI Inspection Dashboard** prepared to consume verified JSON manifests and future M2–M4 outputs without fabricated results.

---

## 6. Literature Survey & Research Gap

Benchmark literature on CICIDS2017 (Sharafaldin et al., 2018) introduced flow-based intrusion traffic across multiple attack families and prompted widespread use of ensemble trees (Random Forest, XGBoost) and neural networks (MLP). Subsequent dataset troubleshooting by Engelen et al. (2021) documented substantial flow-construction, feature-extraction, and labeling flaws in the original CICIDS2017 generation pipeline. On the explainability side, Aggul (2026) evaluated four classifiers in its predictive comparison on CIC-IDS2017 while focusing its detailed local SHAP–LIME explanation analysis (agreement, repeatability across runs, and feature-replacement diagnostics) on Transformer checkpoints.

Building on these foundations, four specific engineering and methodological risks motivate the design of **Explainable-NIDS**:

1. **Preprocessing Leakage & Undocumented Cleaning Risk:** Fitting imputers, scalers, or constant-feature selectors across the full dataset before `train_test_split`, silently discarding `Infinity`/`NaN` rows (`Flow Bytes/s`, `Flow Packets/s`), or arbitrarily dropping the duplicate `Fwd Header Length` column without verifying element-wise equivalence introduces leakage or undocumented data modification.
2. **Silent Label Failures on `Web Attack` Encodings:** Raw `MachineLearningCVE` CSV exports contain `U+FFFD` (`0xEF 0xBF 0xBD`) bytes in `Web Attack` labels (`2,180` rows), which naive parsers or scripts risk misclassifying or silently dropping unless audited at byte level.
3. **Conflation of Duplicate Semantics:** Standard CSV deduplication often conflates exact raw-record duplicates with candidate model feature-vector duplicates and conflicting-label feature groups (identical flow vectors assigned different class labels across captures).
4. **Extending Local XAI Diagnostics Across RF, XGBoost, and MLP:** Building on the Transformer-focused local SHAP–LIME reliability study of Aggul (2026), **Explainable-NIDS** plans in Milestones M2–M4 to extend systematic SHAP–LIME `Jaccard@k` agreement, TreeSHAP output-space additivity checks, and multi-seed/perturbation stability across **Random Forest**, **XGBoost**, and **MLP** under strictly verified leakage-free 15-class and 9-family preprocessing.

**Explainable-NIDS** directly resolves risks 1–3 in its implemented M1 foundation and establishes explicit verification gates for objective 4 in M2–M4.

---

## 7. Proposed Architecture

The system follows a strictly decoupled modular research architecture under `E:\Explainable NIDS`:

```text
[Canonical CICIDS2017 MachineLearningCVE CSVs (data/raw/)]
        │
        ▼
[M1B: Chunked Data Auditor — IMPLEMENTED & TESTED]
  • Pre-pandas raw header & duplicate-column check
  • Two-phase 128-bit candidate hash + exact tuple duplicate verifier
  • ±inf/NaN/negative/constant-candidate audit + label audit
  • Outputs: reports/tables/data_audit_report.{json,md}
        │
        ▼
[M1C: Streaming Parquet Cleaner — IMPLEMENTED & TESTED]
  • Audit-report checksum & invariant pre-validation
  • Verified duplicate Fwd Header Length removal (pos 55 dropped, pos 34 kept)
  • ±inf -> NaN (no imputation), float32 overflow/precision tracking
  • Disjoint 4-group schema + atomic versioned run (CURRENT_RUN.json)
  • Outputs: data/processed/{features,metadata,manifests}/ & runs/<run_id>/
        │
        ▼
[M2: Leakage-Safe Splitting & Preprocessing — PLANNED]
  • Stratified 80:20 split indices (15-class & 9-family)
  • Train-only imputation, scaling (MLP), train-only constant removal
  • Export feature_schema.json
        │
        ▼
[M3: Model Benchmarking — PLANNED]
  • Random Forest │ XGBoost (hist) │ MLP (float32)
  • Metrics: Accuracy, Macro F1, Weighted F1, Benign & per-class FAR
        │
        ▼
[M4: XAI Faithfulness & Agreement Suite — PLANNED]
  • TreeSHAP (RF/XGBoost) + separately justified MLP explainer
  • Additivity residual check │ LIME cross-check │ Stability & Jaccard@k
        │
        ▼
[Research & XAI Inspection Dashboard (dashboard/) — VISUAL PROTOTYPE COMPLETE]
  • Standalone React + Vite + TypeScript UI (awaiting backend JSON binding)
```

---

## 8. Dataset Description

The project uses exclusively the original **CICIDS2017 `MachineLearningCVE`** CSV release (Sharafaldin et al., 2018; `allow_mixed_releases: false`), **not** the later improved/regenerated CICIDS2017 dataset published by Engelen et al. (2021). Retaining the original `MachineLearningCVE` release ensures direct benchmark reproducibility against widely published CICIDS2017 baselines and maintains single-release provenance without claiming it is the latest corrected release. The dataset comprises `8` per-session CSV files (approximately `843.67 MiB` / `884,645,759` bytes total on disk, `2,830,743` total flow rows, `79` raw columns per file):

| File ID | Filename | Size (Bytes) | Raw Rows | Raw Cols | Encoding |
| :---: | :--- | ---: | ---: | :---: | :--- |
| 0 | `Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv` | `77,123,859` | `225,745` | `79` | `utf-8-sig` |
| 1 | `Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv` | `76,906,168` | `286,467` | `79` | `utf-8-sig` |
| 2 | `Friday-WorkingHours-Morning.pcap_ISCX.csv` | `58,316,725` | `191,033` | `79` | `utf-8-sig` |
| 3 | `Monday-WorkingHours.pcap_ISCX.csv` | `176,927,918` | `529,918` | `79` | `utf-8-sig` |
| 4 | `Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv` | `83,102,436` | `288,602` | `79` | `utf-8-sig` |
| 5 | `Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv` | `52,023,263` | `170,366` | `79` | `utf-8-sig` |
| 6 | `Tuesday-WorkingHours.pcap_ISCX.csv` | `135,078,995` | `445,909` | `79` | `utf-8-sig` |
| 7 | `Wednesday-workingHours.pcap_ISCX.csv` | `225,166,395` | `692,703` | `79` | `utf-8-sig` |
| **Total** | **8 Canonical CSV Files** | **`884,645,759`** | **`2,830,743`** | `79` | `utf-8-sig` |

Note that `MachineLearningCVE` exports omit capture-level identifiers (`Flow ID`, `Source IP`, `Destination IP`, `Timestamp`), leaving `78` feature positions (of which `Fwd Header Length` is duplicated identically at 0-based positions `34` and `55`) and `1` `Label` column at position `78`.

---

## 9. Dataset Label Taxonomy

To evaluate both fine-grained classification and **9-family classification** without erasing ultra-rare attacks, all records preserve both `label_15` and `label_9` alongside verbatim `raw_label`:

| # | Canonical 15-Class (`label_15`) | 9-Family (`label_9`) | Verified Raw Count | Share (%) |
| :-: | :--- | :--- | ---: | ---: |
| 1 | `BENIGN` | `Benign` | `2,273,097` | `80.300%` |
| 2 | `DoS Hulk` | `DoS` | `231,073` | `8.163%` |
| 3 | `PortScan` | `PortScan` | `158,930` | `5.614%` |
| 4 | `DDoS` | `DDoS` | `128,027` | `4.523%` |
| 5 | `DoS GoldenEye` | `DoS` | `10,293` | `0.364%` |
| 6 | `FTP-Patator` | `Brute Force` | `7,938` | `0.280%` |
| 7 | `SSH-Patator` | `Brute Force` | `5,897` | `0.208%` |
| 8 | `DoS slowloris` | `DoS` | `5,796` | `0.205%` |
| 9 | `DoS Slowhttptest` | `DoS` | `5,499` | `0.194%` |
| 10 | `Bot` | `Bot` | `1,966` | `0.069%` |
| 11 | `Web Attack - Brute Force` | `Web Attack` | `1,507` | `0.053%` |
| 12 | `Web Attack - XSS` | `Web Attack` | `652` | `0.023%` |
| 13 | `Infiltration` *(Rare)* | `Infiltration` | `36` | `0.001%` |
| 14 | `Web Attack - Sql Injection` *(Rare)* | `Web Attack` | `21` | `0.001%` |
| 15 | `Heartbleed` *(Rare)* | `Heartbleed` | `11` | `<0.001%` |
| **Total** | **15 Classes** | **9 Families** | **`2,830,743`** | **`100.000%`** |

### Resolved Raw `Web Attack` Encoding Investigation
Pre-alias auditing (`reports/tables/data_audit_report.pre_alias.json`) flagged **`2,180` unmapped records** in `Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv`. Byte-level inspection confirmed the CSV literally contains UTF-8 bytes `0xEF 0xBF 0xBD` (`U+FFFD` replacement character):
- `b'Web Attack \xef\xbf\xbd Brute Force'` (`1,507` rows) → `Web Attack - Brute Force`
- `b'Web Attack \xef\xbf\xbd Sql Injection'` (`21` rows) → `Web Attack - Sql Injection`
- `b'Web Attack \xef\xbf\xbd XSS'` (`652` rows) → `Web Attack - XSS`

Only these three exact entries were added to `observed_raw_aliases` in `configs/label_mapping.yaml`, preserving `raw_label` verbatim and rejecting any unrecognized strings without broad Unicode wildcards.

---

## 10. Proposed Methodology

1. **Stage 1 — Streaming Audit & Cleaning (Implemented: M1B–M1C):** Chunked ingestion (`5,000` rows/chunk), `±inf -> NaN` normalization without imputation, `Fwd Header Length` equivalence check, `float32` bounds/precision validation, and disjoint schema Parquet export.
2. **Stage 2 — Leakage-Safe Splitting & Preprocessing (Planned: M2):** Deterministic stratified `80:20` split producing saved train/test row indices for both `15_class` and `9_family` tasks. During cross-validation inside the training split, all imputers (`SimpleImputer`), scalers (`StandardScaler`/`RobustScaler` for MLP), and constant/variance-based feature-selection transformations (`8` zero-variance candidates) must be fitted strictly within each training fold and then applied to that fold's validation data, keeping the held-out `20%` test set completely untouched until final evaluation. Exported `feature_schema.json` enforces live/test schema parity.
3. **Stage 3 — Model Benchmarking (Planned: M3):** Train **Random Forest**, **XGBoost (`tree_method="hist"`)**, and **MLP (`float32` mini-batch)** using train-fold stratified cross-validation only, evaluating once on the held-out `20%` test set using Accuracy, Macro F1, Weighted F1, per-class F1, and False Alarm Rate (FAR) evaluated as false-positive rate ($\text{FPR} = \frac{\text{FP}}{\text{FP} + \text{TN}}$)—specifically reporting the **Benign false-alarm rate** for binary Benign-versus-Attack evaluation and **per-class one-vs-rest FPR** for multiclass evaluation.
4. **Stage 4 — Explainable AI & Verification (Planned: M4):**
   - Compute global and local **TreeSHAP** explanations for RF and XGBoost, and a separately justified explainer for MLP.
   - Verify **SHAP additivity** ($\max |\phi_0 + \sum_j \phi_j(x) - f(x)| < \epsilon$) in the matching output space (margin/log-odds or probability).
   - Fit **LIME Tabular** strictly on a stratified training background sample and evaluate cross-method consensus via **Jaccard@k** ($k \in \{5, 10\}$) and multi-seed / bounded input-perturbation **stability**.

---

## 11. Implemented Data Audit Engine (`src/explainable_nids/data/audit.py`, `schema.py`, `memory.py`)

The M1B audit engine implements:
- **Pre-Pandas Header Inspection:** Uses Python's `csv.reader` prior to `pandas.read_csv` so whitespace-padded and duplicate column names (like `Fwd Header Length`) are captured with exact 0-based positions before pandas renames duplicates.
- **Two-Concept Duplicate Verification:**
  1. *Exact Raw-Record Duplicates:* Compares all `79` decoded textual CSV fields verbatim by original position before numeric parsing (`"80"`, `"80.0"`, `"80.00"`, whitespace, integers $> 2^{53}$, and `""` vs. `"NaN"` stay distinct).
  2. *Model Feature-Vector Duplicates:* Compares candidate numeric features in `float64` (`-0.0 -> +0.0`, `±inf -> NaN`), separating *matching-label* duplicates from *conflicting-label feature groups*.
  - Phase 1 emits 22-byte-per-row 128-bit candidate hash records to temporary disk files; Phase 2 re-streams candidate rows (`count >= 2`) and verifies **exact immutable value-tuple equality**, ensuring zero unverified hash-only equality claims.
- **Resource Monitoring:** `MemoryMonitor` samples `psutil.Process.memory_info().rss` at `0.25s` intervals and chunk boundaries after checking host available RAM.

---

## 12. Implemented Data Cleaning Engine (`src/explainable_nids/data/clean.py`)

The M1C streaming cleaner enforces:
- **Pre-Flight Provenance & Audit Gate:** Validates `canonical_release == "CICIDS2017_MachineLearningCVE"`, `allow_mixed_releases == False`, and checks `reports/tables/data_audit_report.json` SHA-256 checksums, `0` unmapped labels, and `0` `Fwd Header Length` discrepancies.
- **Disjoint 4-Group Column Contract:** Separates `model_feature_columns` (`77` `float32` predictive columns), `target_columns` (`label_15`, `label_9`), `metadata_columns` (`source_filename`, identifiers if present, `raw_label`), and `lineage_columns` (`source_file_id`, `source_row_number`). Lineage keys appear physically in both Parquet outputs as join keys while remaining strictly excluded from `model_feature_columns`.
- **Element-Wise Duplicate-Column Gate & Overflow Guard:** Verifies duplicate `Fwd Header Length` positions (`34` and `55`) match element-wise on every chunk before retaining position `34`; rejects any numeric parse failure or `float32` overflow (`|x| > 3.4028235e+38`).
- **Authoritative Versioned Publication:** Streams chunks via `pyarrow.parquet.ParquetWriter` into staging, moves atomically into `data/processed/runs/<run_id>/`, links/copies convenience views into `data/processed/{features,metadata,manifests}` under backup-rollback protection, and writes `_SUCCESS.json` + `CURRENT_RUN.json` strictly **last**. `validate_completed_cleaning_output` verifies markers, SHA-256 checksums, and Parquet row counts.

---

## 13. Actual CICIDS2017 Audit Results

Measured across all `8` real CSV files (`chunk_size = 5,000`, post-alias audit [data_audit_report.md](../reports/tables/data_audit_report.md)):

- **Total Audited Rows:** `2,830,743` (`0` unmapped records; pre-alias baseline preserved in `data_audit_report.pre_alias.{json,md}` with `2,180` unmapped records)
- **`Fwd Header Length` Discrepancy:** `False` (`0` mismatches between positions `34` and `55` across all `2,830,743` rows)
- **Duplicate & Conflicting-Label Findings (`0` hash collisions detected):**
  - *Scope-Overlap Rule:* `within_chunk`, `within_file_sum`, and `cross_file` are **overlapping diagnostic scopes** (e.g., `within_chunk` is a subset of `within_file_sum`, and a duplicate or conflicting feature vector appearing $\ge 2$ times inside one file and also in another file is counted in both `within_file_sum` and `cross_file`). Their group counts must **not** be summed as independent global totals; all `global` figures are computed directly over verified global equivalence classes.
  - *Candidate-Row Verification Reconciliation:* Phase 1 selected `403,550` raw-record candidate rows (`raw_candidate_rows_verified`) and `404,558` model-feature candidate rows (`feature_candidate_rows_verified`) whose 128-bit hash occurred $\ge 2$ times globally. With `0` hash collisions detected, all `403,550` raw candidates belong to the `95,169` exact raw-record duplicate groups. The `404,558` feature candidates equal the `403,550` rows in matching-label duplicate groups plus `1,008` additional rows that appeared once under a given label while sharing identical model features with differently labeled rows in the `698` conflicting-label feature groups (`7,020` total rows in conflicting groups, of which `6,012` also repeated with a matching label and `1,008` did not).
  - *Exact Raw-Record Duplicates (Global):* **`95,169` groups**, **`308,381` excess rows**, `403,550` total rows in groups (`within_chunk`: `26,870` groups / `94,027` excess; `within_file_sum`: `81,077` groups / `256,479` excess; `cross_file`: `33,563` groups / `51,902` additional excess / `139,843` rows — overlapping diagnostic scopes).
  - *Model Feature-Vector Duplicates — Matching Label (Global):* **`95,169` groups**, **`308,381` excess rows**, `403,550` total rows in groups.
  - *Conflicting-Label Feature Groups (Global):* **`698` groups** spanning **`7,020` rows** (`within_chunk`: `1` group / `2` rows; `within_file_sum`: `48` groups / `1,091` rows; `cross_file`: `664` groups / `6,566` rows — overlapping diagnostic scopes, not summed for the global `698` total). Notably, one identical feature vector appeared `3,362` times across three capture files labeled both `BENIGN` and `DoS Hulk`.
- **Missing, Infinite, Negative & Constant Observations (No Imputation / No Removal):**
  - `±inf` columns (`2`): `Flow Bytes/s`, `Flow Packets/s`
  - Original `NaN` before inf (`1`): `Flow Bytes/s`
  - Columns with negative values (`12`): `Bwd Header Length`, `Flow Bytes/s`, `Flow Duration`, `Flow IAT Max`, `Flow IAT Mean`, `Flow IAT Min`, `Flow Packets/s`, `Fwd Header Length`, `Fwd IAT Min`, `Init_Win_bytes_backward`, `Init_Win_bytes_forward`, `min_seg_size_forward`
  - Constant zero-variance candidates (`8`): `Bwd Avg Bulk Rate`, `Bwd Avg Bytes/Bulk`, `Bwd Avg Packets/Bulk`, `Bwd PSH Flags`, `Bwd URG Flags`, `Fwd Avg Bulk Rate`, `Fwd Avg Bytes/Bulk`, `Fwd Avg Packets/Bulk`
- **Measured Process Memory (`psutil`, `0.25s` sampling, `5,005` samples):** Initial RSS `79.37 MiB`, **Peak RSS `603.06 MiB`**, Final RSS `444.80 MiB` (host RAM available start/end: `1,116.78 / 1,165.40 MiB` of `7,985.69 MiB`).

---

## 14. Actual Cleaning & Parquet Validation Results

Measured on active validated run **`run_1a7f44031798`** ([cleaning_summary.md](../reports/tables/cleaning_summary.md), manifest SHA-256 `02da53fff79df76a47e9556a9996a855bc8c39e2512dce7b6cda7db9c40b3445`):

- **Row Preservation Parity:** Raw `2,830,743` = Feature Parquet `2,830,743` = Metadata Parquet `2,830,743` (`0` dropped, `0` deduplicated, `0` imputed).
- **Schema Separation:** `77` `float32` predictive features (`model_feature_columns`), `2` targets (`label_15`, `label_9`), `2` metadata columns (`source_filename`, `raw_label`), `2` lineage keys (`source_file_id`, `source_row_number`). Row-for-row lineage equality verified across all `8` feature/metadata Parquet pairs.
- **Missing & Infinity Conversions:** `1,358` original `NaN` + `4,376` `+inf` (`1,509` in `Flow Bytes/s`, `2,867` in `Flow Packets/s`) + `0` `-inf` = **`5,734` total `NaN`** preserved without imputation.
- **`float32` Overflow & Precision Quantification:**
  - Total `float32` overflows: **`0`**
  - Total `float32` underflows to zero: **`0`**
  - **Global max absolute precision loss:** **`392.0`** (observed in `Fwd Header Length` where extreme raw magnitudes around $10^{10}$ incur half-ULP `float32` rounding of `392.0`, with mean absolute loss `0.000302` and max relative loss `3.576e-08`). Other notable precision bounds: `Flow Bytes/s` (`max_abs = 64.0`, `mean_abs = 0.008438`, `max_rel = 5.952e-08`), `Total Length of Bwd Packets` & `Subflow Bwd Bytes` (`max_abs = 31.0`), `Flow Duration` (`max_abs = 4.0`, `max_rel = 5.960454e-08`).
  - **Global max relative precision loss:** **`5.960454e-08`** (consistent with IEEE-754 single-precision 24-bit mantissa precision $2^{-24} \approx 5.96 \times 10^{-8}$).
- **Measured Process Memory (`psutil`, `0.25s` sampling, `2,198` samples):** Initial RSS `80.61 MiB`, **Peak RSS `125.36 MiB`**, Final RSS `94.42 MiB` (host RAM available start/end: `1,533.34 / 1,119.45 MiB`).

---

## 15. Research & XAI Inspection Dashboard (`dashboard/`)

A dark-themed React + Vite + TypeScript frontend prototype (`dashboard/`, commit `0a30f84`) provides six navigable pages strictly scoped to NIDS and XAI inspection:
1. **Overview:** Project scope, M1A–M4 pipeline stage tracker, schema contract, and pending experiment indicators.
2. **Dataset Explorer:** Canonical 8-file inventory, `15-Class` / `9-Family` label formulation switcher, data-quality metrics, and two-concept duplicate table.
3. **Model Experiments:** Random Forest, XGBoost, and MLP architecture panels, Accuracy / Macro F1 / Weighted F1 / FAR cards, and confusion-matrix placeholder.
4. **XAI Explorer:** Model selector, global SHAP visualization frame, local waterfall inspection frame, feature contribution table, and LIME comparison panel.
5. **Explanation Quality:** SHAP additivity residual check table, `Jaccard@5` / `Jaccard@10` similarity visualization, SHAP–LIME agreement, and perturbation/seed stability panel.
6. **Research Reports:** Filterable artifact registry for audit reports, cleaning manifests, experiment tables, and figures.

> **Prototype Honesty Notice:** The dashboard is currently a **standalone frontend visual prototype** not yet connected to a backend API or local manifest loader. It renders explicit empty states (`"Not yet trained"`, `"Awaiting validated data"`, `"No experiment results available"`, `"Backend not connected"`) with zero fabricated scores or dummy detections.

---

## 16. Current Implementation Status

| Component / Milestone | Status | Verification Evidence |
| :--- | :--- | :--- |
| **M1A:** Repo scaffolding, configs, docs, label mapping + `U+FFFD` aliases | **Implemented & Tested** | `tests/test_config_and_mapping.py` passing (`pytest`) |
| **M1B:** Chunked data audit (`audit.py`, `schema.py`, `memory.py`, `cli.py`) | **Implemented & Tested** | `10` audit tests + `3` schema tests passing; real `2,830,743`-row audit complete (`0` unmapped) |
| **M1C:** Streaming `float32` Parquet cleaning (`clean.py`, `cli.py`) | **Implemented & Tested** | `11` clean tests passing; real `run_1a7f44031798` validated (`2,830,743` rows) |
| **Dashboard UI (`dashboard/`):** 6-page Research & XAI Inspection UI | **Implemented (Visual Prototype)** | `tsc -b && vite build` passing (`0` backend connection yet) |
| **M2:** Stratified `80:20` split & train-only preprocessing pipeline | **Planned / Incomplete** | Not implemented yet |
| **M3:** Random Forest, XGBoost, and MLP training & FAR/F1 evaluation | **Planned / Incomplete** | Not trained yet; no ML metrics exist |
| **M4:** TreeSHAP, MLP XAI, additivity check, LIME, stability & Jaccard | **Planned / Incomplete** | Not implemented yet; no XAI metrics exist |

---

## 17. Limitations

1. **Pending ML Training & XAI Evaluation (M2–M4):** Random Forest, XGBoost, MLP classifiers, and SHAP/LIME explainability pipelines have not been executed yet; no detection accuracy, F1, FAR, or Jaccard agreement metrics exist at this stage.
2. **Unresolved Conflicting-Label Feature Groups (`698` groups / `7,020` rows):** Auditing revealed `698` distinct feature vectors carrying multiple conflicting labels (including a `3,362`-row group labeled both `BENIGN` and `DoS Hulk`). Because `MachineLearningCVE` omits `Flow ID`, timestamps, and IPs, resolving these ground-truth collisions requires careful domain policy in M2 rather than silent deletion.
3. **High Duplicate Rate & Random-Split Leakage Risk:** Auditing identified `95,169` exact raw-record duplicate groups containing **`403,550` total rows** (approximately `14.26%` of the `2,830,743`-row dataset), of which **`308,381` are excess duplicate rows** beyond one representative per group (approximately `10.89%` of the full dataset). Under a standard row-level stratified `80:20` split, duplicate or temporally adjacent flows from the same attack burst can appear in both train and test folds, potentially inflating evaluation metrics unless explicitly ablated.
4. **Extreme Class Imbalance:** Rare classes (`Heartbleed`: `11`, `Web Attack - Sql Injection`: `21`, `Infiltration`: `36`) contain very few samples in an `80:20` split (`2`–`7` test instances), creating high variance in per-class F1.
5. **Single-Precision `float32` Rounding:** Casting to `float32` keeps peak RAM minimal (`125.36 MiB`) with `0` overflows and `<= 5.96e-08` relative error, but produces up to `392.0` absolute rounding difference on extreme `Fwd Header Length` outlier values.
6. **Offline Prototype Scope Only:** No real-time packet capture, live flow extraction, or backend dashboard API connection exists.

---

## 18. Future Scope

Within the strictly frozen offline NIDS & XAI research scope:
1. **Execute Milestone 2:** Implement deterministic stratified `80:20` splitting alongside a group/duplicate-ablation split sensitivity check, train-only `SimpleImputer`/`StandardScaler`, and train-only removal of the `8` zero-variance features.
2. **Execute Milestone 3:** Train and benchmark Random Forest, XGBoost (`hist`), and MLP (`float32` mini-batches) across both 15-class and 9-family formulations with validated Benign and per-class FAR.
3. **Execute Milestone 4:** Implement TreeSHAP (global & local) for RF/XGBoost, a separately justified explainer for MLP, automated output-space SHAP additivity verification, LIME Tabular cross-checks, perturbation/seed stability, and per-family `Jaccard@k` agreement analysis.
4. **Connect Research Dashboard:** Add a lightweight read-only artifact/FastAPI bridge so the `dashboard/` prototype visualizes actual M1–M4 manifests, confusion matrices, and SHAP/LIME outputs.

---

## 19. References

1. Sharafaldin, I., Lashkari, A. H., & Ghorbani, A. A. (2018). *Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization.* Proceedings of the 4th International Conference on Information Systems Security and Privacy (ICISSP), pp. 108–116. https://doi.org/10.5220/0006639801080116
2. Engelen, G., Rimmer, V., & Joosen, W. (2021). *Troubleshooting an Intrusion Detection Dataset: the CICIDS2017 Case Study.* IEEE Security and Privacy Workshops (SPW), pp. 7–12. https://doi.org/10.1109/SPW53761.2021.00009
3. Aggul, B. (2026). *Reliability diagnostics for post-hoc explanations in network intrusion detection: a SHAP–LIME agreement study.* Frontiers in Big Data, 9:1934235. https://doi.org/10.3389/fdata.2026.1934235
4. Lundberg, S. M., & Lee, S.-I. (2017). *A Unified Approach to Interpreting Model Predictions.* Advances in Neural Information Processing Systems (NeurIPS 30), pp. 4765–4774. (SHAP).
5. Lundberg, S. M., Erion, G., Chen, H., et al. (2020). *From local explanations to global understanding with explainable AI for trees.* Nature Machine Intelligence, 2(1), 56–67. (TreeSHAP).
6. Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). *"Why Should I Trust You?": Explaining the Predictions of Any Classifier.* Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, pp. 1135–1144. (LIME).
7. Breiman, L. (2001). *Random Forests.* Machine Learning, 45(1), 5–32.
8. Chen, T., & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System.* Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, pp. 785–794.
