# CICIDS2017 Dataset Audit Report

- **Canonical Release:** `CICIDS2017_MachineLearningCVE`
- **Files Audited:** 8
- **Total Rows:** 2830743
- **Chunk Size:** 5000
- **Unmapped Label Records:** 2180
- **Fwd Header Length Discrepancy Detected:** False

## File Provenance & Schema Checks

| File | Rows | Cols | Encoding | Dup FwdHdrLen | Identical | Raw Dup Groups (File) | Raw Excess (File) | Feat+Lbl Groups (File) |
| :--- | ---: | ---: | :--- | :---: | :---: | ---: | ---: | ---: |
| `Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv` | 225745 | 79 | `utf-8-sig` | Yes | Yes | 1307 | 2633 | 1307 |
| `Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv` | 286467 | 79 | `utf-8-sig` | Yes | Yes | 35351 | 72353 | 35351 |
| `Friday-WorkingHours-Morning.pcap_ISCX.csv` | 191033 | 79 | `utf-8-sig` | Yes | Yes | 3224 | 6888 | 3224 |
| `Monday-WorkingHours.pcap_ISCX.csv` | 529918 | 79 | `utf-8-sig` | Yes | Yes | 9938 | 26935 | 9938 |
| `Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv` | 288602 | 79 | `utf-8-sig` | Yes | Yes | 9414 | 35630 | 9414 |
| `Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv` | 170366 | 79 | `utf-8-sig` | Yes | Yes | 2775 | 6066 | 2775 |
| `Tuesday-WorkingHours.pcap_ISCX.csv` | 445909 | 79 | `utf-8-sig` | Yes | Yes | 8333 | 24065 | 8333 |
| `Wednesday-workingHours.pcap_ISCX.csv` | 692703 | 79 | `utf-8-sig` | Yes | Yes | 10735 | 81909 | 10735 |

## Duplicate Analysis (Two Distinct Concepts)

- **Scope Overlap Note:** within_chunk is a subset of within_file, and within_file groups overlap with cross_file groups whenever a duplicate key appears >=2 times in one file and also appears in another file. Therefore, global group and excess-row counts are computed directly over verified global equivalence classes and are NEVER obtained by summing within_chunk, within_file, or cross_file counts.
- **Hashing & Verification:** Exact value-tuple verified after 128-bit candidate bucketing (raw verified=403550, raw collisions=0; feature verified=404558, feature collisions=0)

### 1. Exact Raw-Record Duplicates (All Original Positional Columns, Identifiers & Raw Labels)

- **Within-Chunk Sum:** groups=26870, excess_rows=94027, total_rows=120897
- **Within-File Sum:** groups=81077, excess_rows=256479, total_rows=337556
- **Cross-File (Keys Spanning >=2 Files):** groups=33563, additional_excess_rows=51902, rows_in_cross_file_groups=139843
- **Global (Computed Directly):** groups=95169, excess_rows=308381, total_rows=403550

### 2A. Model Feature-Vector Duplicates — Matching Label (Excludes Identifiers; NOT Exact Raw Duplicates)

- **Within-Chunk Sum:** groups=26870, excess_rows=94027
- **Within-File Sum:** groups=81077, excess_rows=256479
- **Cross-File (Keys Spanning >=2 Files):** groups=33563, additional_excess_rows=51902, rows_in_cross_file_groups=139843
- **Global (Computed Directly):** groups=95169, excess_rows=308381, total_rows=403550

### 2B. Conflicting-Label Feature Groups (Identical Model Features, Different Labels)

- **Within-Chunk:** groups=1, rows=2
- **Within-File Sum:** groups=48, rows=1091
- **Cross-File:** groups=664, rows=6566
- **Global (Computed Directly):** groups=698, rows=7020

## Label Distribution (15-Class & 9-Family)

### Canonical 15-Class Counts

- `BENIGN`: 2273097
- `Bot`: 1966
- `DDoS`: 128027
- `DoS GoldenEye`: 10293
- `DoS Hulk`: 231073
- `DoS Slowhttptest`: 5499
- `DoS slowloris`: 5796
- `FTP-Patator`: 7938
- `Heartbleed`: 11
- `Infiltration`: 36
- `PortScan`: 158930
- `SSH-Patator`: 5897

### 9-Family Counts

- `Benign`: 2273097
- `Bot`: 1966
- `Brute Force`: 13835
- `DDoS`: 128027
- `DoS`: 252661
- `Heartbleed`: 11
- `Infiltration`: 36
- `PortScan`: 158930

### Unmapped Raw Labels (Action Required)

- `'Web Attack � Brute Force'`: 1507
- `'Web Attack � Sql Injection'`: 21
- `'Web Attack � XSS'`: 652

## Data-Quality Anomalies (Observation Only — No Imputation or Removal)

- **Columns with `±inf` values:** 2 -> ['Flow Bytes/s', 'Flow Packets/s']
- **Columns with `NaN` (before inf conversion):** 1 -> ['Flow Bytes/s']
- **Columns with suspicious negative values:** 12 -> ['Bwd Header Length', 'Flow Bytes/s', 'Flow Duration', 'Flow IAT Max', 'Flow IAT Mean', 'Flow IAT Min', 'Flow Packets/s', 'Fwd Header Length', 'Fwd IAT Min', 'Init_Win_bytes_backward', 'Init_Win_bytes_forward', 'min_seg_size_forward']
- **Constant-feature candidates (full-audit observation only):** 8 -> ['Bwd Avg Bulk Rate', 'Bwd Avg Bytes/Bulk', 'Bwd Avg Packets/Bulk', 'Bwd PSH Flags', 'Bwd URG Flags', 'Fwd Avg Bulk Rate', 'Fwd Avg Bytes/Bulk', 'Fwd Avg Packets/Bulk']

## Measured Process Memory Usage (`psutil`)

- **Measurement Method:** psutil.Process.memory_info().rss sampled via background timer and explicit per-chunk checkpoints
- **Sampling Interval (s):** 0.25
- **Initial RSS (MiB):** 79.64
- **Peak RSS (MiB):** 600.75
- **Final RSS (MiB):** 445.0
- **Samples Collected:** 4816
- **Host Total RAM (MiB):** 7985.69
- **Host Available RAM at Start / End (MiB):** 1065.57 / 1242.11
