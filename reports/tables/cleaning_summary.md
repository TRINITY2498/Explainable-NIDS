# CICIDS2017 Data Cleaning & Parquet Export Summary

- **Canonical Release:** `CICIDS2017_MachineLearningCVE`
- **Files Cleaned:** 8
- **Total Raw Rows:** 2830743
- **Total Cleaned Feature Rows:** 2830743
- **Total Cleaned Metadata Rows:** 2830743
- **Rows Dropped / Deduplicated / Imputed:** 0 / 0 / 0 (all rows preserved, no imputation)
- **Model Feature Columns (`float32`):** 77
- **Separated Identifier Columns:** []

## Per-File Cleaning & Verification

| File ID | Filename | Raw Rows | Feature Rows | Metadata Rows | Dup FwdHdrLen | Dropped Pos |
| ---: | :--- | ---: | ---: | ---: | :---: | :---: |
| 0 | `Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv` | 225745 | 225745 | 225745 | Yes (verified identical) | 55 |
| 1 | `Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv` | 286467 | 286467 | 286467 | Yes (verified identical) | 55 |
| 2 | `Friday-WorkingHours-Morning.pcap_ISCX.csv` | 191033 | 191033 | 191033 | Yes (verified identical) | 55 |
| 3 | `Monday-WorkingHours.pcap_ISCX.csv` | 529918 | 529918 | 529918 | Yes (verified identical) | 55 |
| 4 | `Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv` | 288602 | 288602 | 288602 | Yes (verified identical) | 55 |
| 5 | `Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv` | 170366 | 170366 | 170366 | Yes (verified identical) | 55 |
| 6 | `Tuesday-WorkingHours.pcap_ISCX.csv` | 445909 | 445909 | 445909 | Yes (verified identical) | 55 |
| 7 | `Wednesday-workingHours.pcap_ISCX.csv` | 692703 | 692703 | 692703 | Yes (verified identical) | 55 |

## Missing & Infinity Conversion Summary (No Imputation)

- **Original `NaN` count (before `±inf` conversion):** 1358
- **`+inf` converted to `NaN`:** 4376
- **`-inf` converted to `NaN`:** 0
- **Total `NaN` after conversion:** 5734

## Float32 Conversion & Precision Summary

- **Total `float32` overflows:** 0
- **Total `float32` underflows to zero:** 0
- **Global max absolute precision loss:** 3.920000e+02
- **Global max relative precision loss:** 5.960454e-08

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
- `Web Attack - Brute Force`: 1507
- `Web Attack - Sql Injection`: 21
- `Web Attack - XSS`: 652

### 9-Family Counts

- `Benign`: 2273097
- `Bot`: 1966
- `Brute Force`: 13835
- `DDoS`: 128027
- `DoS`: 252661
- `Heartbleed`: 11
- `Infiltration`: 36
- `PortScan`: 158930
- `Web Attack`: 2180

## Measured Process Memory Usage (`psutil`)

- **Measurement Method:** psutil.Process.memory_info().rss sampled via background timer and explicit per-chunk checkpoints
- **Sampling Interval (s):** 0.25
- **Initial RSS (MiB):** 80.61
- **Peak RSS (MiB):** 125.36
- **Final RSS (MiB):** 94.42
- **Samples Collected:** 2198
- **Host Total RAM (MiB):** 7985.69
- **Host Available RAM at Start / End (MiB):** 1533.34 / 1119.45
