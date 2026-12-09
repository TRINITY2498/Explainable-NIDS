# Stratified Split Summary — task_a_label_15 (`label_15`)

- **Split Run ID:** `split_e6bb165ed962`
- **Dataset Cleaning Run ID:** `run_1a7f44031798`
- **Cleaning Manifest SHA-256:** `02da53fff79df76a47e9556a9996a855bc8c39e2512dce7b6cda7db9c40b3445`
- **Random Seed:** `42`
- **Test Ratio:** `0.2` (80:20 stratified)
- **Total Rows:** `2830743`
- **Train Rows:** `2264594`
- **Test Rows:** `566149`
- **Lineage Overlap:** `0`
- **Observed Classes:** `15`
- **Rare Classes (< 100 rows):** `['Web Attack - Sql Injection', 'Infiltration', 'Heartbleed']`
- **Peak RSS (MiB):** `386.55`
- **Duration (sec):** `21.893`

## Per-Class Train/Test Counts

| Class | Total | Train | Test | Train Ratio | Test Ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| BENIGN | 2273097 | 1818477 | 454620 | 0.8000 | 0.2000 |
| DoS Hulk | 231073 | 184858 | 46215 | 0.8000 | 0.2000 |
| DoS GoldenEye | 10293 | 8234 | 2059 | 0.8000 | 0.2000 |
| DoS slowloris | 5796 | 4637 | 1159 | 0.8000 | 0.2000 |
| DoS Slowhttptest | 5499 | 4399 | 1100 | 0.8000 | 0.2000 |
| DDoS | 128027 | 102421 | 25606 | 0.8000 | 0.2000 |
| PortScan | 158930 | 127144 | 31786 | 0.8000 | 0.2000 |
| FTP-Patator | 7938 | 6350 | 1588 | 0.8000 | 0.2001 |
| SSH-Patator | 5897 | 4718 | 1179 | 0.8001 | 0.1999 |
| Bot | 1966 | 1573 | 393 | 0.8001 | 0.1999 |
| Web Attack - Brute Force | 1507 | 1206 | 301 | 0.8003 | 0.1997 |
| Web Attack - XSS | 652 | 522 | 130 | 0.8006 | 0.1994 |
| Web Attack - Sql Injection | 21 | 17 | 4 | 0.8095 | 0.1905 |
| Infiltration | 36 | 29 | 7 | 0.8056 | 0.1944 |
| Heartbleed | 11 | 9 | 2 | 0.8182 | 0.1818 |
