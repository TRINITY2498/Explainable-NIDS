# Raw Dataset Placement (`data/raw/`)

Place the **canonical CICIDS2017 `MachineLearningCVE`** CSV files manually in this directory before running Milestone 1B/1C data tools.

## Rules
1. **No automatic downloads:** This repository does not fetch datasets from the internet.
2. **Single canonical release:** Use only the `MachineLearningCVE` CSV release here. Do **not** mix `TrafficLabelling` CSVs into this folder without separate provenance validation.
3. **No full PCAPs:** Do not place raw CICIDS2017 PCAP archives (~50 GB) here during Phase A.
4. **Gitignored:** All `.csv` and `.pcap` files in this folder are excluded from Git by `.gitignore`.
