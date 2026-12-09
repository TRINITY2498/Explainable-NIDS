# Model Comparison Summary (`label_9`)

- **Dataset Run ID:** `run_1a7f44031798`
- **Split Run ID:** `split_5d7b23b8726f`
- **Sampling Mode:** `class_capped_subset`
- **Train Cap / Test Cap per Class:** `2000` / `500`
- **Sampled Train / Test Rows:** `13355` / `3338`

> **Methodology Note:** Class-capped subset experiment (NOT a full-dataset benchmark): sampled up to 2000 train rows/class and 500 test rows/class deterministically (seed=42) from verified 80:20 split split_5d7b23b8726f, preserving 100% of rare-class rows.

| Model | Model Run ID | Accuracy | Macro F1 | Weighted F1 | Benign FAR | Fit Time (s) | Peak RSS (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Random Forest | `model_rf_c1cc7ea09b` | 0.995506 | 0.978172 | 0.995455 | 0.016000 | 1.122 | 432.05 |
| XGBoost (hist) | `model_xgboost_7c17ed0f40` | 0.997603 | 0.989726 | 0.997592 | 0.006000 | 2.586 | 440.09 |
| Multi-Layer Perceptron (MLP) | `model_mlp_8f41e6f666` | 0.970342 | 0.921694 | 0.970135 | 0.072000 | 3.294 | 432.13 |
