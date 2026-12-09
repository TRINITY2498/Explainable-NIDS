# Model Comparison Summary (`label_15`)

- **Dataset Run ID:** `run_1a7f44031798`
- **Split Run ID:** `split_e6bb165ed962`
- **Sampling Mode:** `class_capped_subset`
- **Train Cap / Test Cap per Class:** `2000` / `500`
- **Sampled Train / Test Rows:** `21356` / `5337`

> **Methodology Note:** Class-capped subset experiment (NOT a full-dataset benchmark): sampled up to 2000 train rows/class and 500 test rows/class deterministically (seed=42) from verified 80:20 split split_e6bb165ed962, preserving 100% of rare-class rows.

| Model | Model Run ID | Accuracy | Macro F1 | Weighted F1 | Benign FAR | Fit Time (s) | Peak RSS (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Random Forest | `model_rf_f9973ef711` | 0.969084 | 0.889733 | 0.967695 | 0.014000 | 2.073 | 470.84 |
| XGBoost (hist) | `model_xgboost_a5c092177e` | 0.969646 | 0.923010 | 0.968570 | 0.010000 | 5.459 | 463.73 |
| Multi-Layer Perceptron (MLP) | `model_mlp_3f78dd52ba` | 0.955218 | 0.824862 | 0.945104 | 0.076000 | 5.117 | 444.96 |
