# Explainable AI (M4) Aggregate Comparison Report

- **Generated UTC:** `2026-12-09T18:46:16.298993+00:00`
- **Scope:** `bounded_test_samples_from_class_capped_m3_models`
- **Completed Combinations:** `6` / `6`

| Task | Model | Run ID | Explained | SHAP Method | Additivity | Jaccard@5 | Jaccard@10 | LIME Seed J@5 | SHAP Pert J@5 | Peak RSS (MiB) | Time (s) |
| --- | --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `label_9` | Random Forest | `xai_rf_34f53c7cf4` | 5 | `shap.TreeExplainer` | passed (3.33e-16) | 0.207936 | 0.287675 | 0.365079 | 0.571429 | 497.43 | 1.403 |
| `label_9` | XGBoost (hist) | `xai_xgboost_e735b796a4` | 5 | `shap.TreeExplainer` | passed (2.03e-06) | 0.202381 | 0.258263 | 0.392857 | 0.621428 | 504.32 | 0.964 |
| `label_9` | Multi-Layer Perceptron (MLP) | `xai_mlp_be8b0cb3f4` | 5 | `shap.PermutationExplainer` | unavailable | 0.138889 | 0.165033 | 0.230159 | 0.5 | 506.7 | 0.627 |
| `label_15` | Random Forest | `xai_rf_19e48c291c` | 5 | `shap.TreeExplainer` | passed (4.44e-16) | 0.172222 | 0.259897 | 0.424603 | 0.638095 | 531.05 | 1.772 |
| `label_15` | XGBoost (hist) | `xai_xgboost_5b90ecfad4` | 5 | `shap.TreeExplainer` | passed (4.06e-06) | 0.207936 | 0.192811 | 0.507937 | 0.554762 | 471.97 | 1.072 |
| `label_15` | Multi-Layer Perceptron (MLP) | `xai_mlp_e9ecee9020` | 5 | `shap.PermutationExplainer` | unavailable | 0.072222 | 0.078569 | 0.372222 | 0.424603 | 470.41 | 0.614 |
