"""Tests for Milestone M2B leakage-safe preprocessing pipelines and CV isolation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from explainable_nids.preprocessing.pipeline import (
    FORBIDDEN_INPUT_COLUMNS,
    build_mlp_preprocessing_pipeline,
    build_preprocessing_pipeline,
    build_tree_preprocessing_pipeline,
    describe_preprocessing_pipeline,
    extract_validated_feature_columns,
    get_imputer_compatibility_info,
    get_removed_zero_variance_features,
    get_selected_feature_names,
    iter_cv_preprocessed_folds,
    validate_feature_frame,
)


@pytest.mark.parametrize("forbidden_col", sorted(FORBIDDEN_INPUT_COLUMNS))
def test_no_target_or_metadata_leakage_into_features(forbidden_col: str) -> None:
    """Covers M2C 5: target, metadata, and lineage columns must never enter model features."""
    bad_manifest = {
        "schema": {
            "model_feature_columns": ["Flow Duration", forbidden_col],
            "target_columns": ["label_15", "label_9"],
            "metadata_columns": ["source_filename", "raw_label"],
            "lineage_columns": ["source_file_id", "source_row_number"],
        }
    }
    with pytest.raises(ValueError, match="Forbidden"):
        extract_validated_feature_columns(bad_manifest)

    df = pd.DataFrame({"Flow Duration": [1.0, 2.0], forbidden_col: [0, 1]})
    with pytest.raises(ValueError, match="Leakage error"):
        validate_feature_frame(df, ["Flow Duration"])


def test_imputer_fit_strictly_on_training_data() -> None:
    """Covers M2C 6: median imputer is fitted only on train rows, ignoring test distribution."""
    X_train = pd.DataFrame(
        {
            "feat_a": [1.0, 2.0, 3.0, np.nan, 4.0],  # median = 2.5
            "feat_b": [10.0, 20.0, 30.0, 40.0, 50.0],
        },
        dtype=np.float32,
    )
    X_test = pd.DataFrame(
        {
            "feat_a": [np.nan, 999999.0, 888888.0],
            "feat_b": [5.0, 6.0, 7.0],
        },
        dtype=np.float32,
    )

    tree_pipe = build_tree_preprocessing_pipeline()
    tree_pipe.fit(X_train)
    X_test_transformed = tree_pipe.transform(X_test)

    # NaN in test row 0 must receive train median (2.5), never global/test values
    assert X_test_transformed[0, 0] == pytest.approx(2.5)
    assert X_test_transformed[1, 0] == pytest.approx(999999.0)


def test_scaler_fit_strictly_on_training_data() -> None:
    """Covers M2C 7: StandardScaler uses only training mean/std, keeping test distribution un-leaked."""
    X_train = pd.DataFrame(
        {
            "f1": [0.0, 2.0, 4.0, 6.0],  # mean = 3.0, pop std = sqrt(5)
            "f2": [10.0, 10.0, 20.0, 20.0],  # mean = 15.0, pop std = 5.0
        },
        dtype=np.float32,
    )
    X_test = pd.DataFrame(
        {
            "f1": [1003.0, 1003.0],  # shifted by +1000 relative to train mean
            "f2": [15.0, 25.0],
        },
        dtype=np.float32,
    )

    mlp_pipe = build_mlp_preprocessing_pipeline()
    X_tr_out = mlp_pipe.fit_transform(X_train)
    X_te_out = mlp_pipe.transform(X_test)

    assert np.allclose(X_tr_out.mean(axis=0), 0.0, atol=1e-6)
    expected_test_f1 = (1003.0 - 3.0) / np.sqrt(5.0)
    assert X_te_out[0, 0] == pytest.approx(expected_test_f1, rel=1e-5)
    assert X_te_out[0, 1] == pytest.approx(0.0, abs=1e-6)
    assert X_te_out[1, 1] == pytest.approx(2.0, rel=1e-5)


def test_constant_feature_selector_fit_only_on_train_and_preserves_all_nan_alignment() -> None:
    """Covers M2C 8 + keep_empty_features:
    - Feature constant in train (even if non-constant in test) is dropped.
    - Feature varying in train (even if constant in test) is retained.
    - All-NaN feature in train survives imputer via keep_empty_features=True and is cleanly
      removed as zero-variance rather than corrupting subsequent column indices.
    """
    features = ["train_const_test_var", "train_var_test_const", "train_all_nan", "normal_feat"]
    X_train = pd.DataFrame(
        {
            "train_const_test_var": [7.0, 7.0, 7.0, 7.0],
            "train_var_test_const": [1.0, 2.0, 3.0, 4.0],
            "train_all_nan": [np.nan, np.nan, np.nan, np.nan],
            "normal_feat": [10.0, 20.0, 30.0, 40.0],
        },
        dtype=np.float32,
    )
    X_test = pd.DataFrame(
        {
            "train_const_test_var": [7.0, 999.0],
            "train_var_test_const": [5.0, 5.0],
            "train_all_nan": [42.0, 43.0],
            "normal_feat": [15.0, 25.0],
        },
        dtype=np.float32,
    )

    compat = get_imputer_compatibility_info()
    assert compat["keep_empty_features_requested"] is True

    pipe = build_tree_preprocessing_pipeline()
    pipe.fit(X_train)
    removed = get_removed_zero_variance_features(pipe, features)
    selected = get_selected_feature_names(pipe, features)

    assert "train_const_test_var" in removed
    assert "train_var_test_const" in selected
    assert "normal_feat" in selected
    if compat["keep_empty_features_supported"]:
        # All-NaN column kept as constant 0/fill by imputer, then dropped by VarianceThreshold
        assert "train_all_nan" in removed
        assert selected == ["train_var_test_const", "normal_feat"]

    transformed_test = pipe.transform(X_test)
    assert transformed_test.shape == (2, len(selected))
    assert np.allclose(transformed_test[:, 0], [5.0, 5.0])
    assert np.allclose(transformed_test[:, 1], [15.0, 25.0])


def test_cross_validation_fits_preprocessing_independently_per_fold() -> None:
    """Every fold imputer, variance selector, and scaler must fit solely on its training fold."""
    feature_cols = ["f_skew", "f_fold_const", "f_scale"]
    # Rows arranged so fold training sets differ in whether f_fold_const is constant
    X_train = pd.DataFrame(
        {
            "f_skew": [1.0, 1.0, 100.0, 100.0, 50.0, 50.0],
            "f_fold_const": [5.0, 5.0, 5.0, 5.0, 5.0, 99.0],
            "f_scale": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
        },
        dtype=np.float32,
    )
    y_train = np.array(["BENIGN", "BENIGN", "BENIGN", "DDoS", "DDoS", "DDoS"])

    folds = list(
        iter_cv_preprocessed_folds(
            X_train=X_train,
            y_train=y_train,
            model_family="mlp",
            expected_feature_columns=feature_cols,
            n_splits=3,
            random_state=42,
        )
    )
    assert len(folds) == 3

    fold_pipelines = [item[1] for item in folds]
    # Distinct pipeline instances per fold
    assert len({id(p) for p in fold_pipelines}) == 3

    # Each fold scaler mean_ corresponds only to that fold's training subset
    fold_means = [tuple(np.round(p.named_steps["scaler"].mean_, 6)) for p in fold_pipelines]
    assert len(set(fold_means)) == 3

    # In the fold where row index 5 (value 99.0) is in validation, f_fold_const is dropped ONLY for that fold
    selected_sets = [tuple(get_selected_feature_names(p, feature_cols)) for p in fold_pipelines]
    assert ("f_skew", "f_scale") in selected_sets
    assert ("f_skew", "f_fold_const", "f_scale") in selected_sets

    desc = describe_preprocessing_pipeline(build_preprocessing_pipeline("mlp"))
    assert [s["name"] for s in desc["steps"]] == ["imputer", "variance_selector", "scaler"]
