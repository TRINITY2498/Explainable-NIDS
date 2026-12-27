"""Tests for Milestone M3 model training, capped sampling, evaluation, serialization, and failure rollback."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from explainable_nids.cli import main as cli_main
from explainable_nids.config import load_label_mapping_config
from explainable_nids.data.audit import run_dataset_audit
from explainable_nids.data.clean import run_dataset_cleaning
from explainable_nids.models import trainer as trainer_module
from explainable_nids.models.evaluation import evaluate_predictions
from explainable_nids.models.sampling import load_capped_split_dataset
from explainable_nids.models.trainer import (
    evaluate_saved_model,
    load_trained_model_artifact,
    run_model_experiment,
    run_multi_model_benchmark,
    train_and_evaluate_in_memory,
    validate_completed_model_output,
)
from explainable_nids.preprocessing.pipeline import FORBIDDEN_INPUT_COLUMNS
from explainable_nids.preprocessing.split import run_stratified_split


def _build_synthetic_m2_workspace(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Create a separable synthetic M1C + M2A workspace with rare class preservation."""
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    splits_dir = tmp_path / "splits"
    audit_dir = tmp_path / "audit_reports"
    raw_dir.mkdir()

    header = (
        "Flow ID,Source IP,Destination IP,Timestamp,"
        " Fwd Header Length ,Flow Duration,Flow Bytes/s, Fwd Header Length ,Constant Zero,Label"
    )
    rng = np.random.RandomState(7)
    rows = [header]
    # 60 BENIGN, 40 DoS Hulk, 25 DDoS, 5 Heartbleed (rare!)
    for i in range(60):
        dur = 100.0 + rng.uniform(0, 10)
        rate = 10.0 + rng.uniform(0, 2)
        rows.append(f"b_{i},10.0.0.1,10.0.0.2,2017-07-03 09:00:00,40,{dur:.2f},{rate:.2f},40,0,BENIGN")
    for i in range(40):
        dur = 900.0 + rng.uniform(0, 15)
        rate = 500.0 + rng.uniform(0, 5)
        rows.append(f"h_{i},10.0.0.3,10.0.0.4,2017-07-03 09:01:00,60,{dur:.2f},{rate:.2f},60,0,DoS Hulk")
    for i in range(25):
        dur = 2500.0 + rng.uniform(0, 20)
        rate = 1500.0 + rng.uniform(0, 10)
        rows.append(f"d_{i},10.0.0.5,10.0.0.6,2017-07-03 09:02:00,20,{dur:.2f},{rate:.2f},20,0,DDoS")
    for i in range(5):
        dur = 5000.0 + i
        rate = 4000.0 + i
        rows.append(f"r_{i},10.0.0.7,10.0.0.8,2017-07-03 09:03:00,80,{dur:.2f},{rate:.2f},80,0,Heartbleed")

    (raw_dir / "synthetic.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")

    mapping_cfg = load_label_mapping_config()
    run_dataset_audit(
        raw_dir=raw_dir,
        mapping_cfg=mapping_cfg,
        output_dir=audit_dir,
        chunk_size=30,
        min_available_ram_mb=1.0,
    )
    run_dataset_cleaning(
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        reports_tables_dir=audit_dir,
        mapping_cfg=mapping_cfg,
        audit_report_path=audit_dir / "data_audit_report.json",
        chunk_size=30,
        min_available_ram_mb=1.0,
    )
    for target_col in ("label_9", "label_15"):
        run_stratified_split(
            processed_dir=processed_dir,
            splits_root_dir=splits_dir,
            mapping_cfg=mapping_cfg,
            target_column=target_col,
            random_state=42,
            chunk_size=30,
            min_available_ram_mb=1.0,
        )
    return processed_dir, splits_dir, audit_dir


def test_evaluation_metrics_far_and_ovr_fpr_exact_math() -> None:
    """Verify Accuracy, Macro/Weighted F1, Benign FAR, and OVR FPR on an exact confusion matrix."""
    # Labels: ["Benign", "DoS", "DDoS"]
    # True Benign (5): 4 predicted Benign, 1 predicted DoS -> Benign FAR = 1/5 = 0.2
    # True DoS    (4): 3 predicted DoS,    1 predicted Benign
    # True DDoS   (3): 3 predicted DDoS
    y_true = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2])
    y_pred = np.array([0, 0, 0, 0, 1, 1, 1, 1, 0, 2, 2, 2])
    report = evaluate_predictions(
        y_true=y_true,
        y_pred=y_pred,
        label_names=["Benign", "DoS", "DDoS"],
        target_column="label_9",
        sampling_mode="full_split",
        methodology_note="exact-math-test",
    )

    assert report.total_test_samples == 12
    assert report.accuracy == pytest.approx(10 / 12, rel=1e-5)
    assert report.benign_false_alarms == 1
    assert report.benign_support == 5
    assert report.benign_far == pytest.approx(0.2, rel=1e-6)
    # OVR FPR for Benign: FP=1 (DoS predicted as Benign), TN=6 (3 DoS->DoS + 3 DDoS->DDoS) -> 1/7
    assert report.per_class["Benign"]["one_vs_rest_fpr"] == pytest.approx(1 / 7, rel=1e-5)
    # OVR FPR for DoS: FP=1 (Benign->DoS), TN=7 (4 Benign->Benign + 3 DDoS->DDoS) -> 1/8
    assert report.per_class["DoS"]["one_vs_rest_fpr"] == pytest.approx(0.125, rel=1e-6)
    assert report.per_class["DDoS"]["one_vs_rest_fpr"] == 0.0
    assert report.per_class["DDoS"]["f1"] == 1.0


@pytest.mark.parametrize("forbidden_col", sorted(FORBIDDEN_INPUT_COLUMNS))
def test_training_rejects_forbidden_input_columns(forbidden_col: str) -> None:
    """Target, metadata, and lineage columns must never enter model training inputs."""
    X_tr = pd.DataFrame({"Flow Duration": [1.0, 2.0, 3.0, 4.0], forbidden_col: [0, 0, 1, 1]})
    X_te = pd.DataFrame({"Flow Duration": [1.5, 3.5], forbidden_col: [0, 1]})
    with pytest.raises(ValueError, match="Leakage error"):
        train_and_evaluate_in_memory(
            X_train=X_tr,
            y_train=np.array([0, 0, 1, 1]),
            X_test=X_te,
            y_test=np.array([0, 1]),
            feature_columns=["Flow Duration"],
            label_names=["BENIGN", "DDoS"],
            target_column="label_15",
            model_key="rf",
        )


def test_capped_sampling_preserves_rare_classes_and_caps_large_classes(tmp_path: Path) -> None:
    """Class-aware capped sampling respects per-class limits while preserving 100% of rare classes."""
    processed_dir, splits_dir, _ = _build_synthetic_m2_workspace(tmp_path)
    mapping_cfg = load_label_mapping_config()

    ds_a = load_capped_split_dataset(
        processed_dir=processed_dir,
        split_task_dir=splits_dir / "label_15",
        mapping_cfg=mapping_cfg,
        target_column="label_15",
        train_cap_per_class=20,
        test_cap_per_class=5,
        random_state=42,
        chunk_size=15,
    )
    ds_b = load_capped_split_dataset(
        processed_dir=processed_dir,
        split_task_dir=splits_dir / "label_15",
        mapping_cfg=mapping_cfg,
        target_column="label_15",
        train_cap_per_class=20,
        test_cap_per_class=5,
        random_state=42,
        chunk_size=15,
    )

    assert ds_a.sampling_mode == "class_capped_subset"
    assert ds_a.lineage_overlap_count == 0
    assert list(ds_a.X_train.columns) == list(ds_a.feature_columns)
    assert set(ds_a.X_train.columns).isdisjoint(FORBIDDEN_INPUT_COLUMNS)

    # Large classes capped cleanly at 20 train / 5 test
    assert ds_a.class_distributions["BENIGN"]["sampled_train_rows"] == 20
    assert ds_a.class_distributions["BENIGN"]["sampled_test_rows"] == 5
    # Rare class Heartbleed (5 rows total -> 4 train, 1 test) preserved uncapped
    assert ds_a.class_distributions["Heartbleed"]["full_train_rows"] == 4
    assert ds_a.class_distributions["Heartbleed"]["sampled_train_rows"] == 4
    assert ds_a.class_distributions["Heartbleed"]["sampled_test_rows"] == 1

    # Sampling is deterministic across runs
    pd.testing.assert_frame_equal(ds_a.X_train, ds_b.X_train)
    assert np.array_equal(ds_a.y_train, ds_b.y_train)


def test_train_serialize_evaluate_reproducibility_for_rf_xgb_mlp(tmp_path: Path) -> None:
    """All three models (RF, XGBoost, MLP) train cleanly, reproduce identically, and reload checksum-verified."""
    processed_dir, splits_dir, _ = _build_synthetic_m2_workspace(tmp_path)
    models_dir_1 = tmp_path / "models_1"
    models_dir_2 = tmp_path / "models_2"
    reports_dir = tmp_path / "model_reports"

    rc = cli_main(
        [
            "train",
            "--processed-dir",
            str(processed_dir),
            "--splits-dir",
            str(splits_dir),
            "--models-dir",
            str(models_dir_1),
            "--output-dir",
            str(reports_dir),
            "--target-column",
            "label_9",
            "--models",
            "all",
            "--train-cap-per-class",
            "20",
            "--test-cap-per-class",
            "5",
            "--random-state",
            "42",
            "--n-jobs",
            "1",
            "--chunk-size",
            "20",
            "--min-available-ram-mb",
            "1.0",
        ]
    )
    assert rc == 0
    assert (reports_dir / "model_comparison_label_9.json").is_file()
    assert (reports_dir / "model_comparison_label_9.md").is_file()

    for model_key in ("rf", "xgboost", "mlp"):
        task_model_dir = models_dir_1 / "label_9" / model_key
        validate_completed_model_output(task_model_dir)
        assert (task_model_dir / "confusion_matrix.csv").is_file()
        assert (task_model_dir / "summary.md").is_file()
        loaded = load_trained_model_artifact(task_model_dir)
        assert "Constant Zero" in loaded["metadata"]["removed_zero_variance_features"]

    # CLI evaluate command verifies stored confusion matrix & predictions match
    assert (
        cli_main(
            [
                "evaluate",
                "--processed-dir",
                str(processed_dir),
                "--splits-dir",
                str(splits_dir),
                "--models-dir",
                str(models_dir_1),
                "--target-column",
                "label_9",
                "--models",
                "all",
                "--chunk-size",
                "20",
                "--min-available-ram-mb",
                "1.0",
            ]
        )
        == 0
    )

    # Repeated deterministic training produces identical evaluation matrices
    mapping_cfg = load_label_mapping_config()
    run_multi_model_benchmark(
        processed_dir=processed_dir,
        split_task_dir=splits_dir / "label_9",
        models_root_dir=models_dir_2,
        mapping_cfg=mapping_cfg,
        target_column="label_9",
        model_keys=("rf", "xgboost", "mlp"),
        train_cap_per_class=20,
        test_cap_per_class=5,
        random_state=42,
        n_jobs=1,
        chunk_size=20,
        min_available_ram_mb=1.0,
    )
    for model_key in ("rf", "xgboost", "mlp"):
        e1 = json.loads((models_dir_1 / "label_9" / model_key / "evaluation.json").read_text(encoding="utf-8"))
        e2 = json.loads((models_dir_2 / "label_9" / model_key / "evaluation.json").read_text(encoding="utf-8"))
        assert e1["confusion_matrix"] == e2["confusion_matrix"]
        assert e1["macro_f1"] == e2["macro_f1"]


def test_model_publication_failure_rollback_and_tamper_detection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Simulated crash preserves prior valid model run; artifact tampering is rejected."""
    processed_dir, splits_dir, _ = _build_synthetic_m2_workspace(tmp_path)
    mapping_cfg = load_label_mapping_config()
    models_dir = tmp_path / "models"

    first = run_model_experiment(
        processed_dir=processed_dir,
        split_task_dir=splits_dir / "label_15",
        models_root_dir=models_dir,
        mapping_cfg=mapping_cfg,
        target_column="label_15",
        model_key="rf",
        train_cap_per_class=25,
        test_cap_per_class=5,
        random_state=42,
        n_jobs=1,
        rf_n_estimators=10,
        min_available_ram_mb=1.0,
    )
    model_task_dir = models_dir / "label_15" / "rf"

    def _boom(*args, **kwargs):
        raise OSError("Simulated crash during model marker publication")

    monkeypatch.setattr(trainer_module, "_write_model_completion_markers", _boom)

    with pytest.raises(OSError, match="Simulated crash"):
        run_model_experiment(
            processed_dir=processed_dir,
            split_task_dir=splits_dir / "label_15",
            models_root_dir=models_dir,
            mapping_cfg=mapping_cfg,
            target_column="label_15",
            model_key="rf",
            train_cap_per_class=15,
            test_cap_per_class=5,
            random_state=99,
            n_jobs=1,
            rf_n_estimators=10,
            min_available_ram_mb=1.0,
        )

    # Prior run remains untouched and valid
    leftover = [p for p in model_task_dir.iterdir() if p.name.startswith((".staging_", ".backup_"))]
    assert leftover == []
    assert [p.name for p in (model_task_dir / "runs").iterdir()] == [first["metadata"]["model_run_id"]]
    validate_completed_model_output(model_task_dir)

    # Tampering evaluation.json triggers SHA-256 rejection
    eval_path = model_task_dir / "evaluation.json"
    tampered = json.loads(eval_path.read_text(encoding="utf-8"))
    tampered["accuracy"] = 0.999999
    eval_path.write_text(json.dumps(tampered, indent=2), encoding="utf-8")
    with pytest.raises(RuntimeError, match="SHA-256 checksum mismatch"):
        validate_completed_model_output(model_task_dir)
