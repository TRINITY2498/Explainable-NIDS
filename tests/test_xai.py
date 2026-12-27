"""Tests for Milestone M4 SHAP, LIME, additivity, Jaccard agreement, stability, and checksums."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from explainable_nids.config import load_label_mapping_config
from explainable_nids.data.audit import run_dataset_audit
from explainable_nids.data.clean import run_dataset_cleaning
from explainable_nids.models.trainer import run_multi_model_benchmark
from explainable_nids.preprocessing.pipeline import FORBIDDEN_INPUT_COLUMNS
from explainable_nids.preprocessing.split import run_stratified_split
from explainable_nids.xai import explainer as xai_module
from explainable_nids.xai.cli import main as xai_cli_main
from explainable_nids.xai.explainer import run_model_xai_experiment, validate_completed_xai_output
from explainable_nids.xai.metrics import (
    compute_jaccard_at_k,
    compute_pairwise_top_k_jaccard,
    compute_spearman_rank_stability,
    compute_tree_shap_additivity,
    normalize_shap_values,
)


def _build_synthetic_m3_workspace(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Build synthetic cleaned data, M2 splits, and trained M3 RF/XGBoost/MLP models."""
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    splits_dir = tmp_path / "splits"
    models_dir = tmp_path / "models"
    audit_dir = tmp_path / "audit_reports"
    raw_dir.mkdir()

    # 8 numeric features + 1 constant column -> 7 retained features after VarianceThreshold
    header = (
        "Flow ID,Source IP,Destination IP,Timestamp,"
        " Fwd Header Length ,Flow Duration,Flow Bytes/s,Flow Packets/s,"
        "Packet Length Mean,Packet Length Std,Fwd IAT Mean,Constant Zero, Fwd Header Length ,Label"
    )
    rng = np.random.RandomState(11)
    rows = [header]
    specs = [
        ("BENIGN", 45, 100.0, 20.0, 5.0, 40.0, 4.0, 15.0, 40),
        ("DoS Hulk", 35, 900.0, 400.0, 80.0, 300.0, 50.0, 200.0, 60),
        ("DDoS", 30, 2200.0, 1100.0, 180.0, 800.0, 120.0, 600.0, 20),
        ("Heartbleed", 10, 4500.0, 3200.0, 350.0, 1400.0, 250.0, 1200.0, 80),
    ]
    for label, count, dur, b_s, p_s, plen, pstd, iat, hdr in specs:
        for i in range(count):
            rows.append(
                f"{label}_{i},10.0.0.1,10.0.0.2,2017-07-03 09:00:00,{hdr},"
                f"{dur + rng.uniform(0, 10):.2f},{b_s + rng.uniform(0, 8):.2f},"
                f"{p_s + rng.uniform(0, 3):.2f},{plen + rng.uniform(0, 5):.2f},"
                f"{pstd + rng.uniform(0, 2):.2f},{iat + rng.uniform(0, 4):.2f},0,{hdr},{label}"
            )

    (raw_dir / "synthetic.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")

    mapping_cfg = load_label_mapping_config()
    run_dataset_audit(
        raw_dir=raw_dir,
        mapping_cfg=mapping_cfg,
        output_dir=audit_dir,
        chunk_size=40,
        min_available_ram_mb=1.0,
    )
    run_dataset_cleaning(
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        reports_tables_dir=audit_dir,
        mapping_cfg=mapping_cfg,
        audit_report_path=audit_dir / "data_audit_report.json",
        chunk_size=40,
        min_available_ram_mb=1.0,
    )
    run_stratified_split(
        processed_dir=processed_dir,
        splits_root_dir=splits_dir,
        mapping_cfg=mapping_cfg,
        target_column="label_9",
        random_state=42,
        chunk_size=40,
        min_available_ram_mb=1.0,
    )
    run_multi_model_benchmark(
        processed_dir=processed_dir,
        split_task_dir=splits_dir / "label_9",
        models_root_dir=models_dir,
        mapping_cfg=mapping_cfg,
        target_column="label_9",
        model_keys=("rf", "xgboost", "mlp"),
        train_cap_per_class=20,
        test_cap_per_class=5,
        random_state=42,
        n_jobs=1,
        chunk_size=40,
        min_available_ram_mb=1.0,
    )
    return processed_dir, splits_dir, models_dir


def test_normalize_shap_values_variants() -> None:
    """Supports 3D multiclass, legacy list-of-arrays, and 2D binary margin outputs."""
    sv_3d = np.arange(24, dtype=np.float64).reshape(2, 4, 3)
    ev_1d = np.array([0.1, 0.2, 0.7])
    out_3d, out_ev, is_bin = normalize_shap_values(sv_3d, ev_1d, 2, 4, 3)
    assert out_3d.shape == (2, 4, 3)
    assert out_ev.shape == (2, 3)
    assert not is_bin

    legacy_list = [sv_3d[:, :, c] for c in range(3)]
    out_legacy, _, _ = normalize_shap_values(legacy_list, ev_1d, 2, 4, 3)
    assert np.allclose(out_legacy, sv_3d)

    sv_bin = np.array([[0.5, -0.2, 0.1], [-0.4, 0.3, 0.0]])
    out_bin, ev_bin, is_bin2 = normalize_shap_values(sv_bin, 0.25, 2, 3, 2)
    assert is_bin2
    assert out_bin.shape == (2, 3, 2)
    assert np.allclose(out_bin[:, :, 1], sv_bin)
    assert np.allclose(out_bin[:, :, 0], -sv_bin)
    assert np.allclose(ev_bin, [[-0.25, 0.25], [-0.25, 0.25]])


def test_additivity_jaccard_and_stability_math() -> None:
    """Verify exact additivity residual check, Top-k Jaccard math, and Spearman stability."""
    # Exact additivity
    sv = np.array([[[0.2, 0.8], [0.1, -0.1], [-0.1, 0.1]]])
    ev = np.array([[0.3, 0.0]])
    f_x = np.array([[0.5, 0.8]])
    passed = compute_tree_shap_additivity(sv, ev, f_x, [1], output_space="probability", tolerance=1e-4)
    assert passed["status"] == "passed"
    assert passed["max_abs_residual_predicted_class"] == pytest.approx(0.0, abs=1e-12)

    failed = compute_tree_shap_additivity(
        sv, ev, np.array([[0.5, 0.99]]), [1], output_space="probability", tolerance=1e-4
    )
    assert failed["status"] == "failed"
    assert failed["max_abs_residual_predicted_class"] == pytest.approx(0.19, rel=1e-6)

    # Top-2 Jaccard: SHAP top2 = {f1, f0}, LIME top2 = {f1, f2} -> intersection 1 / union 3
    features = ["f0", "f1", "f2", "f3"]
    shap_vec = [0.4, -0.9, 0.1, 0.05]
    lime_vec = [0.05, 0.8, -0.6, 0.01]
    j2 = compute_jaccard_at_k(shap_vec, lime_vec, features, k=2)
    assert j2["intersection_count"] == 1
    assert j2["union_count"] == 3
    assert j2["jaccard"] == pytest.approx(1 / 3, rel=1e-5)

    # Stability identical vs constant handling
    same = compute_pairwise_top_k_jaccard(shap_vec, shap_vec, features, k=3)
    assert same["jaccard"] == 1.0
    assert compute_spearman_rank_stability(shap_vec, shap_vec) == pytest.approx(1.0)
    assert compute_spearman_rank_stability([0.0, 0.0, 0.0], shap_vec) is None


def test_m4_end_to_end_shap_lime_quality_and_artifacts(tmp_path: Path) -> None:
    """Covers M4F end-to-end across RF, XGBoost, and MLP:
    TreeExplainer/PermutationExplainer outputs, LIME compatibility, feature-name alignment,
    additivity verified for trees & unavailable for MLP, Jaccard/stability metrics,
    and aggregate JSON/MD generation.
    """
    processed_dir, splits_dir, models_dir = _build_synthetic_m3_workspace(tmp_path)
    xai_dir = tmp_path / "xai"
    reports_dir = tmp_path / "xai_reports"

    rc = xai_cli_main(
        [
            "explain",
            "--processed-dir",
            str(processed_dir),
            "--splits-dir",
            str(splits_dir),
            "--models-dir",
            str(models_dir),
            "--xai-dir",
            str(xai_dir),
            "--output-dir",
            str(reports_dir),
            "--target-column",
            "label_9",
            "--models",
            "all",
            "--explain-instances",
            "4",
            "--background-samples",
            "30",
            "--mlp-background-samples",
            "10",
            "--lime-num-samples",
            "120",
            "--min-available-ram-mb",
            "1.0",
        ]
    )
    assert rc == 0

    assert (
        xai_cli_main(
            [
                "validate-xai",
                "--xai-dir",
                str(xai_dir),
                "--target-column",
                "label_9",
                "--models",
                "all",
            ]
        )
        == 0
    )

    agg = json.loads((reports_dir / "xai_quality_summary.json").read_text(encoding="utf-8"))
    assert agg["completed_count"] == 3
    assert agg["incomplete"] == []

    for model_key in ("rf", "xgboost", "mlp"):
        mdir = xai_dir / "label_9" / model_key
        validate_completed_xai_output(mdir)
        summary = json.loads((mdir / "xai_summary.json").read_text(encoding="utf-8"))
        assert summary["explained_instance_count"] == 4
        assert summary["retained_feature_count"] == 7
        assert "Constant Zero" not in summary["retained_feature_names"]
        assert set(summary["retained_feature_names"]).isdisjoint(FORBIDDEN_INPUT_COLUMNS)

        add = summary["additivity"]
        if model_key in ("rf", "xgboost"):
            assert add["available"] is True
            assert add["status"] == "passed"
            assert add["max_abs_residual_predicted_class"] < 1e-4
        else:
            # Must explicitly mark unsupported TreeSHAP additivity unavailable rather than faking 0
            assert add["available"] is False
            assert add["status"] == "unavailable"

        shap_local = json.loads((mdir / "shap_local_explanations.json").read_text(encoding="utf-8"))
        lime_local = json.loads((mdir / "lime_local_explanations.json").read_text(encoding="utf-8"))
        assert len(shap_local["instances"]) == 4
        assert len(lime_local["instances"]) == 4
        # Instances cover predicted classes deterministically
        assert shap_local["instances"][0]["predicted_label"] == lime_local["instances"][0]["predicted_label"]


def test_xai_publication_rollback_and_checksum_tamper_detection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Crash during XAI marker publication preserves prior valid run; tampering triggers checksum failure."""
    processed_dir, splits_dir, models_dir = _build_synthetic_m3_workspace(tmp_path)
    mapping_cfg = load_label_mapping_config()
    xai_dir = tmp_path / "xai"

    first = run_model_xai_experiment(
        processed_dir=processed_dir,
        split_task_dir=splits_dir / "label_9",
        model_task_dir=models_dir / "label_9" / "rf",
        xai_root_dir=xai_dir,
        mapping_cfg=mapping_cfg,
        explain_instances=2,
        background_samples=20,
        lime_num_samples=100,
        min_available_ram_mb=1.0,
    )
    rf_xai_dir = xai_dir / "label_9" / "rf"

    def _boom(*args, **kwargs):
        raise OSError("Simulated crash during XAI marker publication")

    monkeypatch.setattr(xai_module, "_write_xai_completion_markers", _boom)

    with pytest.raises(OSError, match="Simulated crash"):
        run_model_xai_experiment(
            processed_dir=processed_dir,
            split_task_dir=splits_dir / "label_9",
            model_task_dir=models_dir / "label_9" / "rf",
            xai_root_dir=xai_dir,
            mapping_cfg=mapping_cfg,
            explain_instances=3,
            background_samples=20,
            lime_num_samples=100,
            min_available_ram_mb=1.0,
        )

    assert [p.name for p in (rf_xai_dir / "runs").iterdir()] == [first["xai_run_id"]]
    validate_completed_xai_output(rf_xai_dir)

    tamper_path = rf_xai_dir / "jaccard_agreement.json"
    tampered = json.loads(tamper_path.read_text(encoding="utf-8"))
    tampered["mean_jaccard_at_5"] = 0.999999
    tamper_path.write_text(json.dumps(tampered, indent=2), encoding="utf-8")
    with pytest.raises(RuntimeError, match="SHA-256 checksum mismatch"):
        validate_completed_xai_output(rf_xai_dir)
