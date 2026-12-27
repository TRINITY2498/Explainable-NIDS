"""Tests for Milestone M2A deterministic stratified dataset splitting and atomic publication."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from explainable_nids.cli import main as cli_main
from explainable_nids.config import load_label_mapping_config
from explainable_nids.data.audit import run_dataset_audit
from explainable_nids.data.clean import run_dataset_cleaning
from explainable_nids.preprocessing import split as split_module
from explainable_nids.preprocessing.split import run_stratified_split, validate_completed_split_output


def _build_synthetic_cleaned_dataset(tmp_path: Path) -> tuple[Path, Path, int]:
    """Create a multi-file, multi-class cleaned M1C Parquet dataset including a rare class."""
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    audit_reports = tmp_path / "audit_reports"
    raw_dir.mkdir()

    header = (
        "Flow ID,Source IP,Destination IP,Timestamp,"
        " Fwd Header Length ,Flow Duration,Flow Bytes/s, Fwd Header Length ,Constant Zero,Label"
    )

    # Day 1: 60 rows across BENIGN, DoS Hulk, Web Attack - XSS, Heartbleed (rare: 5 total across files)
    day1_rows = [header]
    for i in range(30):
        day1_rows.append(f"f1_{i},10.0.0.1,10.0.0.2,2017-07-03 09:00:{i:02d},40,{100 + i},{1.5 + i},40,0,BENIGN")
    for i in range(20):
        day1_rows.append(f"f2_{i},10.0.0.3,10.0.0.4,2017-07-03 09:01:{i:02d},60,{200 + i},Infinity,60,0,DoS Hulk")
    for i in range(7):
        day1_rows.append(
            f"f3_{i},10.0.0.5,10.0.0.6,2017-07-03 09:02:{i:02d},32,{300 + i},NaN,32,0,Web Attack \ufffd XSS"
        )
    for i in range(3):
        day1_rows.append(f"f4_{i},10.0.0.7,10.0.0.8,2017-07-03 09:03:{i:02d},24,{400 + i},,24,0,Heartbleed")
    (raw_dir / "day1.csv").write_text("\n".join(day1_rows) + "\n", encoding="utf-8")

    # Day 2: 40 rows across BENIGN, DDoS, SSH-Patator, Heartbleed (remaining 2 -> total 5 Heartbleed)
    day2_rows = [header]
    for i in range(20):
        day2_rows.append(f"g1_{i},10.0.1.1,10.0.1.2,2017-07-04 10:00:{i:02d},44,{500 + i},{2.5 + i},44,0,BENIGN")
    for i in range(13):
        day2_rows.append(f"g2_{i},10.0.1.3,10.0.1.4,2017-07-04 10:01:{i:02d},52,{600 + i},{3.5 + i},52,0,DDoS")
    for i in range(5):
        day2_rows.append(f"g3_{i},10.0.1.5,10.0.1.6,2017-07-04 10:02:{i:02d},28,{700 + i},{4.5 + i},28,0,SSH-Patator")
    for i in range(2):
        day2_rows.append(f"g4_{i},10.0.1.7,10.0.1.8,2017-07-04 10:03:{i:02d},20,{800 + i},{5.5 + i},20,0,Heartbleed")
    (raw_dir / "day2.csv").write_text("\n".join(day2_rows) + "\n", encoding="utf-8")

    mapping_cfg = load_label_mapping_config()
    run_dataset_audit(
        raw_dir=raw_dir,
        mapping_cfg=mapping_cfg,
        output_dir=audit_reports,
        chunk_size=15,
        min_available_ram_mb=1.0,
    )
    run_dataset_cleaning(
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        reports_tables_dir=audit_reports,
        mapping_cfg=mapping_cfg,
        audit_report_path=audit_reports / "data_audit_report.json",
        chunk_size=15,
        min_available_ram_mb=1.0,
    )
    return processed_dir, audit_reports, 100


def test_split_reproducibility_stratification_and_disjoint_lineage(tmp_path: Path) -> None:
    """Covers M2C 1-4:
    deterministic reproducibility, stratification & rare-class preservation,
    80:20 split counts, and train/test lineage disjointness across both label_15 and label_9.
    """
    processed_dir, _, total_rows = _build_synthetic_cleaned_dataset(tmp_path)
    mapping_cfg = load_label_mapping_config()
    splits_dir_a = tmp_path / "splits_a"
    splits_dir_b = tmp_path / "splits_b"
    reports_a = tmp_path / "reports_a"
    reports_b = tmp_path / "reports_b"

    for target_col in ("label_15", "label_9"):
        m1 = run_stratified_split(
            processed_dir=processed_dir,
            splits_root_dir=splits_dir_a,
            mapping_cfg=mapping_cfg,
            target_column=target_col,
            test_size=0.20,
            random_state=42,
            chunk_size=17,
            reports_tables_dir=reports_a,
            min_available_ram_mb=1.0,
        )
        m2 = run_stratified_split(
            processed_dir=processed_dir,
            splits_root_dir=splits_dir_b,
            mapping_cfg=mapping_cfg,
            target_column=target_col,
            test_size=0.20,
            random_state=42,
            chunk_size=17,
            reports_tables_dir=reports_b,
            min_available_ram_mb=1.0,
        )

        # Exact 80:20 split totals and zero overlap
        assert m1["row_counts"]["total_rows"] == total_rows
        assert m1["row_counts"]["train_rows"] == 80
        assert m1["row_counts"]["test_rows"] == 20
        assert m1["row_counts"]["lineage_overlap_count"] == 0

        # Deterministic outputs (identical parquet SHA-256 and class distributions)
        assert m1["outputs"]["train_indices"]["sha256"] == m2["outputs"]["train_indices"]["sha256"]
        assert m1["outputs"]["test_indices"]["sha256"] == m2["outputs"]["test_indices"]["sha256"]
        assert m1["class_distribution"] == m2["class_distribution"]

        # Rare class Heartbleed (5 rows) preserved in both splits: 4 train, 1 test
        assert "Heartbleed" in m1["rare_classes"]
        hb = m1["class_distribution"]["Heartbleed"]
        assert hb["total"] == 5
        assert hb["train"] == 4
        assert hb["test"] == 1

        # Cross-validated against cleaning output
        validated = validate_completed_split_output(splits_dir_a / target_col, processed_dir=processed_dir)
        assert validated["split_run_id"] == m1["split_run_id"]

    # Different random seed produces different split membership checksums
    m_seed_99 = run_stratified_split(
        processed_dir=processed_dir,
        splits_root_dir=tmp_path / "splits_seed99",
        mapping_cfg=mapping_cfg,
        target_column="label_15",
        random_state=99,
        chunk_size=17,
        min_available_ram_mb=1.0,
    )
    m_seed_42 = validate_completed_split_output(splits_dir_a / "label_15")
    assert m_seed_99["outputs"]["train_indices"]["sha256"] != m_seed_42["outputs"]["train_indices"]["sha256"]


def test_split_manifest_checksum_tamper_detection(tmp_path: Path) -> None:
    """Covers M2C 9: checksum and manifest validation catches corruption."""
    processed_dir, _, _ = _build_synthetic_cleaned_dataset(tmp_path)
    mapping_cfg = load_label_mapping_config()
    splits_dir = tmp_path / "splits"

    manifest = run_stratified_split(
        processed_dir=processed_dir,
        splits_root_dir=splits_dir,
        mapping_cfg=mapping_cfg,
        target_column="label_15",
        chunk_size=20,
        min_available_ram_mb=1.0,
    )
    task_dir = splits_dir / "label_15"
    validate_completed_split_output(task_dir, processed_dir=processed_dir)

    # Tamper with split_manifest.json in versioned run dir -> checksum mismatch against CURRENT_SPLIT.json
    run_manifest_path = task_dir / "runs" / manifest["split_run_id"] / "manifests" / "split_manifest.json"
    tampered = json.loads(run_manifest_path.read_text(encoding="utf-8"))
    tampered["row_counts"]["train_rows"] = 999999
    run_manifest_path.write_text(json.dumps(tampered, indent=2), encoding="utf-8")

    with pytest.raises(RuntimeError, match="checksum mismatch"):
        validate_completed_split_output(task_dir, processed_dir=processed_dir)


def test_split_failure_recovery_preserves_previous_valid_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Covers M2C 10: simulated failure during final publication preserves prior valid split."""
    processed_dir, _, _ = _build_synthetic_cleaned_dataset(tmp_path)
    mapping_cfg = load_label_mapping_config()
    splits_dir = tmp_path / "splits"

    first_manifest = run_stratified_split(
        processed_dir=processed_dir,
        splits_root_dir=splits_dir,
        mapping_cfg=mapping_cfg,
        target_column="label_9",
        random_state=42,
        chunk_size=25,
        min_available_ram_mb=1.0,
    )
    task_dir = splits_dir / "label_9"

    def _boom(*args, **kwargs):
        raise OSError("Simulated crash during split completion marker write")

    monkeypatch.setattr(split_module, "_write_split_completion_markers", _boom)

    with pytest.raises(OSError, match="Simulated crash"):
        run_stratified_split(
            processed_dir=processed_dir,
            splits_root_dir=splits_dir,
            mapping_cfg=mapping_cfg,
            target_column="label_9",
            random_state=77,
            chunk_size=25,
            min_available_ram_mb=1.0,
        )

    # Prior run must remain valid, intact, and clean of orphan staging directories
    leftover_staging = [p for p in task_dir.iterdir() if p.name.startswith(".staging_") or p.name.startswith(".backup_")]
    assert leftover_staging == []
    assert [p.name for p in (task_dir / "runs").iterdir()] == [first_manifest["split_run_id"]]
    revalidated = validate_completed_split_output(task_dir, processed_dir=processed_dir)
    assert revalidated["split_run_id"] == first_manifest["split_run_id"]


def test_split_cli_commands_end_to_end(tmp_path: Path) -> None:
    """Covers M2D CLI commands: split, validate-split, validate-preprocessing (--fit-train-split)."""
    processed_dir, _, _ = _build_synthetic_cleaned_dataset(tmp_path)
    splits_dir = tmp_path / "splits"
    reports_dir = tmp_path / "split_reports"

    rc = cli_main(
        [
            "split",
            "--processed-dir",
            str(processed_dir),
            "--splits-dir",
            str(splits_dir),
            "--output-dir",
            str(reports_dir),
            "--target-column",
            "both",
            "--chunk-size",
            "20",
            "--min-available-ram-mb",
            "1.0",
        ]
    )
    assert rc == 0
    assert (reports_dir / "split_label_15_summary.json").is_file()
    assert (reports_dir / "split_label_9_summary.json").is_file()

    assert (
        cli_main(
            [
                "validate-split",
                "--processed-dir",
                str(processed_dir),
                "--splits-dir",
                str(splits_dir),
                "--target-column",
                "both",
            ]
        )
        == 0
    )

    assert (
        cli_main(
            [
                "validate-preprocessing",
                "--processed-dir",
                str(processed_dir),
                "--splits-dir",
                str(splits_dir),
                "--target-column",
                "label_15",
                "--fit-train-split",
                "--chunk-size",
                "20",
                "--min-available-ram-mb",
                "1.0",
            ]
        )
        == 0
    )

    # Spot-check generated Parquet table schema
    train_tbl = pq.read_table(splits_dir / "label_15" / "train_indices.parquet")
    assert train_tbl.column_names == ["source_file_id", "source_row_number", "label_15", "split"]
    assert train_tbl.num_rows == 80
