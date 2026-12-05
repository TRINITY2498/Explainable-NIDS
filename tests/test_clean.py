"""Tests for Milestone 1C streaming data cleaning, Parquet export, and atomic publication."""

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from explainable_nids.cli import main as cli_main
from explainable_nids.config import load_label_mapping_config
from explainable_nids.data.audit import run_dataset_audit
from explainable_nids.data import clean as clean_module
from explainable_nids.data.clean import run_dataset_cleaning, validate_completed_cleaning_output


def _write_cleanable_day1(path: Path) -> None:
    # 7 rows, chunked with chunk_size=2 -> 4 chunks:
    # - Identifiers: Flow ID, Source IP, Destination IP, Timestamp
    # - Duplicate identical Fwd Header Length at pos 4 and pos 7
    # - Constant Zero column preserved (NOT removed in M1C)
    # - Duplicate identical rows (rows 0 and 1) preserved (NOT deduplicated)
    # - Missing "", "NaN", "Infinity", "-Infinity" -> all NaN, NO imputation
    # - Rare class Heartbleed preserved
    lines = [
        "Flow ID,Source IP,Destination IP,Timestamp, Fwd Header Length ,Flow Duration,Flow Bytes/s, Fwd Header Length ,Constant Zero,Label",
        "f1,10.0.0.1,10.0.0.2,2017-07-03 09:00:00,40,100,12.3456789,40,0,BENIGN",
        "f1,10.0.0.1,10.0.0.2,2017-07-03 09:00:00,40,100,12.3456789,40,0,BENIGN",
        "f2,10.0.0.3,10.0.0.4,2017-07-03 09:01:00,60,250,Infinity,60,0,DoS Hulk",
        "f3,10.0.0.5,10.0.0.6,2017-07-03 09:02:00,20,-5,-Infinity,20,0,SSH-Patator",
        "f4,10.0.0.7,10.0.0.8,2017-07-03 09:03:00,32,500,,32,0, Heartbleed ",
        "f5,10.0.0.9,10.0.0.10,2017-07-03 09:04:00,24,300,NaN,24,0,Infiltration",
        "f6,10.0.0.11,10.0.0.12,2017-07-03 09:05:00,48,400,-0.0,48,0,Web Attack - Sql Injection",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_cleanable_day2(path: Path) -> None:
    lines = [
        "Flow ID,Source IP,Destination IP,Timestamp, Fwd Header Length ,Flow Duration,Flow Bytes/s, Fwd Header Length ,Constant Zero,Label",
        "f7,10.0.1.1,10.0.1.2,2017-07-04 10:00:00,28,120,5.0,28,0,Bot",
        "f8,10.0.1.3,10.0.1.4,2017-07-04 10:01:00,36,900,1000000.125,36,0,DDoS",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_clean_end_to_end_parquet_types_alignment_and_manifest(tmp_path: Path) -> None:
    """Covers tests 1-8, 11-15:
    float32 conversion, ±inf->NaN, NaN preservation, no imputation, no row loss,
    no deduplication, rare classes, 15-class/9-family/raw labels, identical Fwd Header Length,
    identifier metadata separation, row alignment, chunk boundaries, and multi-file handling.
    """
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    reports_dir = tmp_path / "reports"
    raw_dir.mkdir()

    _write_cleanable_day1(raw_dir / "day1.csv")
    _write_cleanable_day2(raw_dir / "day2.csv")

    cfg = load_label_mapping_config()
    manifest = run_dataset_cleaning(
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        reports_tables_dir=reports_dir,
        mapping_cfg=cfg,
        chunk_size=2,
        sampling_interval_sec=0.05,
        min_available_ram_mb=0.0,
    )

    # Row counts: 7 + 2 = 9 (no rows dropped, no duplicate rows deleted)
    assert manifest["row_counts"] == {
        "total_raw_rows": 9,
        "total_cleaned_features_rows": 9,
        "total_cleaned_metadata_rows": 9,
    }
    assert manifest["configuration"]["imputation_applied"] is False
    assert manifest["configuration"]["constant_features_removed"] is False
    assert manifest["configuration"]["deduplication_applied"] is False

    # Constant feature retained, duplicate Fwd Header Length collapsed to 1 retained column
    assert manifest["schema"]["model_feature_columns"] == [
        "Fwd Header Length",
        "Flow Duration",
        "Flow Bytes/s",
        "Constant Zero",
    ]
    assert manifest["schema"]["identifier_columns"] == [
        "Flow ID",
        "Source IP",
        "Destination IP",
        "Timestamp",
    ]
    assert manifest["files"][0]["duplicate_column_decision"]["retained_position"] == 4
    assert manifest["files"][0]["duplicate_column_decision"]["dropped_duplicate_position"] == 7

    # Rare classes & 15-class / 9-family distributions
    assert manifest["labels"]["canonical_15"]["Heartbleed"] == 1
    assert manifest["labels"]["canonical_15"]["Infiltration"] == 1
    assert manifest["labels"]["canonical_15"]["Web Attack - Sql Injection"] == 1
    assert manifest["labels"]["family_9"]["Web Attack"] == 1
    assert manifest["labels"]["family_9"]["Brute Force"] == 1
    assert manifest["labels"]["family_9"]["Benign"] == 2

    # Missing & infinity stats: 1 "", 1 "NaN" -> 2 nan_before; 1 +inf; 1 -inf -> 4 total NaNs
    assert manifest["missing_and_inf_summary"] == {
        "nan_before_inf_count": 2,
        "pos_inf_converted_to_nan_count": 1,
        "neg_inf_converted_to_nan_count": 1,
        "total_nan_after_conversion_count": 4,
    }

    # Verify Parquet outputs exist in features/, metadata/, manifests/
    feat_day1_path = processed_dir / "features" / "day1.parquet"
    meta_day1_path = processed_dir / "metadata" / "day1.parquet"
    feat_day2_path = processed_dir / "features" / "day2.parquet"
    meta_day2_path = processed_dir / "metadata" / "day2.parquet"
    assert feat_day1_path.is_file()
    assert meta_day1_path.is_file()
    assert feat_day2_path.is_file()
    assert meta_day2_path.is_file()
    assert (processed_dir / "manifests" / "cleaning_manifest.json").is_file()
    assert (processed_dir / "manifests" / "cleaning_manifest.md").is_file()
    assert (reports_dir / "cleaning_summary.json").is_file()
    assert (reports_dir / "cleaning_summary.md").is_file()

    # Check Arrow schema types & float32 feature columns
    feat_schema = pq.read_schema(feat_day1_path)
    assert feat_schema.field("source_file_id").type == pa.int32()
    assert feat_schema.field("source_row_number").type == pa.int64()
    for fname in manifest["schema"]["model_feature_columns"]:
        assert feat_schema.field(fname).type == pa.float32()
    assert "Flow ID" not in feat_schema.names
    assert "Source IP" not in feat_schema.names

    feat_df1 = pq.read_table(feat_day1_path).to_pandas()
    meta_df1 = pq.read_table(meta_day1_path).to_pandas()
    assert len(feat_df1) == 7
    assert len(meta_df1) == 7
    assert feat_df1["Flow Bytes/s"].dtype == np.float32

    # Verify row-by-row lineage alignment and NaN preservation (no imputation)
    assert feat_df1["source_file_id"].tolist() == [0] * 7
    assert meta_df1["source_file_id"].tolist() == [0] * 7
    assert feat_df1["source_row_number"].tolist() == list(range(7))
    assert meta_df1["source_row_number"].tolist() == list(range(7))
    assert meta_df1["source_filename"].tolist() == ["day1.csv"] * 7
    assert meta_df1["raw_label"].iloc[4] == " Heartbleed "
    assert feat_df1["label_15"].iloc[4] == "Heartbleed"
    assert feat_df1["label_9"].iloc[4] == "Heartbleed"
    assert feat_df1["label_15"].iloc[6] == "Web Attack - Sql Injection"
    assert feat_df1["label_9"].iloc[6] == "Web Attack"

    # Rows 2 (+inf), 3 (-inf), 4 (""), 5 ("NaN") all stay NaN in float32
    assert np.isnan(feat_df1["Flow Bytes/s"].iloc[2:6]).all()
    # Constant Zero kept intact
    assert (feat_df1["Constant Zero"] == 0.0).all()

    # Day 2 lineage check
    feat_df2 = pq.read_table(feat_day2_path).to_pandas()
    meta_df2 = pq.read_table(meta_day2_path).to_pandas()
    assert feat_df2["source_file_id"].tolist() == [1, 1]
    assert meta_df2["source_row_number"].tolist() == [0, 1]
    assert meta_df2["Flow ID"].tolist() == ["f7", "f8"]


def test_clean_rejects_unknown_label_and_leaves_no_partial_outputs(tmp_path: Path) -> None:
    """Covers tests 9 and 18: unknown label rejection + atomic failure cleanup."""
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    reports_dir = tmp_path / "reports"
    raw_dir.mkdir()

    _write_cleanable_day1(raw_dir / "01_good.csv")
    (raw_dir / "02_bad.csv").write_text(
        "Flow ID,Source IP,Destination IP,Timestamp, Fwd Header Length ,Flow Duration,Flow Bytes/s, Fwd Header Length ,Constant Zero,Label\n"
        "f9,10.0.2.1,10.0.2.2,2017-07-05 11:00:00,20,100,1.0,20,0,UnknownZeroDay\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Unknown or unmapped raw label 'UnknownZeroDay'"):
        run_dataset_cleaning(
            raw_dir=raw_dir,
            processed_dir=processed_dir,
            reports_tables_dir=reports_dir,
            mapping_cfg=load_label_mapping_config(),
            chunk_size=2,
            min_available_ram_mb=0.0,
        )

    assert not (processed_dir / "features").exists()
    assert not (processed_dir / "metadata").exists()
    assert not (processed_dir / "manifests").exists()
    assert not (reports_dir / "cleaning_summary.json").exists()
    assert not (reports_dir / "cleaning_summary.md").exists()


def test_clean_rejects_mismatched_fwd_header_length_and_unexpected_duplicates(tmp_path: Path) -> None:
    """Covers test 10: mismatched duplicate Fwd Header Length + unexpected duplicate columns."""
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    reports_dir = tmp_path / "reports"
    raw_dir.mkdir()

    (raw_dir / "mismatch.csv").write_text(
        "Destination Port,Fwd Header Length,Fwd Header Length,Label\n"
        "80,40,40,BENIGN\n"
        "443,60,999,DDoS\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Duplicate 'Fwd Header Length' mismatch"):
        run_dataset_cleaning(
            raw_dir=raw_dir,
            processed_dir=processed_dir,
            reports_tables_dir=reports_dir,
            mapping_cfg=load_label_mapping_config(),
            chunk_size=1,
            min_available_ram_mb=0.0,
        )
    assert not (processed_dir / "features").exists()

    # Unexpected non-FwdHeaderLength duplicate column
    (raw_dir / "mismatch.csv").unlink()
    (raw_dir / "dup_port.csv").write_text(
        "Destination Port,Destination Port,Label\n"
        "80,80,BENIGN\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unexpected duplicate column 'Destination Port'"):
        run_dataset_cleaning(
            raw_dir=raw_dir,
            processed_dir=processed_dir,
            reports_tables_dir=reports_dir,
            mapping_cfg=load_label_mapping_config(),
            chunk_size=10,
            min_available_ram_mb=0.0,
        )


def test_clean_detects_float32_overflow_and_quantifies_precision_loss(tmp_path: Path) -> None:
    """Covers test 16: explicit float32 overflow rejection + precision loss reporting."""
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    reports_dir = tmp_path / "reports"
    raw_dir.mkdir()

    (raw_dir / "overflow.csv").write_text(
        "Destination Port,Flow Bytes/s,Label\n"
        "80,1.0e45,BENIGN\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Float32 overflow detected"):
        run_dataset_cleaning(
            raw_dir=raw_dir,
            processed_dir=processed_dir,
            reports_tables_dir=reports_dir,
            mapping_cfg=load_label_mapping_config(),
            chunk_size=5,
            min_available_ram_mb=0.0,
        )
    assert not (processed_dir / "features").exists()

    # Precision loss quantification for in-range finite floats
    (raw_dir / "overflow.csv").unlink()
    (raw_dir / "precision.csv").write_text(
        "Destination Port,Flow Bytes/s,Label\n"
        "80,1000000.123456,BENIGN\n",
        encoding="utf-8",
    )
    manifest = run_dataset_cleaning(
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        reports_tables_dir=reports_dir,
        mapping_cfg=load_label_mapping_config(),
        chunk_size=5,
        min_available_ram_mb=0.0,
    )
    assert manifest["float32_conversion"]["total_overflow_count"] == 0
    assert manifest["float32_conversion"]["global_max_abs_precision_loss"] > 0.0


def test_clean_rejects_non_canonical_or_mixed_releases(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    _write_cleanable_day2(raw_dir / "day2.csv")

    with pytest.raises(ValueError, match="Unsupported canonical_release"):
        run_dataset_cleaning(
            raw_dir=raw_dir,
            processed_dir=tmp_path / "p1",
            reports_tables_dir=tmp_path / "r1",
            mapping_cfg=load_label_mapping_config(),
            canonical_release="TrafficLabelling",
            min_available_ram_mb=0.0,
        )

    with pytest.raises(ValueError, match="allow_mixed_releases=True is disallowed"):
        run_dataset_cleaning(
            raw_dir=raw_dir,
            processed_dir=tmp_path / "p2",
            reports_tables_dir=tmp_path / "r2",
            mapping_cfg=load_label_mapping_config(),
            allow_mixed_releases=True,
            min_available_ram_mb=0.0,
        )


def test_clean_validates_audit_report_and_is_deterministic(tmp_path: Path) -> None:
    """Covers test 17 (deterministic manifests) and audit-report pre-validation."""
    raw_dir = tmp_path / "raw"
    audit_out = tmp_path / "audit_reports"
    raw_dir.mkdir()
    _write_cleanable_day1(raw_dir / "day1.csv")
    _write_cleanable_day2(raw_dir / "day2.csv")

    cfg = load_label_mapping_config()
    run_dataset_audit(
        raw_dir=raw_dir,
        mapping_cfg=cfg,
        output_dir=audit_out,
        chunk_size=2,
        min_available_ram_mb=0.0,
    )
    audit_json = audit_out / "data_audit_report.json"

    m1 = run_dataset_cleaning(
        raw_dir=raw_dir,
        processed_dir=tmp_path / "proc1",
        reports_tables_dir=tmp_path / "rep1",
        mapping_cfg=cfg,
        audit_report_path=audit_json,
        chunk_size=2,
        min_available_ram_mb=0.0,
    )
    m2 = run_dataset_cleaning(
        raw_dir=raw_dir,
        processed_dir=tmp_path / "proc2",
        reports_tables_dir=tmp_path / "rep2",
        mapping_cfg=cfg,
        audit_report_path=audit_json,
        chunk_size=2,
        min_available_ram_mb=0.0,
    )

    for section in (
        "provenance",
        "configuration",
        "schema",
        "row_counts",
        "missing_and_inf_summary",
        "float32_conversion",
        "labels",
        "files",
    ):
        assert m1[section] == m2[section]

    # Modify a source file -> stale audit checksum must abort cleaning
    (raw_dir / "day2.csv").write_text(
        (raw_dir / "day2.csv").read_text(encoding="utf-8") + "f9,10.0.1.5,10.0.1.6,2017-07-04 10:02:00,36,900,5.0,36,0,DDoS\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Checksum mismatch"):
        run_dataset_cleaning(
            raw_dir=raw_dir,
            processed_dir=tmp_path / "proc3",
            reports_tables_dir=tmp_path / "rep3",
            mapping_cfg=cfg,
            audit_report_path=audit_json,
            chunk_size=2,
            min_available_ram_mb=0.0,
        )


def test_cli_clean_command_runs_on_synthetic_dir(tmp_path: Path, capsys) -> None:
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    out_dir = tmp_path / "reports"
    raw_dir.mkdir()
    _write_cleanable_day1(raw_dir / "day1.csv")

    exit_code = cli_main(
        [
            "clean",
            "--raw-dir",
            str(raw_dir),
            "--processed-dir",
            str(proc_dir),
            "--output-dir",
            str(out_dir),
            "--chunk-size",
            "2",
            "--min-available-ram-mb",
            "0",
        ]
    )

    assert exit_code == 0
    captured = capsys.readouterr()
    assert "Cleaning complete: 1 file(s), 7 row(s)" in captured.out
    assert (proc_dir / "features" / "day1.parquet").is_file()
    assert (proc_dir / "metadata" / "day1.parquet").is_file()
    assert (proc_dir / "manifests" / "cleaning_manifest.json").is_file()
    assert (out_dir / "cleaning_summary.json").is_file()
    validate_completed_cleaning_output(proc_dir)


def test_clean_manifest_schema_has_explicit_disjoint_column_groups(tmp_path: Path) -> None:
    """Check 1: Verify the four explicit schema lists and non-overlapping boundaries."""
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    out_dir = tmp_path / "reports"
    raw_dir.mkdir()
    _write_cleanable_day1(raw_dir / "day1.csv")

    manifest = run_dataset_cleaning(
        raw_dir=raw_dir,
        processed_dir=proc_dir,
        reports_tables_dir=out_dir,
        mapping_cfg=load_label_mapping_config(),
        chunk_size=3,
        min_available_ram_mb=0.0,
    )

    schema = manifest["schema"]
    for key in ("model_feature_columns", "target_columns", "metadata_columns", "lineage_columns"):
        assert key in schema

    features = set(schema["model_feature_columns"])
    targets = set(schema["target_columns"])
    metadata = set(schema["metadata_columns"])
    lineage = set(schema["lineage_columns"])

    assert schema["target_columns"] == ["label_15", "label_9"]
    assert schema["lineage_columns"] == ["source_file_id", "source_row_number"]
    assert {"Flow ID", "Source IP", "Destination IP", "Timestamp", "source_filename", "raw_label"} <= metadata

    # Strict pairwise disjointness across all four semantic groups
    groups = [features, targets, metadata, lineage]
    for i in range(len(groups)):
        for j in range(i + 1, len(groups)):
            assert groups[i] & groups[j] == set()

    feat_pq_cols = set(pq.read_schema(proc_dir / "features" / "day1.parquet").names)
    meta_pq_cols = set(pq.read_schema(proc_dir / "metadata" / "day1.parquet").names)
    assert feat_pq_cols == (features | targets | lineage)
    assert meta_pq_cols == (metadata | lineage)


def test_clean_rejects_reserved_lineage_or_target_names_in_model_features(tmp_path: Path) -> None:
    """Verify label_15, label_9, source_file_id, and source_row_number cannot enter model_feature_columns."""
    for reserved in ("source_file_id", "source_row_number", "label_15", "label_9"):
        raw_dir = tmp_path / f"raw_{reserved}"
        raw_dir.mkdir()
        (raw_dir / "bad_col.csv").write_text(
            f"Destination Port,{reserved},Label\n80,1,BENIGN\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="Reserved target/lineage/metadata column name"):
            run_dataset_cleaning(
                raw_dir=raw_dir,
                processed_dir=tmp_path / f"proc_{reserved}",
                reports_tables_dir=tmp_path / f"rep_{reserved}",
                mapping_cfg=load_label_mapping_config(),
                min_available_ram_mb=0.0,
            )


def test_atomic_publication_failure_rolls_back_and_preserves_previous_valid_run(
    tmp_path: Path, monkeypatch
) -> None:
    """Check 2: Simulate failure mid-publication and verify rollback, previous run usability, and temp cleanup."""
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    out_dir = tmp_path / "reports"
    raw_dir.mkdir()
    _write_cleanable_day1(raw_dir / "day1.csv")

    cfg = load_label_mapping_config()
    run1_manifest = run_dataset_cleaning(
        raw_dir=raw_dir,
        processed_dir=proc_dir,
        reports_tables_dir=out_dir,
        mapping_cfg=cfg,
        chunk_size=2,
        min_available_ram_mb=0.0,
    )
    run1_pointer = json.loads((proc_dir / "CURRENT_RUN.json").read_text(encoding="utf-8"))
    validated_run1 = validate_completed_cleaning_output(proc_dir)
    assert validated_run1["row_counts"]["total_raw_rows"] == 7

    # Add a second file and simulate failure during final publication (after linking features/metadata)
    _write_cleanable_day2(raw_dir / "day2.csv")

    def _fail_completion_markers(*args, **kwargs):
        raise OSError("Simulated failure writing completion marker")

    monkeypatch.setattr(clean_module, "_write_completion_markers", _fail_completion_markers)

    with pytest.raises(OSError, match="Simulated failure writing completion marker"):
        run_dataset_cleaning(
            raw_dir=raw_dir,
            processed_dir=proc_dir,
            reports_tables_dir=out_dir,
            mapping_cfg=cfg,
            chunk_size=2,
            min_available_ram_mb=0.0,
        )

    # Previous valid Run 1 remains active, intact, and passes strict completion validation
    post_fail_pointer = json.loads((proc_dir / "CURRENT_RUN.json").read_text(encoding="utf-8"))
    assert post_fail_pointer == run1_pointer

    restored_manifest = validate_completed_cleaning_output(proc_dir)
    assert restored_manifest["row_counts"] == run1_manifest["row_counts"]
    assert restored_manifest["files"][0]["sha256"] == run1_manifest["files"][0]["sha256"]
    assert not (proc_dir / "features" / "day2.parquet").exists()

    summary_on_disk = json.loads((out_dir / "cleaning_summary.json").read_text(encoding="utf-8"))
    assert summary_on_disk["row_counts"]["total_raw_rows"] == 7

    # Incomplete run dir and temporary staging/backup directories must be cleaned up
    run_dirs = list((proc_dir / "runs").iterdir())
    assert len(run_dirs) == 1
    assert run_dirs[0].name == run1_pointer["active_run_id"]
    leftover_tmp = [p.name for p in tmp_path.iterdir() if p.name.startswith(".enids_clean_staging_")]
    leftover_backup = [p.name for p in proc_dir.iterdir() if p.name.startswith(".backup_")]
    assert leftover_tmp == []
    assert leftover_backup == []


def test_incomplete_publication_without_completion_marker_is_rejected(tmp_path: Path) -> None:
    """Check 2: Reject partially published directories lacking completion markers."""
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    out_dir = tmp_path / "reports"
    raw_dir.mkdir()
    _write_cleanable_day1(raw_dir / "day1.csv")

    run_dataset_cleaning(
        raw_dir=raw_dir,
        processed_dir=proc_dir,
        reports_tables_dir=out_dir,
        mapping_cfg=load_label_mapping_config(),
        chunk_size=2,
        min_available_ram_mb=0.0,
    )

    # Remove _SUCCESS.json -> dataset must NOT be accepted as completed
    (proc_dir / "manifests" / "_SUCCESS.json").unlink()
    with pytest.raises(RuntimeError, match="Incomplete processed dataset"):
        validate_completed_cleaning_output(proc_dir)

