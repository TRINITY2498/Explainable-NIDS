"""Tests for Milestone 1B chunk-based dataset audit, duplicate verification, memory monitor, and CLI."""

import json
from pathlib import Path

import numpy as np
import pytest

from explainable_nids.cli import main as cli_main
from explainable_nids.config import load_label_mapping_config
from explainable_nids.data import audit as audit_module
from explainable_nids.data.audit import run_dataset_audit
from explainable_nids.memory import ensure_sufficient_available_memory


def _write_synthetic_day1(path: Path) -> None:
    # 7 rows across multiple chunks (e.g., chunk_size=3 -> 3 chunks)
    # Row 0 & Row 1: exact raw-record duplicate inside chunk 0
    # Row 3: exact raw-record duplicate of Row 0 in chunk 1 (cross-chunk within file!)
    # Row 4: NaN & +Infinity & negative Flow Duration
    # Row 5: -Infinity & rare class Heartbleed
    # Row 6: Unmapped raw label (must NOT be silently dropped)
    # Constant column: Constant Zero == 0 everywhere
    # Duplicate Fwd Header Length columns: identical across all rows
    lines = [
        " Destination Port , Flow Duration , Fwd Header Length , Flow Bytes/s , Constant Zero , Fwd Header Length , Label ",
        "80,100,40,10.5,0,40,BENIGN",
        "80,100,40,10.5,0,40,BENIGN",
        "443,250,60,25.0,0,60,DoS Hulk",
        "80,100,40,10.5,0,40,BENIGN",
        "22,-5,20,Infinity,0,20,SSH-Patator",
        "8443,500,32,-Infinity,0,32, Heartbleed ",
        "8080,300,24,NaN,0,24,WeirdUnmappedAttack",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_synthetic_day2(path: Path) -> None:
    # 4 rows:
    # Row 0: exact raw-record duplicate of day1 Row 0 (cross-file duplicate!)
    # Row 1 & Row 2: identical feature vectors, DIFFERENT labels (conflicting-label feature group!)
    # Row 3: rare class Infiltration
    lines = [
        " Destination Port , Flow Duration , Fwd Header Length , Flow Bytes/s , Constant Zero , Fwd Header Length , Label ",
        "80,100,40,10.5,0,40,BENIGN",
        "53,120,28,5.0,0,28,BENIGN",
        "53,120,28,5.0,0,28,Bot",
        "445,900,36,12.0,0,36,Infiltration",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_audit_multi_file_multi_chunk_integrity(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "reports"
    raw_dir.mkdir()

    _write_synthetic_day1(raw_dir / "day1.csv")
    _write_synthetic_day2(raw_dir / "day2.csv")

    cfg = load_label_mapping_config()
    report = run_dataset_audit(
        raw_dir=raw_dir,
        mapping_cfg=cfg,
        output_dir=out_dir,
        chunk_size=3,
        sampling_interval_sec=0.05,
        min_available_ram_mb=0.0,
    )

    assert report["dataset_summary"]["file_count"] == 2
    assert report["dataset_summary"]["total_rows"] == 11
    assert report["dataset_summary"]["any_fwd_header_length_discrepancy"] is False

    day1_fwd = report["files"][0]["fwd_header_length_check"]
    assert day1_fwd["has_duplicate"] is True
    assert day1_fwd["positions"] == [2, 5]
    assert day1_fwd["is_identical"] is True
    assert day1_fwd["mismatch_count"] == 0

    assert "Constant Zero" in report["dataset_summary"]["constant_feature_candidates"]
    assert "Flow Bytes/s" in report["dataset_summary"]["columns_with_inf"]
    assert "Flow Bytes/s" in report["dataset_summary"]["columns_with_nan_before_inf"]
    assert "Flow Duration" in report["dataset_summary"]["columns_with_negative_values"]

    day1_cols = {c["normalized_name"]: c for c in report["files"][0]["columns"]}
    assert day1_cols["Flow Bytes/s"]["pos_inf_count"] == 1
    assert day1_cols["Flow Bytes/s"]["neg_inf_count"] == 1
    assert day1_cols["Flow Bytes/s"]["nan_before_inf_count"] == 1
    assert day1_cols["Flow Bytes/s"]["total_missing_after_inf_to_nan"] == 3
    assert day1_cols["Flow Duration"]["negative_count"] == 1

    # Exact raw-record duplicates:
    # Day1 has 1 key occurring 3 times (twice in chunk 0, once in chunk 1).
    # Day2 has that same key once.
    raw_dups = report["duplicates"]["exact_raw_record_duplicates"]
    assert raw_dups["within_chunk_sum"] == {
        "duplicate_groups": 1,
        "excess_duplicate_rows": 1,
        "total_rows_in_duplicate_groups": 2,
    }
    assert raw_dups["within_file_sum"] == {
        "duplicate_groups": 1,
        "excess_duplicate_rows": 2,
        "total_rows_in_duplicate_groups": 3,
    }
    assert raw_dups["cross_file"] == {
        "duplicate_groups": 1,
        "additional_excess_rows_across_files": 1,
        "rows_in_cross_file_groups": 4,
    }
    # Global group count is 1 (computed directly, NOT 1 + 1 = 2 from overlapping scopes)
    assert raw_dups["global"] == {
        "duplicate_groups": 1,
        "excess_duplicate_rows": 3,
        "total_rows_in_duplicate_groups": 4,
    }

    # Conflicting-label feature group (day2 rows 1&2: BENIGN vs Bot)
    conflicts = report["duplicates"]["model_feature_vector_duplicates"]["conflicting_label_feature_groups"]
    assert conflicts["global"]["conflicting_groups"] == 1
    assert conflicts["global"]["conflicting_rows"] == 2
    assert conflicts["global"]["examples"][0]["labels"] == ["BENIGN", "Bot"]

    # Rare classes and unmapped labels accounted for
    labels = report["labels"]
    assert labels["canonical_15"]["Heartbleed"] == 1
    assert labels["canonical_15"]["Infiltration"] == 1
    assert labels["family_9"]["Brute Force"] == 1
    assert labels["unmapped_raw"] == {"WeirdUnmappedAttack": 1}
    assert labels["total_unmapped_rows"] == 1

    # Hashing & verification metadata
    ver = report["duplicates"]["hashing_and_verification"]
    assert ver["raw_hash_collisions_detected"] == 0
    assert ver["feature_hash_collisions_detected"] == 0
    assert ver["raw_candidate_rows_verified"] == 4

    # Measured psutil RSS recorded
    mem = report["memory_usage"]
    assert mem["peak_rss_mb"] >= mem["initial_rss_mb"] > 0
    assert mem["sample_count"] >= 2
    assert mem["host_total_mb"] > 0

    json_file = out_dir / "data_audit_report.json"
    md_file = out_dir / "data_audit_report.md"
    assert json_file.is_file()
    assert md_file.is_file()
    parsed = json.loads(json_file.read_text(encoding="utf-8"))
    assert parsed["dataset_summary"]["total_rows"] == 11
    assert "Conflicting-Label Feature Groups" in md_file.read_text(encoding="utf-8")


def test_source_ip_difference_separates_raw_vs_feature_duplicates(tmp_path: Path) -> None:
    """Tests 1, 2, and 3:
    1) Two records differing only in Source IP must NOT count as exact raw-record duplicates.
    2) Those same two records DO count as matching-label model feature-vector duplicates.
    3) Two records with identical model features and different labels form a conflicting-label group.
    """
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "reports"
    raw_dir.mkdir()

    (raw_dir / "flows.csv").write_text(
        "Flow ID,Source IP,Destination Port,Flow Duration,Label\n"
        "f1,192.168.10.5,80,150,BENIGN\n"
        "f1,192.168.10.6,80,150,BENIGN\n"
        "f2,192.168.10.7,443,250,BENIGN\n"
        "f3,192.168.10.8,443,250,Bot\n",
        encoding="utf-8",
    )

    report = run_dataset_audit(
        raw_dir=raw_dir,
        mapping_cfg=load_label_mapping_config(),
        output_dir=out_dir,
        chunk_size=10,
        min_available_ram_mb=0.0,
    )

    raw_dups = report["duplicates"]["exact_raw_record_duplicates"]
    feat_match = report["duplicates"]["model_feature_vector_duplicates"]["matching_label_duplicates"]
    conflicts = report["duplicates"]["model_feature_vector_duplicates"]["conflicting_label_feature_groups"]

    # 1) All 4 rows differ in identifiers -> 0 exact raw-record duplicates
    assert raw_dups["global"] == {
        "duplicate_groups": 0,
        "excess_duplicate_rows": 0,
        "total_rows_in_duplicate_groups": 0,
    }
    # 2) First two rows share model features (80, 150) and label (BENIGN) -> 1 feature duplicate group
    assert feat_match["global"] == {
        "duplicate_groups": 1,
        "excess_duplicate_rows": 1,
        "total_rows_in_duplicate_groups": 2,
    }
    # 3) Last two rows share model features (443, 250) with BENIGN vs Bot -> 1 conflicting-label group
    assert conflicts["global"]["conflicting_groups"] == 1
    assert conflicts["global"]["conflicting_rows"] == 2
    assert conflicts["global"]["examples"][0]["labels"] == ["BENIGN", "Bot"]


def test_duplicate_groups_excess_rows_and_scopes_independently(tmp_path: Path) -> None:
    """Tests 4, 5, 6, and 7:
    - Group A repeated 3 times in chunk 0 (within-chunk: 1 group, 2 excess, 3 rows)
      AND once more in chunk 1 (within-file: 1 group, 3 excess, 4 rows)
      AND once in file2 (cross-file: 1 group, 1 additional excess, 5 rows; global: 1 group, 4 excess, 5 rows)
    - Group B repeated twice in chunk 1 only (within-chunk: 1 group, 1 excess; within-file: 1 group, 1 excess)
    - Group C appears once in file1 chunk 0 and once in file2 chunk 0 (cross-file only: 0 within-chunk, 0 within-file, 1 cross-file)
    """
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "reports"
    raw_dir.mkdir()

    # chunk_size = 4 -> chunk 0 has rows [0,1,2,3], chunk 1 has rows [4,5,6]
    (raw_dir / "file1.csv").write_text(
        "Flow ID,Destination Port,Flow Duration,Label\n"
        "A,80,100,BENIGN\n"
        "A,80,100,BENIGN\n"
        "A,80,100,BENIGN\n"
        "C,53,50,BENIGN\n"
        "A,80,100,BENIGN\n"
        "B,443,200,DDoS\n"
        "B,443,200,DDoS\n",
        encoding="utf-8",
    )
    (raw_dir / "file2.csv").write_text(
        "Flow ID,Destination Port,Flow Duration,Label\n"
        "A,80,100,BENIGN\n"
        "C,53,50,BENIGN\n",
        encoding="utf-8",
    )

    report = run_dataset_audit(
        raw_dir=raw_dir,
        mapping_cfg=load_label_mapping_config(),
        output_dir=out_dir,
        chunk_size=4,
        min_available_ram_mb=0.0,
    )

    raw_dups = report["duplicates"]["exact_raw_record_duplicates"]

    # Within-chunk: Group A (3 rows in chunk 0 -> 2 excess) + Group B (2 rows in chunk 1 -> 1 excess)
    assert raw_dups["within_chunk_sum"] == {
        "duplicate_groups": 2,
        "excess_duplicate_rows": 3,
        "total_rows_in_duplicate_groups": 5,
    }
    # Within-file: Group A in file1 (4 rows -> 3 excess) + Group B in file1 (2 rows -> 1 excess)
    assert raw_dups["within_file_sum"] == {
        "duplicate_groups": 2,
        "excess_duplicate_rows": 4,
        "total_rows_in_duplicate_groups": 6,
    }
    # Cross-file: Group A (spans 2 files, 5 total rows) + Group C (spans 2 files, 2 total rows)
    assert raw_dups["cross_file"] == {
        "duplicate_groups": 2,
        "additional_excess_rows_across_files": 2,
        "rows_in_cross_file_groups": 7,
    }
    # Global (computed directly, NOT 2 + 2 = 4): Groups A, B, C -> 3 groups!
    # Excess: A(4) + B(1) + C(1) = 6; Total rows in groups: 5 + 2 + 2 = 9
    assert raw_dups["global"] == {
        "duplicate_groups": 3,
        "excess_duplicate_rows": 6,
        "total_rows_in_duplicate_groups": 9,
    }


def test_raw_vs_feature_canonicalization_and_textual_formats(tmp_path: Path) -> None:
    """Verify raw CSV equality preserves exact decoded text before float parsing:
    1) "80", "80.0", "80.00" are distinct raw values.
    2) "80", "80.0", "80.00" are equivalent in model feature-vector comparison.
    3) Large ints > 2^53 ("9007199254740992" vs "9007199254740993") remain distinct raw records.
    4) Empty field "" vs textual "NaN" remain distinct raw records (both map to NaN in features).
    5) Exact textual records repeated across chunks and separate CSV files match cleanly.
    """
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "reports"
    raw_dir.mkdir()

    # Chunk 0 (rows 0-1), Chunk 1 (rows 2-3), Chunk 2 (rows 4-5), Chunk 3 (row 6)
    (raw_dir / "part1.csv").write_text(
        "Destination Port,Flow Bytes/s,Label\n"
        "80,-0.0,BENIGN\n"
        "80.0,0.0,BENIGN\n"
        "80.00,0.0,BENIGN\n"
        "9007199254740992,1.0,BENIGN\n"
        "9007199254740993,1.0,BENIGN\n"
        "443,,BENIGN\n"
        "443,NaN,BENIGN\n",
        encoding="utf-8",
    )
    # part2 repeats exact textual "80.00,0.0,BENIGN" (cross-file raw duplicate) and "443,Infinity,BENIGN"
    (raw_dir / "part2.csv").write_text(
        "Destination Port,Flow Bytes/s,Label\n"
        "80.00,0.0,BENIGN\n"
        "443,Infinity,BENIGN\n"
        "443,-Infinity,BENIGN\n",
        encoding="utf-8",
    )

    report = run_dataset_audit(
        raw_dir=raw_dir,
        mapping_cfg=load_label_mapping_config(),
        output_dir=out_dir,
        chunk_size=2,
        min_available_ram_mb=0.0,
    )

    raw_dups = report["duplicates"]["exact_raw_record_duplicates"]
    feat_match = report["duplicates"]["model_feature_vector_duplicates"]["matching_label_duplicates"]

    # Raw CSV comparison:
    # - "80", "80.0", "80.00" did NOT collapse
    # - "9007199254740992" vs "9007199254740993" did NOT collapse
    # - "" vs "NaN" vs "Infinity" vs "-Infinity" did NOT collapse
    # - Only ("80.00", "0.0", "BENIGN") repeated across part1.csv and part2.csv -> 1 cross-file raw group!
    assert raw_dups["within_chunk_sum"]["duplicate_groups"] == 0
    assert raw_dups["within_file_sum"]["duplicate_groups"] == 0
    assert raw_dups["cross_file"] == {
        "duplicate_groups": 1,
        "additional_excess_rows_across_files": 1,
        "rows_in_cross_file_groups": 2,
    }
    assert raw_dups["global"] == {
        "duplicate_groups": 1,
        "excess_duplicate_rows": 1,
        "total_rows_in_duplicate_groups": 2,
    }

    # Model feature-vector comparison (float64 + -0.0->+0.0 + ±inf/""->NaN):
    # - Group 1: (80.0, 0.0, BENIGN) -> 4 rows ("80/-0.0", "80.0/0.0", "80.00/0.0" x2) -> 3 excess
    # - Group 2: (9007199254740992.0, 1.0, BENIGN) -> 2 rows (expected float64 collapse in model features) -> 1 excess
    # - Group 3: (443.0, NaN, BENIGN) -> 4 rows ("", "NaN", "Infinity", "-Infinity") -> 3 excess
    assert feat_match["global"] == {
        "duplicate_groups": 3,
        "excess_duplicate_rows": 7,
        "total_rows_in_duplicate_groups": 10,
    }


def test_raw_textual_whitespace_and_cross_chunk_repeat(tmp_path: Path) -> None:
    """Verify leading/trailing whitespace differences stay distinct raw records, while exact repeats across chunks match."""
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "reports"
    raw_dir.mkdir()

    # chunk_size=2 -> row 0 in chunk 0, row 2 in chunk 1 (same exact text), row 1 has extra spaces
    (raw_dir / "ws.csv").write_text(
        "Destination Port,Flow Duration,Label\n"
        "80,100,BENIGN\n"
        " 80 ,100,BENIGN\n"
        "80,100,BENIGN\n",
        encoding="utf-8",
    )

    report = run_dataset_audit(
        raw_dir=raw_dir,
        mapping_cfg=load_label_mapping_config(),
        output_dir=out_dir,
        chunk_size=2,
        min_available_ram_mb=0.0,
    )

    raw_dups = report["duplicates"]["exact_raw_record_duplicates"]
    feat_match = report["duplicates"]["model_feature_vector_duplicates"]["matching_label_duplicates"]

    # Only rows 0 and 2 match verbatim -> 1 cross-chunk raw group of 2 rows (1 excess); row 1 stays distinct!
    assert raw_dups["within_chunk_sum"]["duplicate_groups"] == 0
    assert raw_dups["within_file_sum"] == {
        "duplicate_groups": 1,
        "excess_duplicate_rows": 1,
        "total_rows_in_duplicate_groups": 2,
    }
    assert raw_dups["global"] == {
        "duplicate_groups": 1,
        "excess_duplicate_rows": 1,
        "total_rows_in_duplicate_groups": 2,
    }
    # In model features, " 80 " parses to 80.0 -> all 3 rows share (80.0, 100.0, BENIGN)
    assert feat_match["global"] == {
        "duplicate_groups": 1,
        "excess_duplicate_rows": 2,
        "total_rows_in_duplicate_groups": 3,
    }


def test_hash_collision_resolution_prevents_false_duplicates(tmp_path: Path, monkeypatch) -> None:
    """Force all rows into the same 128-bit hash bucket and verify Phase 2 rejects false matches."""
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "reports"
    raw_dir.mkdir()

    (raw_dir / "distinct.csv").write_text(
        "Destination Port,Flow Duration,Label\n"
        "80,100,BENIGN\n"
        "443,200,DDoS\n"
        "22,300,SSH-Patator\n",
        encoding="utf-8",
    )

    def _constant_hash(df):
        n = len(df)
        return np.full(n, 42, dtype=np.uint64), np.full(n, 99, dtype=np.uint64)

    monkeypatch.setattr(audit_module, "_compute_split_hashes", _constant_hash)

    report = run_dataset_audit(
        raw_dir=raw_dir,
        mapping_cfg=load_label_mapping_config(),
        output_dir=out_dir,
        chunk_size=2,
        min_available_ram_mb=0.0,
    )

    assert report["duplicates"]["exact_raw_record_duplicates"]["global"]["duplicate_groups"] == 0
    assert report["duplicates"]["model_feature_vector_duplicates"]["matching_label_duplicates"]["global"]["duplicate_groups"] == 0
    assert report["duplicates"]["model_feature_vector_duplicates"]["conflicting_label_feature_groups"]["global"]["conflicting_groups"] == 0

    ver = report["duplicates"]["hashing_and_verification"]
    assert ver["raw_candidate_rows_verified"] == 3
    assert ver["raw_hash_collisions_detected"] == 2
    assert ver["feature_hash_collisions_detected"] == 2


def test_audit_detects_mismatched_fwd_header_length_columns(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "reports"
    raw_dir.mkdir()

    (raw_dir / "mismatch.csv").write_text(
        "Destination Port,Fwd Header Length,Fwd Header Length,Label\n"
        "80,40,40,BENIGN\n"
        "443,60,999,DDoS\n",
        encoding="utf-8",
    )

    cfg = load_label_mapping_config()
    report = run_dataset_audit(
        raw_dir=raw_dir,
        mapping_cfg=cfg,
        output_dir=out_dir,
        chunk_size=1,
        min_available_ram_mb=0.0,
    )

    assert report["dataset_summary"]["any_fwd_header_length_discrepancy"] is True
    fwd = report["files"][0]["fwd_header_length_check"]
    assert fwd["is_identical"] is False
    assert fwd["mismatch_count"] == 1
    assert fwd["sample_mismatches"][0]["first_value"] == 60.0
    assert fwd["sample_mismatches"][0]["duplicate_value"] == 999.0


def test_audit_determinism_across_repeated_runs(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    _write_synthetic_day1(raw_dir / "day1.csv")
    _write_synthetic_day2(raw_dir / "day2.csv")

    cfg = load_label_mapping_config()
    r1 = run_dataset_audit(
        raw_dir=raw_dir,
        mapping_cfg=cfg,
        output_dir=tmp_path / "out1",
        chunk_size=2,
        min_available_ram_mb=0.0,
    )
    r2 = run_dataset_audit(
        raw_dir=raw_dir,
        mapping_cfg=cfg,
        output_dir=tmp_path / "out2",
        chunk_size=2,
        min_available_ram_mb=0.0,
    )

    for key in ("provenance", "dataset_summary", "duplicates", "labels", "files"):
        assert r1[key] == r2[key]


def test_memory_precheck_raises_when_threshold_exceeds_host_ram() -> None:
    with pytest.raises(MemoryError, match="Insufficient available host RAM"):
        ensure_sufficient_available_memory(10_000_000.0)


def test_cli_audit_command_runs_on_synthetic_dir(tmp_path: Path, capsys) -> None:
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "out"
    raw_dir.mkdir()
    _write_synthetic_day1(raw_dir / "day1.csv")

    exit_code = cli_main(
        [
            "audit",
            "--raw-dir",
            str(raw_dir),
            "--output-dir",
            str(out_dir),
            "--chunk-size",
            "3",
            "--min-available-ram-mb",
            "0",
        ]
    )

    assert exit_code == 0
    captured = capsys.readouterr()
    assert "Audit complete: 1 file(s), 7 row(s)" in captured.out
    assert (out_dir / "data_audit_report.json").is_file()
    assert (out_dir / "data_audit_report.md").is_file()
