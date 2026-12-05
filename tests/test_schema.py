"""Tests for pre-pandas raw CSV header inspection, roles, and label mapping."""

from pathlib import Path

from explainable_nids.config import load_label_mapping_config
from explainable_nids.data.schema import (
    inspect_csv_header,
    map_label_series,
    normalize_column_name,
)


def test_inspect_csv_header_preserves_positions_and_detects_duplicates(tmp_path: Path) -> None:
    csv_file = tmp_path / "dirty_headers.csv"
    csv_file.write_text(
        " Flow ID , Source IP ,  Destination Port , Fwd Header Length , Flow Duration , Fwd Header Length , Label \n"
        "id1,10.0.0.1,80,40,100,40,BENIGN\n",
        encoding="utf-8",
    )

    inspection = inspect_csv_header(csv_file)

    assert len(inspection.columns) == 7
    assert inspection.columns[0].position == 0
    assert inspection.columns[0].raw_name == " Flow ID "
    assert inspection.columns[0].normalized_name == "Flow ID"
    assert inspection.columns[0].role == "identifier"

    assert inspection.columns[1].role == "identifier"
    assert inspection.columns[2].normalized_name == "Destination Port"
    assert inspection.columns[2].role == "feature"

    # Both Fwd Header Length positions preserved before pandas mangling (.1 suffix avoided)
    assert inspection.has_duplicate_fwd_header_length is True
    assert inspection.fwd_header_length_positions == (3, 5)
    assert len(inspection.duplicate_groups) == 1
    assert inspection.duplicate_groups[0].normalized_name == "Fwd Header Length"
    assert inspection.duplicate_groups[0].raw_names == (
        " Fwd Header Length ",
        " Fwd Header Length ",
    )

    assert inspection.columns[6].role == "label"
    assert inspection.label_column_internal == inspection.columns[6].internal_name


def test_normalize_column_name_collapses_dirty_whitespace() -> None:
    assert normalize_column_name("   Flow   Bytes/s  ") == "Flow Bytes/s"


def test_map_label_series_preserves_rare_and_unmapped_counts() -> None:
    cfg = load_label_mapping_config()
    counts = map_label_series(
        ["BENIGN", " Heartbleed ", "Infiltration", "UnknownBurst", "BENIGN"],
        cfg,
    )

    assert counts["canonical_15"] == {"BENIGN": 2, "Heartbleed": 1, "Infiltration": 1}
    assert counts["family_9"] == {"Benign": 2, "Heartbleed": 1, "Infiltration": 1}
    assert counts["unmapped_raw"] == {"UnknownBurst": 1}
    assert sum(counts["observed_raw"].values()) == 5
