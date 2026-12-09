"""Tests for Milestone 1A configuration and label taxonomy validation."""

from pathlib import Path

import pytest

from explainable_nids.config import (
    find_repo_root,
    load_label_mapping_config,
    load_paths_config,
)


def test_find_repo_root() -> None:
    root = find_repo_root()
    assert (root / "pyproject.toml").is_file()
    assert root.name == "Explainable NIDS"


def test_paths_config_resolves_canonical_release() -> None:
    paths = load_paths_config()
    assert paths.canonical_release == "CICIDS2017_MachineLearningCVE"
    assert paths.allow_mixed_releases is False
    assert paths.raw_dir == (paths.root / "data" / "raw").resolve()
    assert paths.processed_dir == (paths.root / "data" / "processed").resolve()
    assert paths.artifacts_dir == (paths.root / "artifacts").resolve()
    assert paths.reports_tables_dir == (paths.root / "reports" / "tables").resolve()
    assert paths.reports_figures_dir == (paths.root / "reports" / "figures").resolve()


def test_label_mapping_has_15_classes_and_9_families() -> None:
    cfg = load_label_mapping_config()
    assert cfg.unmapped_policy == "raise_and_report"
    assert len(cfg.canonical_15_labels) == 15
    assert len(cfg.family_9_labels) == 9
    assert cfg.observed_raw_aliases == {
        "Web Attack \ufffd Brute Force": "Web Attack - Brute Force",
        "Web Attack \ufffd Sql Injection": "Web Attack - Sql Injection",
        "Web Attack \ufffd XSS": "Web Attack - XSS",
    }


def test_label_mapping_resolves_canonical_verified_aliases_and_rejects_unmapped() -> None:
    cfg = load_label_mapping_config()

    assert cfg.map_raw_label("BENIGN") == ("BENIGN", "Benign")
    assert cfg.map_raw_label(" Heartbleed ") == ("Heartbleed", "Heartbleed")
    assert cfg.map_raw_label("DoS Hulk") == ("DoS Hulk", "DoS")
    assert cfg.map_raw_label("Web Attack - Sql Injection") == (
        "Web Attack - Sql Injection",
        "Web Attack",
    )

    # Exact U+FFFD Web Attack aliases observed in raw CICIDS2017 CSV
    assert cfg.map_raw_label("Web Attack \ufffd Brute Force") == (
        "Web Attack - Brute Force",
        "Web Attack",
    )
    assert cfg.map_raw_label("Web Attack \ufffd Sql Injection") == (
        "Web Attack - Sql Injection",
        "Web Attack",
    )
    assert cfg.map_raw_label("Web Attack \ufffd XSS") == (
        "Web Attack - XSS",
        "Web Attack",
    )

    # Unrelated or altered strings must still be rejected (no broad Unicode/substring matching)
    for bad_label in (
        "Unknown_Attack_Type",
        "Web Attack ? Brute Force",
        "Web Attack -- XSS",
        "Web Attack \ufffd Unknown",
    ):
        with pytest.raises(KeyError, match="Unmapped raw label"):
            cfg.map_raw_label(bad_label)


def test_label_mapping_rejects_invalid_alias_target(tmp_path: Path) -> None:
    bad_yaml = tmp_path / "bad_labels.yaml"
    bad_yaml.write_text(
        """
schema_version: 1
unmapped_policy: "raise_and_report"
canonical_15_to_9_family:
  BENIGN: "Benign"
  DoS Hulk: "DoS"
  DoS GoldenEye: "DoS"
  DoS slowloris: "DoS"
  DoS Slowhttptest: "DoS"
  DDoS: "DDoS"
  PortScan: "PortScan"
  FTP-Patator: "Brute Force"
  SSH-Patator: "Brute Force"
  Bot: "Bot"
  Web Attack - Brute Force: "Web Attack"
  Web Attack - XSS: "Web Attack"
  Web Attack - Sql Injection: "Web Attack"
  Infiltration: "Infiltration"
  Heartbleed: "Heartbleed"
observed_raw_aliases:
  BadAlias: "NonExistentClass"
""".strip(),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="unknown canonical labels"):
        load_label_mapping_config(config_path=bad_yaml)
