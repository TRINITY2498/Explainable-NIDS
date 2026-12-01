"""Configuration loading and validation utilities for Explainable-NIDS."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

VALID_UNMAPPED_POLICIES = frozenset({"raise_and_report"})


@dataclass(frozen=True)
class ProjectPaths:
    """Resolved filesystem paths rooted at the repository directory."""

    root: Path
    canonical_release: str
    raw_dir: Path
    processed_dir: Path
    allow_mixed_releases: bool
    artifacts_dir: Path
    reports_tables_dir: Path
    reports_figures_dir: Path


@dataclass(frozen=True)
class LabelMappingConfig:
    """Validated 15-class and 9-family CICIDS2017 label taxonomy config."""

    schema_version: int
    unmapped_policy: str
    canonical_15_to_9_family: dict[str, str]
    observed_raw_aliases: dict[str, str]

    @property
    def canonical_15_labels(self) -> tuple[str, ...]:
        """Return the ordered tuple of canonical 15-class labels."""
        return tuple(self.canonical_15_to_9_family.keys())

    @property
    def family_9_labels(self) -> tuple[str, ...]:
        """Return the unique broader 9-family labels in declaration order."""
        return tuple(dict.fromkeys(self.canonical_15_to_9_family.values()))

    def map_raw_label(self, raw_label: str) -> tuple[str, str]:
        """Map an observed raw label to (label_15, label_9) without silent drops.

        Raises:
            KeyError: If the trimmed raw label is neither a canonical 15-class
                label nor an explicitly verified entry in ``observed_raw_aliases``.
        """
        cleaned = raw_label.strip()
        if cleaned in self.canonical_15_to_9_family:
            return cleaned, self.canonical_15_to_9_family[cleaned]
        if cleaned in self.observed_raw_aliases:
            canonical = self.observed_raw_aliases[cleaned]
            return canonical, self.canonical_15_to_9_family[canonical]
        raise KeyError(
            f"Unmapped raw label encountered: {raw_label!r}. "
            "Inspect raw labels and explicitly register verified aliases in "
            "configs/label_mapping.yaml rather than dropping records."
        )


def find_repo_root(start: Path | None = None) -> Path:
    """Locate repository root by searching upward for pyproject.toml."""
    current = (start or Path(__file__)).resolve()
    if current.is_file():
        current = current.parent
    for candidate in (current, *current.parents):
        if (candidate / "pyproject.toml").is_file():
            return candidate
    raise FileNotFoundError("Could not locate repository root containing pyproject.toml.")


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in YAML file: {path}")
    return data


def load_paths_config(config_path: Path | None = None, repo_root: Path | None = None) -> ProjectPaths:
    """Load and resolve paths configuration from configs/paths.yaml."""
    root = (repo_root or find_repo_root()).resolve()
    cfg_file = config_path or (root / "configs" / "paths.yaml")
    data = _load_yaml(cfg_file)

    workspace_root = (root / str(data.get("workspace_root", "."))).resolve()
    dataset = data["dataset"]
    artifacts = data["artifacts"]
    reports = data["reports"]

    return ProjectPaths(
        root=workspace_root,
        canonical_release=str(dataset["canonical_release"]),
        raw_dir=(workspace_root / str(dataset["raw_dir"])).resolve(),
        processed_dir=(workspace_root / str(dataset["processed_dir"])).resolve(),
        allow_mixed_releases=bool(dataset["allow_mixed_releases"]),
        artifacts_dir=(workspace_root / str(artifacts["dir"])).resolve(),
        reports_tables_dir=(workspace_root / str(reports["tables_dir"])).resolve(),
        reports_figures_dir=(workspace_root / str(reports["figures_dir"])).resolve(),
    )


def load_label_mapping_config(
    config_path: Path | None = None,
    repo_root: Path | None = None,
) -> LabelMappingConfig:
    """Load and validate 15-class and 9-family label mapping configuration."""
    root = (repo_root or find_repo_root()).resolve()
    cfg_file = config_path or (root / "configs" / "label_mapping.yaml")
    data = _load_yaml(cfg_file)

    schema_version = int(data["schema_version"])
    unmapped_policy = str(data["unmapped_policy"])
    if unmapped_policy not in VALID_UNMAPPED_POLICIES:
        raise ValueError(
            f"Unsupported unmapped_policy {unmapped_policy!r}; "
            f"expected one of {sorted(VALID_UNMAPPED_POLICIES)}."
        )

    canonical_map = {str(k): str(v) for k, v in data["canonical_15_to_9_family"].items()}
    if len(canonical_map) != 15:
        raise ValueError(f"Expected 15 canonical CICIDS2017 classes, got {len(canonical_map)}.")

    unique_families = set(canonical_map.values())
    if len(unique_families) != 9:
        raise ValueError(f"Expected 9 broader families, got {len(unique_families)}: {sorted(unique_families)}.")

    raw_aliases = {str(k): str(v) for k, v in (data.get("observed_raw_aliases") or {}).items()}
    unknown_targets = [target for target in raw_aliases.values() if target not in canonical_map]
    if unknown_targets:
        raise ValueError(f"observed_raw_aliases point to unknown canonical labels: {unknown_targets}")

    return LabelMappingConfig(
        schema_version=schema_version,
        unmapped_policy=unmapped_policy,
        canonical_15_to_9_family=canonical_map,
        observed_raw_aliases=raw_aliases,
    )
