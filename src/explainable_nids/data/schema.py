"""Raw CSV header inspection, column role classification, and label normalization."""

from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from explainable_nids.config import LabelMappingConfig

IDENTIFIER_COLUMN_NAMES = frozenset(
    {
        "Flow ID",
        "Source IP",
        "Src IP",
        "Destination IP",
        "Dst IP",
        "Timestamp",
    }
)
LABEL_COLUMN_NAME = "Label"
FWD_HEADER_LENGTH_NAME = "Fwd Header Length"


@dataclass(frozen=True)
class RawColumnSpec:
    """Preserves raw column position, unmangled header name, and role."""

    position: int
    raw_name: str
    normalized_name: str
    internal_name: str
    role: str  # "feature", "identifier", or "label"


@dataclass(frozen=True)
class DuplicateColumnGroup:
    """Describes columns sharing the same normalized header name."""

    normalized_name: str
    positions: tuple[int, ...]
    raw_names: tuple[str, ...]
    internal_names: tuple[str, ...]


@dataclass(frozen=True)
class RawHeaderInspection:
    """Complete pre-pandas CSV header inspection result."""

    file_path: Path
    encoding: str
    columns: tuple[RawColumnSpec, ...]
    duplicate_groups: tuple[DuplicateColumnGroup, ...]
    fwd_header_length_positions: tuple[int, ...]
    identifier_columns: tuple[str, ...]
    label_column_internal: str | None
    feature_internal_columns: tuple[str, ...]

    @property
    def has_duplicate_fwd_header_length(self) -> bool:
        """Return True if Fwd Header Length appears more than once."""
        return len(self.fwd_header_length_positions) > 1

    @property
    def internal_names(self) -> list[str]:
        """Return unique positional internal names for pandas ingestion."""
        return [col.internal_name for col in self.columns]


def normalize_column_name(raw_name: str) -> str:
    """Normalize a raw CSV column header by stripping outer whitespace."""
    return " ".join(raw_name.strip().split())


def normalize_label_text(raw_label: str) -> str:
    """Trim surrounding whitespace from an observed raw label without altering tokens."""
    return raw_label.strip()


def classify_column_role(normalized_name: str) -> str:
    """Classify a normalized column as 'label', 'identifier', or 'feature'."""
    if normalized_name == LABEL_COLUMN_NAME:
        return "label"
    if normalized_name in IDENTIFIER_COLUMN_NAMES:
        return "identifier"
    return "feature"


def _read_raw_header_row(csv_path: Path) -> tuple[list[str], str]:
    """Read the first CSV row directly without pandas header mangling."""
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            with csv_path.open("r", encoding=encoding, newline="") as handle:
                reader = csv.reader(handle)
                header = next(reader, None)
                if header is None or len(header) == 0:
                    raise ValueError(f"CSV file has no header row: {csv_path}")
                return header, encoding
        except UnicodeDecodeError:
            continue
    raise UnicodeDecodeError("csv", b"", 0, 1, f"Unable to decode CSV header: {csv_path}")


def inspect_csv_header(csv_path: Path) -> RawHeaderInspection:
    """Inspect raw CSV header positions, duplicates, and column roles before pandas runs."""
    raw_headers, encoding = _read_raw_header_row(csv_path)

    columns: list[RawColumnSpec] = []
    positions_by_norm: dict[str, list[int]] = defaultdict(list)

    for idx, raw_name in enumerate(raw_headers):
        norm_name = normalize_column_name(raw_name)
        role = classify_column_role(norm_name)
        internal_name = f"col_{idx:03d}__{norm_name}"
        columns.append(
            RawColumnSpec(
                position=idx,
                raw_name=raw_name,
                normalized_name=norm_name,
                internal_name=internal_name,
                role=role,
            )
        )
        positions_by_norm[norm_name].append(idx)

    duplicate_groups: list[DuplicateColumnGroup] = []
    for norm_name, pos_list in positions_by_norm.items():
        if len(pos_list) > 1:
            duplicate_groups.append(
                DuplicateColumnGroup(
                    normalized_name=norm_name,
                    positions=tuple(pos_list),
                    raw_names=tuple(columns[p].raw_name for p in pos_list),
                    internal_names=tuple(columns[p].internal_name for p in pos_list),
                )
            )

    fwd_positions = tuple(positions_by_norm.get(FWD_HEADER_LENGTH_NAME, []))
    identifier_cols = tuple(col.internal_name for col in columns if col.role == "identifier")
    label_cols = [col.internal_name for col in columns if col.role == "label"]
    if len(label_cols) > 1:
        raise ValueError(f"Expected at most 1 Label column in {csv_path}, found {len(label_cols)}.")

    feature_cols = tuple(col.internal_name for col in columns if col.role == "feature")

    return RawHeaderInspection(
        file_path=csv_path,
        encoding=encoding,
        columns=tuple(columns),
        duplicate_groups=tuple(duplicate_groups),
        fwd_header_length_positions=fwd_positions,
        identifier_columns=identifier_cols,
        label_column_internal=label_cols[0] if label_cols else None,
        feature_internal_columns=feature_cols,
    )


def map_label_series(
    raw_labels: list[str],
    mapping_cfg: LabelMappingConfig,
) -> dict[str, dict[str, int]]:
    """Aggregate observed raw labels, 15-class, 9-family, and unmapped counts.

    Never drops or guesses unmapped records: every observed string is counted.
    """
    observed_counts: dict[str, int] = defaultdict(int)
    class_15_counts: dict[str, int] = defaultdict(int)
    family_9_counts: dict[str, int] = defaultdict(int)
    unmapped_counts: dict[str, int] = defaultdict(int)

    for raw in raw_labels:
        raw_str = str(raw)
        observed_counts[raw_str] += 1
        try:
            label_15, label_9 = mapping_cfg.map_raw_label(raw_str)
        except KeyError:
            unmapped_counts[raw_str] += 1
        else:
            class_15_counts[label_15] += 1
            family_9_counts[label_9] += 1

    return {
        "observed_raw": dict(observed_counts),
        "canonical_15": dict(class_15_counts),
        "family_9": dict(family_9_counts),
        "unmapped_raw": dict(unmapped_counts),
    }
