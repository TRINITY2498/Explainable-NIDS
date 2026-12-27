"""Repository layer reading and validating verified M1-M4 files without arbitrary path access."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from explainable_nids.config import ProjectPaths, load_paths_config
from explainable_nids.data.clean import validate_completed_cleaning_output
from explainable_nids.data.schema import sha256_file
from explainable_nids.models.trainer import SUPPORTED_MODELS, validate_completed_model_output
from explainable_nids.preprocessing.split import SUPPORTED_SPLIT_TASKS, validate_completed_split_output
from explainable_nids.xai.explainer import validate_completed_xai_output

MAX_REPORT_PREVIEW_BYTES = 262_144


class ArtifactUnavailableError(RuntimeError):
    """Raised when a required M1-M4 report or artifact is missing or invalid."""


class UnknownAllowlistedReportError(KeyError):
    """Raised when a report ID or format is outside the strict allowlist."""


@dataclass(frozen=True)
class AllowlistedReportSpec:
    id: str
    category: str
    title: str
    milestone: str
    status: str
    status_label: str
    description: str
    files: dict[str, str]  # format -> repo-relative POSIX path


ALLOWLISTED_REPORTS: tuple[AllowlistedReportSpec, ...] = (
    AllowlistedReportSpec(
        id="audit-report",
        category="audit",
        title="CICIDS2017 Full-Dataset Audit Report",
        milestone="M1B",
        status="completed",
        status_label="Verified on Disk",
        description=(
            "Canonical provenance, two-concept duplicate detection (0 collisions), "
            "±inf/NaN counts, and psutil RSS."
        ),
        files={
            "md": "reports/tables/data_audit_report.md",
            "json": "reports/tables/data_audit_report.json",
        },
    ),
    AllowlistedReportSpec(
        id="cleaning-summary",
        category="cleaning",
        title="Streaming float32 Cleaning Summary & Manifest",
        milestone="M1C",
        status="completed",
        status_label="Verified on Disk",
        description=(
            "Row-preserving float32 Parquet export, disjoint 4-group schema contract, "
            "and precision loss stats."
        ),
        files={
            "md": "reports/tables/cleaning_summary.md",
            "json": "reports/tables/cleaning_summary.json",
        },
    ),
    AllowlistedReportSpec(
        id="split-label-9",
        category="split",
        title="Stratified 80:20 Split Summary (label_9)",
        milestone="M2A",
        status="completed",
        status_label="Verified on Disk",
        description="Deterministic 9-family split manifest with rare-class preservation and 0 row overlap.",
        files={
            "md": "reports/tables/split_label_9_summary.md",
            "json": "reports/tables/split_label_9_summary.json",
        },
    ),
    AllowlistedReportSpec(
        id="split-label-15",
        category="split",
        title="Stratified 80:20 Split Summary (label_15)",
        milestone="M2A",
        status="completed",
        status_label="Verified on Disk",
        description="Deterministic 15-class split manifest with rare-class preservation and 0 row overlap.",
        files={
            "md": "reports/tables/split_label_15_summary.md",
            "json": "reports/tables/split_label_15_summary.json",
        },
    ),
    AllowlistedReportSpec(
        id="model-comparison-label-9",
        category="experiment",
        title="RF vs. XGBoost vs. MLP Subset Comparison (label_9)",
        milestone="M3",
        status="info",
        status_label="Class-Capped Subset",
        description="Class-capped (2,000 train / 500 test max/class) 9-family model evaluation summary.",
        files={
            "md": "reports/tables/model_comparison_label_9.md",
            "json": "reports/tables/model_comparison_label_9.json",
        },
    ),
    AllowlistedReportSpec(
        id="model-comparison-label-15",
        category="experiment",
        title="RF vs. XGBoost vs. MLP Subset Comparison (label_15)",
        milestone="M3",
        status="info",
        status_label="Class-Capped Subset",
        description="Class-capped (2,000 train / 500 test max/class) 15-class model evaluation summary.",
        files={
            "md": "reports/tables/model_comparison_label_15.md",
            "json": "reports/tables/model_comparison_label_15.json",
        },
    ),
    AllowlistedReportSpec(
        id="xai-quality-summary",
        category="experiment",
        title="Aggregate M4 XAI Quality, Additivity & Stability Summary",
        milestone="M4",
        status="info",
        status_label="Bounded XAI (6/6)",
        description=(
            "TreeSHAP/PermutationSHAP + LIME cross-checks, TreeSHAP additivity residuals, "
            "Jaccard@5/@10, and perturbation stability."
        ),
        files={
            "md": "reports/tables/xai_quality_summary.md",
            "json": "reports/tables/xai_quality_summary.json",
        },
    ),
    AllowlistedReportSpec(
        id="demo-runbook",
        category="split",
        title="Live Academic Demonstration Runbook",
        milestone="M1–M4",
        status="completed",
        status_label="Documentation",
        description="Step-by-step verification commands, expected figures, and explicit limitations.",
        files={
            "md": "docs/demo_runbook.md",
        },
    ),
)

ALLOWLISTED_REPORT_MAP: dict[str, AllowlistedReportSpec] = {
    spec.id: spec for spec in ALLOWLISTED_REPORTS
}


class VerifiedArtifactRepository:
    """Safe repository reading validated M1-M4 reports and artifacts under repo_root."""

    def __init__(self, repo_root: Path | None = None) -> None:
        self.paths: ProjectPaths = load_paths_config(repo_root=repo_root)
        self.root: Path = self.paths.root.resolve()
        self._validation_cache: dict[tuple[str, str, str], dict[str, Any]] = {}

    def _resolve_repo_relpath(self, relpath: str) -> Path:
        candidate = (self.root / relpath).resolve()
        try:
            candidate.relative_to(self.root)
        except ValueError as exc:
            raise ArtifactUnavailableError(f"Resolved path escapes repository root: {relpath!r}") from exc
        return candidate

    def read_json_relpath(self, relpath: str) -> dict[str, Any]:
        target = self._resolve_repo_relpath(relpath)
        if not target.is_file():
            raise ArtifactUnavailableError(f"Missing required JSON artifact: {relpath}")
        try:
            data = json.loads(target.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ArtifactUnavailableError(f"Invalid JSON in {relpath}: {exc}") from exc
        if not isinstance(data, dict):
            raise ArtifactUnavailableError(f"Expected JSON object in {relpath}")
        return data

    def read_report_text(
        self,
        spec: AllowlistedReportSpec,
        fmt: str,
        max_bytes: int = MAX_REPORT_PREVIEW_BYTES,
    ) -> tuple[str, Path, int, bool]:
        if fmt not in spec.files:
            raise UnknownAllowlistedReportError(
                f"Format {fmt!r} is not available for report {spec.id!r}; available={list(spec.files)}."
            )
        relpath = spec.files[fmt]
        target = self._resolve_repo_relpath(relpath)
        if not target.is_file():
            raise ArtifactUnavailableError(f"Report file missing on disk: {relpath}")

        size_bytes = int(target.stat().st_size)
        with target.open("rb") as handle:
            raw = handle.read(max_bytes)
        truncated = size_bytes > max_bytes
        text = raw.decode("utf-8", errors="replace")
        return text, target, size_bytes, truncated

    def validate_cleaning(self) -> tuple[dict[str, Any], dict[str, Any]]:
        try:
            pointer = self.read_json_relpath("data/processed/CURRENT_RUN.json")
            key = ("clean", str(pointer.get("active_run_id")), str(pointer.get("manifest_sha256")))
            manifest = self._validation_cache.get(key)
            if manifest is None:
                manifest = validate_completed_cleaning_output(self.paths.processed_dir)
                self._validation_cache[key] = manifest
            return manifest, pointer
        except Exception as exc:
            raise ArtifactUnavailableError(f"Cleaning output validation failed: {exc}") from exc

    def validate_split(self, target_column: str) -> dict[str, Any]:
        if target_column not in SUPPORTED_SPLIT_TASKS:
            raise ValueError(f"Invalid formulation: {target_column!r}")
        split_dir = self.paths.artifacts_dir / "splits" / target_column
        try:
            pointer = self.read_json_relpath(f"artifacts/splits/{target_column}/CURRENT_SPLIT.json")
            key = (
                f"split:{target_column}",
                str(pointer.get("active_split_run_id")),
                str(pointer.get("manifest_sha256")),
            )
            cached = self._validation_cache.get(key)
            if cached is not None:
                return cached
            manifest = validate_completed_split_output(split_dir, processed_dir=self.paths.processed_dir)
            self._validation_cache[key] = manifest
            return manifest
        except Exception as exc:
            raise ArtifactUnavailableError(
                f"Split validation failed for {target_column}: {exc}"
            ) from exc

    def validate_model(self, target_column: str, model_key: str) -> dict[str, Any]:
        if target_column not in SUPPORTED_SPLIT_TASKS or model_key not in SUPPORTED_MODELS:
            raise ValueError(f"Invalid target/model: {target_column!r}/{model_key!r}")
        model_dir = self.paths.artifacts_dir / "models" / target_column / model_key
        try:
            pointer = self.read_json_relpath(
                f"artifacts/models/{target_column}/{model_key}/CURRENT_MODEL.json"
            )
            key = (
                f"model:{target_column}:{model_key}",
                str(pointer.get("active_model_run_id")),
                str(pointer.get("manifest_sha256")),
            )
            cached = self._validation_cache.get(key)
            if cached is not None:
                return cached
            manifest = validate_completed_model_output(model_dir)
            self._validation_cache[key] = manifest
            return manifest
        except Exception as exc:
            raise ArtifactUnavailableError(
                f"Model validation failed for {target_column}/{model_key}: {exc}"
            ) from exc

    def validate_xai(self, target_column: str, model_key: str) -> dict[str, Any]:
        if target_column not in SUPPORTED_SPLIT_TASKS or model_key not in SUPPORTED_MODELS:
            raise ValueError(f"Invalid target/model: {target_column!r}/{model_key!r}")
        xai_dir = self.paths.artifacts_dir / "xai" / target_column / model_key
        try:
            pointer = self.read_json_relpath(f"artifacts/xai/{target_column}/{model_key}/CURRENT_XAI.json")
            key = (
                f"xai:{target_column}:{model_key}",
                str(pointer.get("active_xai_run_id")),
                str(pointer.get("manifest_sha256")),
            )
            cached = self._validation_cache.get(key)
            if cached is not None:
                return cached
            manifest = validate_completed_xai_output(xai_dir)
            self._validation_cache[key] = manifest
            return manifest
        except Exception as exc:
            raise ArtifactUnavailableError(
                f"XAI validation failed for {target_column}/{model_key}: {exc}"
            ) from exc

    def check_dashboard_snapshot_status(self) -> dict[str, str]:
        """Detect missing, invalid, or outdated dashboard snapshot relative to live artifacts."""
        rel_snapshot = "dashboard/src/data/verifiedSnapshot.json"
        snap_path = self._resolve_repo_relpath(rel_snapshot)
        if not snap_path.is_file():
            return {
                "status": "missing",
                "message": (
                    "Dashboard local snapshot is missing. Run 'npm run sync-snapshot' inside dashboard/ "
                    "to regenerate verifiedSnapshot.json."
                ),
                "path": rel_snapshot,
            }
        try:
            snap = json.loads(snap_path.read_text(encoding="utf-8"))
            clean_ptr = self.read_json_relpath("data/processed/CURRENT_RUN.json")
            if snap.get("cleaning", {}).get("manifestSha256") != clean_ptr.get("manifest_sha256"):
                return {
                    "status": "outdated",
                    "message": "Dashboard snapshot cleaning SHA-256 differs from live CURRENT_RUN.json.",
                    "path": rel_snapshot,
                }
            for tc in ("label_9", "label_15"):
                split_ptr = self.read_json_relpath(f"artifacts/splits/{tc}/CURRENT_SPLIT.json")
                if snap.get("splits", {}).get(tc, {}).get("splitRunId") != split_ptr.get(
                    "active_split_run_id"
                ):
                    return {
                        "status": "outdated",
                        "message": f"Dashboard snapshot {tc} splitRunId differs from live CURRENT_SPLIT.json.",
                        "path": rel_snapshot,
                    }
                for mk in SUPPORTED_MODELS:
                    m_ptr = self.read_json_relpath(f"artifacts/models/{tc}/{mk}/CURRENT_MODEL.json")
                    snap_models = snap.get("modelComparisons", {}).get(tc, {}).get("models", [])
                    match_m = next((m for m in snap_models if m.get("model_key") == mk), None)
                    if not match_m or match_m.get("model_run_id") != m_ptr.get("active_model_run_id"):
                        return {
                            "status": "outdated",
                            "message": f"Dashboard snapshot model {tc}/{mk} differs from live CURRENT_MODEL.json.",
                            "path": rel_snapshot,
                        }
                    x_ptr = self.read_json_relpath(f"artifacts/xai/{tc}/{mk}/CURRENT_XAI.json")
                    snap_xai = snap.get("xai", {}).get("entries", [])
                    match_x = next(
                        (e for e in snap_xai if e.get("targetColumn") == tc and e.get("modelKey") == mk),
                        None,
                    )
                    if not match_x or match_x.get("xaiRunId") != x_ptr.get("active_xai_run_id"):
                        return {
                            "status": "outdated",
                            "message": f"Dashboard snapshot XAI {tc}/{mk} differs from live CURRENT_XAI.json.",
                            "path": rel_snapshot,
                        }
        except ArtifactUnavailableError as exc:
            return {
                "status": "outdated",
                "message": f"Snapshot comparison against live artifacts failed: {exc}",
                "path": rel_snapshot,
            }
        except Exception as exc:
            return {
                "status": "invalid",
                "message": f"Dashboard snapshot JSON is invalid or malformed: {exc}",
                "path": rel_snapshot,
            }

        return {
            "status": "current",
            "message": "Dashboard verifiedSnapshot.json matches live M1-M4 artifacts on disk.",
            "path": rel_snapshot,
        }

    def get_report_checksum_and_size(self, spec: AllowlistedReportSpec) -> tuple[dict[str, int], dict[str, str], bool]:
        sizes: dict[str, int] = {}
        checksums: dict[str, str] = {}
        all_exist = True
        for fmt, relpath in spec.files.items():
            path = self._resolve_repo_relpath(relpath)
            if path.is_file():
                sizes[fmt] = int(path.stat().st_size)
                checksums[fmt] = sha256_file(path)
            else:
                all_exist = False
        return sizes, checksums, all_exist
