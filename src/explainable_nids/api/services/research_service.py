"""Business logic orchestrating verified M1-M4 read-only queries for FastAPI routes."""

from __future__ import annotations

from typing import Any

from explainable_nids.api.repository import (
    ALLOWLISTED_REPORTS,
    ALLOWLISTED_REPORT_MAP,
    AllowlistedReportSpec,
    ArtifactUnavailableError,
    UnknownAllowlistedReportError,
    VerifiedArtifactRepository,
)
from explainable_nids.memory import get_host_memory
from explainable_nids.models.trainer import SUPPORTED_MODELS
from explainable_nids.preprocessing.split import SUPPORTED_SPLIT_TASKS


class InvalidRequestParameterError(ValueError):
    """Raised when an instance index or query parameter falls outside valid bounds."""


class ResearchApiService:
    """Validates and aggregates verified M1-M4 reports and artifacts cleanly."""

    def __init__(self, repo: VerifiedArtifactRepository) -> None:
        self.repo = repo

    def get_health(self) -> dict[str, Any]:
        errors: list[str] = []
        cleaning_valid = False
        cleaning_run_id: str | None = None
        try:
            _, clean_ptr = self.repo.validate_cleaning()
            cleaning_valid = True
            cleaning_run_id = str(clean_ptr.get("active_run_id"))
        except ArtifactUnavailableError as exc:
            errors.append(str(exc))

        splits_valid: dict[str, bool] = {}
        for tc in ("label_9", "label_15"):
            try:
                self.repo.validate_split(tc)
                splits_valid[tc] = True
            except ArtifactUnavailableError as exc:
                splits_valid[tc] = False
                errors.append(str(exc))

        models_valid_count = 0
        xai_valid_count = 0
        for tc in ("label_9", "label_15"):
            for mk in SUPPORTED_MODELS:
                try:
                    self.repo.validate_model(tc, mk)
                    models_valid_count += 1
                except ArtifactUnavailableError as exc:
                    errors.append(str(exc))
                try:
                    self.repo.validate_xai(tc, mk)
                    xai_valid_count += 1
                except ArtifactUnavailableError as exc:
                    errors.append(str(exc))

        snapshot = self.repo.check_dashboard_snapshot_status()
        host_mem = get_host_memory()
        overall_ok = (
            cleaning_valid
            and all(splits_valid.values())
            and models_valid_count == 6
            and xai_valid_count == 6
        )

        return {
            "service_name": "Local Explainable-NIDS Research Backend",
            "mode": "offline_research_api",
            "live_monitoring_enabled": False,
            "status": "ok" if overall_ok else "degraded",
            "artifacts": {
                "cleaning_valid": cleaning_valid,
                "cleaning_run_id": cleaning_run_id,
                "splits_valid": splits_valid,
                "models_valid_count": models_valid_count,
                "models_expected_count": 6,
                "xai_valid_count": xai_valid_count,
                "xai_expected_count": 6,
                "errors": errors,
            },
            "snapshot": snapshot,
            "host_memory": {
                "total_mb": host_mem.total_mb,
                "available_mb": host_mem.available_mb,
                "percent_used": host_mem.percent_used,
            },
        }

    def get_overview(self) -> dict[str, Any]:
        audit = self.repo.read_json_relpath("reports/tables/data_audit_report.json")
        clean = self.repo.read_json_relpath("reports/tables/cleaning_summary.json")
        _, clean_ptr = self.repo.validate_cleaning()

        splits_info: dict[str, dict[str, Any]] = {}
        for tc in ("label_9", "label_15"):
            sp_manifest = self.repo.validate_split(tc)
            sp_summary = self.repo.read_json_relpath(f"reports/tables/split_{tc}_summary.json")
            splits_info[tc] = {
                "split_run_id": sp_manifest["split_run_id"],
                "row_counts": sp_summary["row_counts"],
                "rare_classes": sp_summary["rare_classes"],
                "peak_rss_mb": sp_summary["memory_usage"]["peak_rss_mb"],
            }

        models_completed = 0
        xai_completed = 0
        for tc in ("label_9", "label_15"):
            for mk in SUPPORTED_MODELS:
                try:
                    self.repo.validate_model(tc, mk)
                    models_completed += 1
                except ArtifactUnavailableError:
                    pass
                try:
                    self.repo.validate_xai(tc, mk)
                    xai_completed += 1
                except ArtifactUnavailableError:
                    pass

        total_rows = int(audit["dataset_summary"]["total_rows"])
        file_count = int(audit["dataset_summary"]["file_count"])
        feature_count = len(clean["schema"]["model_feature_columns"])
        overflow_count = int(clean["float32_conversion"]["total_overflow_count"])

        stages = [
            {
                "id": "m1",
                "milestone": "M1A–M1C",
                "title": "Full-Dataset Audit & float32 Parquet Cleaning",
                "summary": (
                    f"Verified {total_rows:,} CICIDS2017 rows across {file_count} CSVs "
                    f"({clean_ptr['active_run_id']}, {audit['labels']['total_unmapped_rows']} "
                    f"unmapped labels, {overflow_count} float32 overflows)."
                ),
                "status": "completed",
                "status_label": "Full Dataset Validated",
            },
            {
                "id": "m2a",
                "milestone": "M2A",
                "title": "Deterministic Stratified 80:20 Baseline Splits",
                "summary": (
                    f"Validated label_15 ({splits_info['label_15']['split_run_id']}) & "
                    f"label_9 ({splits_info['label_9']['split_run_id']}): "
                    f"{splits_info['label_15']['row_counts']['train_rows']:,} train / "
                    f"{splits_info['label_15']['row_counts']['test_rows']:,} test, 0 row-lineage overlap."
                ),
                "status": "completed",
                "status_label": "Full Dataset Validated",
            },
            {
                "id": "m2b",
                "milestone": "M2B",
                "title": "Leakage-Safe Tree & MLP Preprocessing Pipelines",
                "summary": (
                    "Implemented and verified on synthetic fixtures + M1C schema checks. "
                    "Full-scale 2,264,594-row real-data preprocessing fit & duplicate-group "
                    "leakage analysis remain pending (864.88 MiB available RAM during verification)."
                ),
                "status": "pending",
                "status_label": "Partially Validated",
            },
            {
                "id": "m3",
                "milestone": "M3",
                "title": "RF, XGBoost & MLP Training & Evaluation (Subset)",
                "summary": (
                    f"Verified {models_completed}/6 saved models trained on deterministic "
                    "class-capped subsets (2,000 train / 500 test max/class; MLP convergence "
                    "warning at max_iter=50). Not uncapped full-dataset benchmarks."
                ),
                "status": "info",
                "status_label": f"Subset Executed ({models_completed}/6)",
            },
            {
                "id": "m4",
                "milestone": "M4",
                "title": "TreeSHAP, PermutationSHAP, LIME & Quality Suite",
                "summary": (
                    f"Verified {xai_completed}/6 bounded XAI runs (5 test instances/model-task): "
                    "TreeSHAP additivity passed, MLP marked unavailable, SHAP-LIME Jaccard & "
                    "stability metrics recorded."
                ),
                "status": "info",
                "status_label": f"Bounded XAI ({xai_completed}/6)",
            },
        ]

        limitations = [
            "M2B full-scale preprocessing fitting on 2,264,594 real training rows remains pending (864.88 MiB available RAM during verification); zero row-lineage overlap does not verify duplicate-feature-group separation.",
            "M3 model evaluations use deterministic class-capped subsets (2,000 train / 500 test max/class; rare classes preserved 100%) and both MLP runs emit ConvergenceWarning at max_iter=50.",
            "M4 explanations and quality metrics cover 5 test instances per model/task; SHAP-LIME Jaccard@5 agreement is low (0.0722-0.2079); MLP TreeSHAP additivity is unavailable.",
            "Offline research API serving verified M1-M4 artifacts only (no live packet capture or real-time detection).",
        ]

        return {
            "service_name": "Local Explainable-NIDS Research Backend",
            "canonical_release": str(audit["provenance"]["canonical_release"]),
            "active_cleaning_run_id": str(clean_ptr["active_run_id"]),
            "audited_rows": total_rows,
            "cleaned_rows": int(clean["row_counts"]["total_cleaned_features_rows"]),
            "file_count": file_count,
            "unmapped_labels": int(audit["labels"]["total_unmapped_rows"]),
            "model_feature_count": feature_count,
            "float32_overflows": overflow_count,
            "splits": splits_info,
            "models_completed": models_completed,
            "models_expected": 6,
            "xai_completed": xai_completed,
            "xai_expected": 6,
            "pipeline_stages": stages,
            "schema_groups": clean["schema"],
            "limitations": limitations,
            "snapshot": self.repo.check_dashboard_snapshot_status(),
        }

    def get_dataset_summary(self) -> dict[str, Any]:
        audit = self.repo.read_json_relpath("reports/tables/data_audit_report.json")
        clean = self.repo.read_json_relpath("reports/tables/cleaning_summary.json")
        _, clean_ptr = self.repo.validate_cleaning()

        ds = audit["dataset_summary"]
        dup = audit["duplicates"]
        raw_g = dup["exact_raw_record_duplicates"]["global"]
        feat_match_g = dup["model_feature_vector_duplicates"]["matching_label_duplicates"]["global"]
        feat_conf_g = dup["model_feature_vector_duplicates"]["conflicting_label_feature_groups"]["global"]

        return {
            "canonical_release": str(audit["provenance"]["canonical_release"]),
            "cleaning_run_id": str(clean_ptr["active_run_id"]),
            "cleaning_manifest_sha256": str(clean_ptr["manifest_sha256"]),
            "file_count": int(ds["file_count"]),
            "chunk_size": int(ds["chunk_size"]),
            "total_raw_rows": int(ds["total_rows"]),
            "total_cleaned_feature_rows": int(clean["row_counts"]["total_cleaned_features_rows"]),
            "total_cleaned_metadata_rows": int(clean["row_counts"]["total_cleaned_metadata_rows"]),
            "total_unmapped_rows": int(audit["labels"]["total_unmapped_rows"]),
            "model_feature_count": len(clean["schema"]["model_feature_columns"]),
            "any_fwd_header_length_discrepancy": bool(ds["any_fwd_header_length_discrepancy"]),
            "columns_with_inf": list(ds["columns_with_inf"]),
            "columns_with_nan_before_inf": list(ds["columns_with_nan_before_inf"]),
            "columns_with_negative_values": list(ds["columns_with_negative_values"]),
            "constant_feature_candidates": list(ds["constant_feature_candidates"]),
            "missing_and_inf": clean["missing_and_inf_summary"],
            "float32_conversion": {
                "total_overflow_count": clean["float32_conversion"]["total_overflow_count"],
                "total_underflow_to_zero_count": clean["float32_conversion"]["total_underflow_to_zero_count"],
                "global_max_abs_precision_loss": clean["float32_conversion"]["global_max_abs_precision_loss"],
                "global_max_rel_precision_loss": clean["float32_conversion"]["global_max_rel_precision_loss"],
            },
            "duplicates": {
                "exact_raw_global": raw_g,
                "feature_matching_global": feat_match_g,
                "feature_conflicting_global": {
                    "conflicting_groups": feat_conf_g["conflicting_groups"],
                    "conflicting_rows": feat_conf_g["conflicting_rows"],
                },
            },
            "audit_memory_usage": audit["memory_usage"],
            "cleaning_memory_usage": clean["memory_usage"],
        }

    def get_dataset_files(self) -> dict[str, Any]:
        audit = self.repo.read_json_relpath("reports/tables/data_audit_report.json")
        clean = self.repo.read_json_relpath("reports/tables/cleaning_summary.json")
        _, clean_ptr = self.repo.validate_cleaning()

        clean_map = {f["filename"]: f for f in clean["files"]}
        items: list[dict[str, Any]] = []
        for af in audit["files"]:
            cf = clean_map.get(af["filename"])
            items.append(
                {
                    "filename": af["filename"],
                    "encoding": af["encoding"],
                    "file_size_bytes": int(af["file_size_bytes"]),
                    "row_count": int(af["row_count"]),
                    "column_count": int(af["column_count"]),
                    "fwd_header_length_identical": bool(af["fwd_header_length_check"]["is_identical"]),
                    "fwd_header_positions": [int(p) for p in af["fwd_header_length_check"]["positions"]],
                    "raw_duplicate_groups_file": int(
                        af["exact_raw_record_duplicates"]["within_file"]["duplicate_groups"]
                    ),
                    "raw_excess_rows_file": int(
                        af["exact_raw_record_duplicates"]["within_file"]["excess_duplicate_rows"]
                    ),
                    "source_file_id": int(cf["source_file_id"]) if cf else None,
                    "cleaned_feature_rows": int(cf["cleaned_features_row_count"]) if cf else None,
                    "cleaned_metadata_rows": int(cf["cleaned_metadata_row_count"]) if cf else None,
                }
            )
        return {
            "cleaning_run_id": str(clean_ptr["active_run_id"]),
            "file_count": len(items),
            "files": items,
        }

    def get_dataset_labels(self, formulation: str) -> dict[str, Any]:
        if formulation not in SUPPORTED_SPLIT_TASKS:
            raise InvalidRequestParameterError(f"Unsupported formulation: {formulation!r}")
        audit = self.repo.read_json_relpath("reports/tables/data_audit_report.json")
        split = self.repo.read_json_relpath(f"reports/tables/split_{formulation}_summary.json")
        raw_counts = (
            audit["labels"]["canonical_15"]
            if formulation == "label_15"
            else audit["labels"]["family_9"]
        )
        dist = split["class_distribution"]
        rows = []
        for label, count in sorted(raw_counts.items(), key=lambda kv: -int(kv[1])):
            sp = dist.get(label, {})
            rows.append(
                {
                    "label": label,
                    "count": int(count),
                    "train_count": int(sp["train"]) if "train" in sp else None,
                    "test_count": int(sp["test"]) if "test" in sp else None,
                    "dataset_share": float(sp["dataset_share"]) if "dataset_share" in sp else None,
                    "is_rare_class": int(count) < 100,
                }
            )
        return {
            "formulation": formulation,
            "total_rows": int(audit["dataset_summary"]["total_rows"]),
            "split_run_id": str(split["split_run_id"]),
            "rare_classes": list(split["rare_classes"]),
            "labels": rows,
        }

    def get_splits(self, formulation: str) -> dict[str, Any]:
        manifest = self.repo.validate_split(formulation)
        return {
            **manifest,
            "target_column": str(manifest["split_parameters"]["target_column"]),
            "limitation_note": (
                "Zero (source_file_id, source_row_number) overlap verifies row-level separation only; "
                "duplicate-feature-group leakage and temporal/session burst proximity across train and "
                "test remain pending sensitivity analysis."
            ),
        }

    def _load_model_pair(self, formulation: str, model_key: str) -> tuple[dict[str, Any], dict[str, Any]]:
        self.repo.validate_model(formulation, model_key)
        meta = self.repo.read_json_relpath(f"artifacts/models/{formulation}/{model_key}/model_metadata.json")
        ev = self.repo.read_json_relpath(f"artifacts/models/{formulation}/{model_key}/evaluation.json")
        return meta, ev

    def get_models(self, formulation: str) -> dict[str, Any]:
        comp = self.repo.read_json_relpath(f"reports/tables/model_comparison_{formulation}.json")
        enriched: list[dict[str, Any]] = []
        for row in comp["models"]:
            mk = str(row["model_key"])
            meta, _ = self._load_model_pair(formulation, mk)
            enriched.append(
                {
                    **row,
                    "input_feature_count": int(meta["input_feature_count"]),
                    "selected_feature_count": int(meta["selected_feature_count"]),
                    "removed_zero_variance_features": list(meta["removed_zero_variance_features"]),
                }
            )
        return {
            "target_column": comp["target_column"],
            "dataset_run_id": comp["dataset_run_id"],
            "split_run_id": comp["split_run_id"],
            "sampling_mode": comp["sampling_mode"],
            "train_cap_per_class": comp["train_cap_per_class"],
            "test_cap_per_class": comp["test_cap_per_class"],
            "train_row_count": comp["train_row_count"],
            "test_row_count": comp["test_row_count"],
            "methodology_note": comp["methodology_note"],
            "models": enriched,
        }

    def get_model_detail(self, formulation: str, model_key: str) -> dict[str, Any]:
        meta, ev = self._load_model_pair(formulation, model_key)
        train_cfg = self.repo.read_json_relpath(
            f"artifacts/models/{formulation}/{model_key}/training_config.json"
        )
        cls_dist = self.repo.read_json_relpath(
            f"artifacts/models/{formulation}/{model_key}/class_distributions.json"
        )
        return {
            "model_key": model_key,
            "model_display_name": meta["model_display_name"],
            "model_run_id": meta["model_run_id"],
            "target_column": formulation,
            "dataset_run_id": meta["dataset_run_id"],
            "split_run_id": meta["split_run_id"],
            "sampling_mode": meta["sampling_mode"],
            "methodology_note": ev["methodology_note"],
            "accuracy": ev["accuracy"],
            "macro_f1": ev["macro_f1"],
            "weighted_f1": ev["weighted_f1"],
            "benign_far": ev["benign_far"],
            "benign_false_alarms": ev["benign_false_alarms"],
            "benign_support": ev["benign_support"],
            "macro_one_vs_rest_fpr": ev["macro_one_vs_rest_fpr"],
            "fit_time_sec": meta["fit_time_sec"],
            "predict_time_sec": meta["predict_time_sec"],
            "peak_rss_mb": meta["memory_usage"]["peak_rss_mb"],
            "input_feature_count": int(meta["input_feature_count"]),
            "selected_feature_count": int(meta["selected_feature_count"]),
            "selected_features": list(meta["selected_features"]),
            "removed_zero_variance_features": list(meta["removed_zero_variance_features"]),
            "training_config": train_cfg,
            "per_class": ev["per_class"],
            "class_distributions": cls_dist,
        }

    def get_confusion_matrix(self, formulation: str, model_key: str) -> dict[str, Any]:
        meta, ev = self._load_model_pair(formulation, model_key)
        return {
            "model_key": model_key,
            "model_display_name": meta["model_display_name"],
            "model_run_id": meta["model_run_id"],
            "target_column": formulation,
            "sampling_mode": ev["sampling_mode"],
            "total_test_samples": ev["total_test_samples"],
            "labels": ev["confusion_matrix_labels"],
            "matrix": ev["confusion_matrix"],
            "methodology_note": ev["methodology_note"],
        }

    def get_xai_explorer(
        self,
        formulation: str,
        model_key: str,
        instance_index: int,
    ) -> dict[str, Any]:
        self.repo.validate_xai(formulation, model_key)
        base = f"artifacts/xai/{formulation}/{model_key}"
        summary = self.repo.read_json_relpath(f"{base}/xai_summary.json")
        shap_local = self.repo.read_json_relpath(f"{base}/shap_local_explanations.json")
        lime_local = self.repo.read_json_relpath(f"{base}/lime_local_explanations.json")
        jaccard = self.repo.read_json_relpath(f"{base}/jaccard_agreement.json")

        shap_instances = shap_local["instances"]
        if instance_index < 0 or instance_index >= len(shap_instances):
            raise InvalidRequestParameterError(
                f"instance={instance_index} is out of valid range [0, {len(shap_instances) - 1}]."
            )

        jac_by_idx = {int(item["instance_index"]): item for item in jaccard["per_instance"]}
        available_headers = [
            {
                "instance_index": int(inst["instance_index"]),
                "source_file_id": int(inst["source_file_id"]),
                "source_row_number": int(inst["source_row_number"]),
                "true_label": str(inst["true_label"]),
                "predicted_label": str(inst["predicted_label"]),
                "predicted_probability": float(inst["predicted_probability"]),
            }
            for inst in shap_instances
        ]

        s_inst = shap_instances[instance_index]
        l_inst = lime_local["instances"][instance_index]
        j_inst = jac_by_idx[int(s_inst["instance_index"])]

        selected_payload = {
            "instance_index": int(s_inst["instance_index"]),
            "source_file_id": int(s_inst["source_file_id"]),
            "source_row_number": int(s_inst["source_row_number"]),
            "true_label": s_inst["true_label"],
            "predicted_label": s_inst["predicted_label"],
            "predicted_probability": s_inst["predicted_probability"],
            "expected_base_value": s_inst["expected_base_value"],
            "shap_top_features": s_inst["top_features"],
            "lime_top_features": l_inst["top_features"],
            "jaccard_at_5": j_inst["jaccard_at_5"],
            "jaccard_at_10": j_inst["jaccard_at_10"],
            "overlap_5": j_inst["overlap_5"],
            "overlap_10": j_inst["overlap_10"],
        }

        return {
            "xai_run_id": summary["xai_run_id"],
            "model_run_id": summary["model_run_id"],
            "model_key": summary["model_key"],
            "model_display_name": summary["model_display_name"],
            "target_column": summary["target_column"],
            "sampling_mode": summary["sampling_mode"],
            "explanation_scope": summary["explanation_scope"],
            "explained_instance_count": summary["explained_instance_count"],
            "background_sample_count": summary["background_sample_count"],
            "mlp_background_sample_count": summary["mlp_background_sample_count"],
            "lime_num_samples": summary["lime_num_samples"],
            "retained_feature_count": summary["retained_feature_count"],
            "shap_method": summary["shap_method"],
            "additivity": summary["additivity"],
            "jaccard_agreement": summary["jaccard_agreement"],
            "top_global_features": summary["top_global_features"],
            "available_instances": available_headers,
            "selected_instance_index": instance_index,
            "selected_instance": selected_payload,
            "peak_rss_mb": summary["memory_usage"]["peak_rss_mb"],
            "execution_time_sec": summary["execution_time_sec"],
        }

    def get_xai_quality(self, formulation: str, model_key: str | None = None) -> dict[str, Any]:
        agg = self.repo.read_json_relpath("reports/tables/xai_quality_summary.json")
        all_entries: list[dict[str, Any]] = []
        for item in agg["results"]:
            tc = str(item["target_column"])
            mk = str(item["model_key"])
            self.repo.validate_xai(tc, mk)
            all_entries.append(
                {
                    "xai_run_id": item["xai_run_id"],
                    "model_run_id": item["model_run_id"],
                    "model_key": mk,
                    "model_display_name": item["model_display_name"],
                    "target_column": tc,
                    "explained_instance_count": item["explained_instance_count"],
                    "shap_method": item["shap_method"],
                    "additivity": item["additivity"],
                    "jaccard_agreement": item["jaccard_agreement"],
                    "stability": item["stability"],
                    "per_class_summary": item["per_class_summary"],
                    "peak_rss_mb": item["memory_usage"]["peak_rss_mb"],
                    "execution_time_sec": item["execution_time_sec"],
                }
            )

        filtered = [e for e in all_entries if e["target_column"] == formulation]
        if model_key is not None and not any(e["model_key"] == model_key for e in filtered):
            raise ArtifactUnavailableError(
                f"XAI quality entry missing for formulation={formulation!r}, model={model_key!r}."
            )

        return {
            "formulation": formulation,
            "focused_model": model_key,
            "scope": agg["scope"],
            "completed_count": agg["completed_count"],
            "requested_count": agg["requested_count"],
            "entries_for_formulation": filtered,
            "all_entries": all_entries,
        }

    def _build_report_summary(self, spec: AllowlistedReportSpec) -> dict[str, Any]:
        _, _, exists = self.repo.get_report_checksum_and_size(spec)
        primary_path = spec.files.get("md") or next(iter(spec.files.values()))
        facts = [f"Milestone {spec.milestone} · formats: {', '.join(spec.files.keys()).upper()}"]
        if not exists:
            facts.append("One or more files missing on disk")
        return {
            "id": spec.id,
            "category": spec.category,
            "title": spec.title,
            "repository_path": primary_path,
            "available_formats": list(spec.files.keys()),
            "milestone": spec.milestone,
            "status": spec.status if exists else "disconnected",
            "status_label": spec.status_label if exists else "Missing on Disk",
            "description": spec.description,
            "key_facts": facts,
            "exists_on_disk": exists,
        }

    def list_reports(self, category: str) -> dict[str, Any]:
        specs = (
            ALLOWLISTED_REPORTS
            if category == "all"
            else tuple(s for s in ALLOWLISTED_REPORTS if s.category == category)
        )
        items = [self._build_report_summary(s) for s in specs]
        return {
            "category": category,
            "total_count": len(items),
            "artifacts": items,
        }

    def get_report_detail(self, artifact_id: str) -> dict[str, Any]:
        spec = ALLOWLISTED_REPORT_MAP.get(artifact_id)
        if spec is None:
            raise UnknownAllowlistedReportError(f"Unknown or disallowed report artifact ID: {artifact_id!r}")
        summary = self._build_report_summary(spec)
        sizes, checksums, _ = self.repo.get_report_checksum_and_size(spec)
        return {
            **summary,
            "file_sizes_bytes": sizes,
            "sha256_checksums": checksums,
        }

    def get_report_content(self, artifact_id: str, fmt: str) -> dict[str, Any]:
        spec = ALLOWLISTED_REPORT_MAP.get(artifact_id)
        if spec is None:
            raise UnknownAllowlistedReportError(f"Unknown or disallowed report artifact ID: {artifact_id!r}")
        content, _, size_bytes, truncated = self.repo.read_report_text(spec, fmt)
        return {
            "id": spec.id,
            "title": spec.title,
            "format": fmt,
            "repository_path": spec.files[fmt],
            "size_bytes": size_bytes,
            "truncated": truncated,
            "content": content,
        }
