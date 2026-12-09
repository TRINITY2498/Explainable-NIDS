"""CLI entry point for Explainable-NIDS (M1: audit/clean, M2: split/preprocessing, M3: train/evaluate)."""

from __future__ import annotations

import argparse
from pathlib import Path

from explainable_nids.config import load_label_mapping_config, load_paths_config
from explainable_nids.data.audit import run_dataset_audit
from explainable_nids.data.clean import run_dataset_cleaning
from explainable_nids.models.sampling import DEFAULT_TEST_CAP_PER_CLASS, DEFAULT_TRAIN_CAP_PER_CLASS
from explainable_nids.models.trainer import (
    SUPPORTED_MODELS,
    evaluate_saved_model,
    run_multi_model_benchmark,
)
from explainable_nids.preprocessing.pipeline import validate_preprocessing_pipeline_contract
from explainable_nids.preprocessing.split import (
    DEFAULT_RANDOM_SEED,
    DEFAULT_TEST_SIZE,
    SUPPORTED_SPLIT_TASKS,
    run_stratified_split,
    validate_completed_split_output,
)


def _add_shared_streaming_args(subparser: argparse.ArgumentParser) -> None:
    subparser.add_argument(
        "--raw-dir",
        type=Path,
        default=None,
        help="Directory containing canonical CICIDS2017 CSVs (defaults to configs/paths.yaml).",
    )
    subparser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for JSON/Markdown summary reports (defaults to reports/tables).",
    )
    subparser.add_argument(
        "--chunk-size",
        type=int,
        default=100_000,
        help="Rows per CSV chunk (default: 100000).",
    )
    subparser.add_argument(
        "--sampling-interval",
        type=float,
        default=0.25,
        help="psutil RSS sampling interval in seconds (default: 0.25).",
    )
    subparser.add_argument(
        "--min-available-ram-mb",
        type=float,
        default=256.0,
        help="Minimum available host RAM (MiB) required before starting (default: 256.0).",
    )


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="explainable-nids",
        description="Explainable-NIDS research pipeline CLI.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    audit_parser = subparsers.add_parser(
        "audit",
        help="Run chunk-based data-quality, duplicate, label, and RSS audit on raw CSVs.",
    )
    _add_shared_streaming_args(audit_parser)

    clean_parser = subparsers.add_parser(
        "clean",
        help="Stream-clean canonical CSVs to float32 Parquet (features + metadata + manifests).",
    )
    _add_shared_streaming_args(clean_parser)
    clean_parser.add_argument(
        "--processed-dir",
        type=Path,
        default=None,
        help="Directory for cleaned Parquet outputs (defaults to data/processed).",
    )
    clean_parser.add_argument(
        "--audit-report",
        type=Path,
        default=None,
        help="Optional path to data_audit_report.json to validate before cleaning.",
    )

    split_parser = subparsers.add_parser(
        "split",
        help="Create deterministic stratified 80:20 train/test split(s) from validated Parquet.",
    )
    split_parser.add_argument(
        "--processed-dir",
        type=Path,
        default=None,
        help="Directory holding validated M1C Parquet outputs (defaults to data/processed).",
    )
    split_parser.add_argument(
        "--splits-dir",
        type=Path,
        default=None,
        help="Root directory for versioned split artifacts (defaults to artifacts/splits).",
    )
    split_parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for split summary JSON/Markdown reports (defaults to reports/tables).",
    )
    split_parser.add_argument(
        "--target-column",
        choices=(*SUPPORTED_SPLIT_TASKS.keys(), "both"),
        default="both",
        help="Target column formulation to split: label_15, label_9, or both (default: both).",
    )
    split_parser.add_argument(
        "--test-size",
        type=float,
        default=DEFAULT_TEST_SIZE,
        help=f"Test split fraction in (0, 1) (default: {DEFAULT_TEST_SIZE}).",
    )
    split_parser.add_argument(
        "--random-state",
        type=int,
        default=DEFAULT_RANDOM_SEED,
        help=f"Deterministic random seed (default: {DEFAULT_RANDOM_SEED}).",
    )
    split_parser.add_argument(
        "--chunk-size",
        type=int,
        default=100_000,
        help="Rows per Parquet batch (default: 100000).",
    )
    split_parser.add_argument(
        "--sampling-interval",
        type=float,
        default=0.25,
        help="psutil RSS sampling interval in seconds (default: 0.25).",
    )
    split_parser.add_argument(
        "--min-available-ram-mb",
        type=float,
        default=256.0,
        help="Minimum available host RAM (MiB) required before starting (default: 256.0).",
    )

    validate_split_parser = subparsers.add_parser(
        "validate-split",
        help="Validate completed split markers, checksums, row totals, and zero lineage overlap.",
    )
    validate_split_parser.add_argument(
        "--processed-dir",
        type=Path,
        default=None,
        help="Directory holding validated M1C Parquet outputs (defaults to data/processed).",
    )
    validate_split_parser.add_argument(
        "--splits-dir",
        type=Path,
        default=None,
        help="Root directory for split artifacts (defaults to artifacts/splits).",
    )
    validate_split_parser.add_argument(
        "--target-column",
        choices=(*SUPPORTED_SPLIT_TASKS.keys(), "both"),
        default="both",
        help="Target column formulation to validate (default: both).",
    )

    validate_prep_parser = subparsers.add_parser(
        "validate-preprocessing",
        help="Validate feature/target separation and leakage-safe tree/MLP preprocessing pipelines.",
    )
    validate_prep_parser.add_argument(
        "--processed-dir",
        type=Path,
        default=None,
        help="Directory holding validated M1C Parquet outputs (defaults to data/processed).",
    )
    validate_prep_parser.add_argument(
        "--splits-dir",
        type=Path,
        default=None,
        help="Optional root directory for split artifacts (defaults to artifacts/splits).",
    )
    validate_prep_parser.add_argument(
        "--target-column",
        choices=tuple(SUPPORTED_SPLIT_TASKS.keys()),
        default="label_15",
        help="Target column split to check when validating with a split directory (default: label_15).",
    )
    validate_prep_parser.add_argument(
        "--fit-train-split",
        action="store_true",
        help="Fit tree and MLP pipelines strictly on the split's training rows (memory-checked).",
    )
    validate_prep_parser.add_argument(
        "--chunk-size",
        type=int,
        default=50_000,
        help="Rows per Parquet batch when reading training split (default: 50000).",
    )
    validate_prep_parser.add_argument(
        "--sampling-interval",
        type=float,
        default=0.25,
        help="psutil RSS sampling interval in seconds (default: 0.25).",
    )
    validate_prep_parser.add_argument(
        "--min-available-ram-mb",
        type=float,
        default=256.0,
        help="Minimum available host RAM (MiB) required before starting (default: 256.0).",
    )

    train_parser = subparsers.add_parser(
        "train",
        help="Train RF, XGBoost, and/or MLP on deterministic capped or full M2 split subsets.",
    )
    train_parser.add_argument("--processed-dir", type=Path, default=None)
    train_parser.add_argument("--splits-dir", type=Path, default=None)
    train_parser.add_argument("--models-dir", type=Path, default=None)
    train_parser.add_argument("--output-dir", type=Path, default=None)
    train_parser.add_argument(
        "--target-column",
        choices=(*SUPPORTED_SPLIT_TASKS.keys(), "both"),
        default="label_9",
        help="Target column formulation to train on (default: label_9).",
    )
    train_parser.add_argument(
        "--models",
        nargs="+",
        choices=(*SUPPORTED_MODELS, "all"),
        default=["all"],
        help="Models to train: rf, xgboost, mlp, or all (default: all).",
    )
    train_parser.add_argument(
        "--train-cap-per-class",
        type=int,
        default=DEFAULT_TRAIN_CAP_PER_CLASS,
        help=f"Maximum training rows per class (0 for uncapped; default: {DEFAULT_TRAIN_CAP_PER_CLASS}).",
    )
    train_parser.add_argument(
        "--test-cap-per-class",
        type=int,
        default=DEFAULT_TEST_CAP_PER_CLASS,
        help=f"Maximum test rows per class (0 for uncapped; default: {DEFAULT_TEST_CAP_PER_CLASS}).",
    )
    train_parser.add_argument("--random-state", type=int, default=DEFAULT_RANDOM_SEED)
    train_parser.add_argument("--n-jobs", type=int, default=2)
    train_parser.add_argument("--chunk-size", type=int, default=50_000)
    train_parser.add_argument("--sampling-interval", type=float, default=0.25)
    train_parser.add_argument("--min-available-ram-mb", type=float, default=512.0)

    eval_parser = subparsers.add_parser(
        "evaluate",
        help="Verify checksums and re-evaluate a saved M3 model artifact against its split test set.",
    )
    eval_parser.add_argument("--processed-dir", type=Path, default=None)
    eval_parser.add_argument("--splits-dir", type=Path, default=None)
    eval_parser.add_argument("--models-dir", type=Path, default=None)
    eval_parser.add_argument(
        "--target-column",
        choices=tuple(SUPPORTED_SPLIT_TASKS.keys()),
        default="label_9",
    )
    eval_parser.add_argument(
        "--models",
        nargs="+",
        choices=(*SUPPORTED_MODELS, "all"),
        default=["all"],
    )
    eval_parser.add_argument("--chunk-size", type=int, default=50_000)
    eval_parser.add_argument("--min-available-ram-mb", type=float, default=256.0)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Execute the requested CLI subcommand."""
    parser = build_parser()
    args = parser.parse_args(argv)

    paths_cfg = load_paths_config()
    mapping_cfg = load_label_mapping_config(repo_root=paths_cfg.root)
    raw_dir = getattr(args, "raw_dir", None) or paths_cfg.raw_dir
    output_dir = getattr(args, "output_dir", None) or paths_cfg.reports_tables_dir

    if args.command == "audit":
        report = run_dataset_audit(
            raw_dir=raw_dir,
            mapping_cfg=mapping_cfg,
            output_dir=output_dir,
            canonical_release=paths_cfg.canonical_release,
            chunk_size=args.chunk_size,
            sampling_interval_sec=args.sampling_interval,
            min_available_ram_mb=args.min_available_ram_mb,
        )
        summary = report["dataset_summary"]
        mem = report["memory_usage"]
        print(
            f"Audit complete: {summary['file_count']} file(s), {summary['total_rows']} row(s), "
            f"peak RSS={mem['peak_rss_mb']} MiB, "
            f"unmapped={report['labels']['total_unmapped_rows']}."
        )
        return 0

    if args.command == "clean":
        processed_dir = args.processed_dir or paths_cfg.processed_dir
        default_audit = output_dir / "data_audit_report.json"
        audit_report = args.audit_report
        if audit_report is None and default_audit.is_file():
            audit_report = default_audit

        manifest = run_dataset_cleaning(
            raw_dir=raw_dir,
            processed_dir=processed_dir,
            reports_tables_dir=output_dir,
            mapping_cfg=mapping_cfg,
            canonical_release=paths_cfg.canonical_release,
            allow_mixed_releases=paths_cfg.allow_mixed_releases,
            audit_report_path=audit_report,
            chunk_size=args.chunk_size,
            sampling_interval_sec=args.sampling_interval,
            min_available_ram_mb=args.min_available_ram_mb,
        )
        rows = manifest["row_counts"]
        mem = manifest["memory_usage"]
        print(
            f"Cleaning complete: {len(manifest['files'])} file(s), "
            f"{rows['total_cleaned_features_rows']} row(s), "
            f"peak RSS={mem['peak_rss_mb']} MiB."
        )
        return 0

    if args.command == "split":
        processed_dir = args.processed_dir or paths_cfg.processed_dir
        splits_dir = args.splits_dir or (paths_cfg.artifacts_dir / "splits")
        targets = tuple(SUPPORTED_SPLIT_TASKS.keys()) if args.target_column == "both" else (args.target_column,)
        for target_col in targets:
            manifest = run_stratified_split(
                processed_dir=processed_dir,
                splits_root_dir=splits_dir,
                mapping_cfg=mapping_cfg,
                target_column=target_col,
                test_size=args.test_size,
                random_state=args.random_state,
                chunk_size=args.chunk_size,
                sampling_interval_sec=args.sampling_interval,
                min_available_ram_mb=args.min_available_ram_mb,
                reports_tables_dir=output_dir,
            )
            counts = manifest["row_counts"]
            mem = manifest["memory_usage"]
            print(
                f"Split complete ({target_col}): split_run_id={manifest['split_run_id']}, "
                f"total={counts['total_rows']}, train={counts['train_rows']}, "
                f"test={counts['test_rows']}, overlap={counts['lineage_overlap_count']}, "
                f"peak RSS={mem['peak_rss_mb']} MiB, elapsed={manifest['execution_time_sec']}s."
            )
        return 0

    if args.command == "validate-split":
        processed_dir = args.processed_dir or paths_cfg.processed_dir
        splits_dir = args.splits_dir or (paths_cfg.artifacts_dir / "splits")
        targets = tuple(SUPPORTED_SPLIT_TASKS.keys()) if args.target_column == "both" else (args.target_column,)
        for target_col in targets:
            manifest = validate_completed_split_output(
                split_task_dir=splits_dir / target_col,
                processed_dir=processed_dir,
            )
            counts = manifest["row_counts"]
            print(
                f"Split valid ({target_col}): split_run_id={manifest['split_run_id']}, "
                f"total={counts['total_rows']}, train={counts['train_rows']}, "
                f"test={counts['test_rows']}, overlap={counts['lineage_overlap_count']}."
            )
        return 0

    if args.command == "validate-preprocessing":
        processed_dir = args.processed_dir or paths_cfg.processed_dir
        splits_dir = args.splits_dir or (paths_cfg.artifacts_dir / "splits")
        candidate_split_dir = splits_dir / args.target_column
        split_task_dir = candidate_split_dir if candidate_split_dir.is_dir() else None
        report = validate_preprocessing_pipeline_contract(
            processed_dir=processed_dir,
            split_task_dir=split_task_dir,
            fit_on_train_split=args.fit_train_split,
            chunk_size=args.chunk_size,
            sampling_interval_sec=args.sampling_interval,
            min_available_ram_mb=args.min_available_ram_mb,
        )
        print(
            f"Preprocessing valid: dataset_run_id={report.dataset_run_id}, "
            f"features={report.input_feature_count}, "
            f"keep_empty_features={report.imputer_keep_empty_features_supported}, "
            f"tree_steps={list(report.tree_pipeline_steps)}, "
            f"mlp_steps={list(report.mlp_pipeline_steps)}, "
            f"fitted_on_real_split={report.fitted_on_real_train_split}, "
            f"peak RSS={report.peak_rss_mb} MiB."
        )
        return 0

    if args.command == "train":
        processed_dir = args.processed_dir or paths_cfg.processed_dir
        splits_dir = args.splits_dir or (paths_cfg.artifacts_dir / "splits")
        models_dir = args.models_dir or (paths_cfg.artifacts_dir / "models")
        targets = tuple(SUPPORTED_SPLIT_TASKS.keys()) if args.target_column == "both" else (args.target_column,)
        selected_models = SUPPORTED_MODELS if "all" in args.models else tuple(dict.fromkeys(args.models))
        train_cap = None if args.train_cap_per_class <= 0 else int(args.train_cap_per_class)
        test_cap = None if args.test_cap_per_class <= 0 else int(args.test_cap_per_class)

        for target_col in targets:
            out = run_multi_model_benchmark(
                processed_dir=processed_dir,
                split_task_dir=splits_dir / target_col,
                models_root_dir=models_dir,
                mapping_cfg=mapping_cfg,
                target_column=target_col,
                model_keys=selected_models,
                train_cap_per_class=train_cap,
                test_cap_per_class=test_cap,
                random_state=args.random_state,
                n_jobs=args.n_jobs,
                chunk_size=args.chunk_size,
                sampling_interval_sec=args.sampling_interval,
                min_available_ram_mb=args.min_available_ram_mb,
                reports_tables_dir=output_dir,
            )
            comp = out["comparison"]
            for row in comp["models"]:
                print(
                    f"Trained ({target_col} / {row['model_key']}): run_id={row['model_run_id']}, "
                    f"mode={comp['sampling_mode']}, train={comp['train_row_count']}, "
                    f"test={comp['test_row_count']}, acc={row['accuracy']:.4f}, "
                    f"macro_f1={row['macro_f1']:.4f}, weighted_f1={row['weighted_f1']:.4f}, "
                    f"benign_far={row['benign_far']:.4f}, fit={row['fit_time_sec']}s, "
                    f"peak RSS={row['peak_rss_mb']} MiB."
                )
        return 0

    if args.command == "evaluate":
        processed_dir = args.processed_dir or paths_cfg.processed_dir
        splits_dir = args.splits_dir or (paths_cfg.artifacts_dir / "splits")
        models_dir = args.models_dir or (paths_cfg.artifacts_dir / "models")
        selected_models = SUPPORTED_MODELS if "all" in args.models else tuple(dict.fromkeys(args.models))
        for model_key in selected_models:
            res = evaluate_saved_model(
                model_task_dir=models_dir / args.target_column / model_key,
                processed_dir=processed_dir,
                split_task_dir=splits_dir / args.target_column,
                mapping_cfg=mapping_cfg,
                chunk_size=args.chunk_size,
                min_available_ram_mb=args.min_available_ram_mb,
            )
            print(
                f"Evaluated ({res['target_column']} / {res['model_key']}): run_id={res['model_run_id']}, "
                f"acc={res['recomputed_accuracy']:.4f}, macro_f1={res['recomputed_macro_f1']:.4f}, "
                f"benign_far={res['recomputed_benign_far']:.4f}, "
                f"matches_stored={res['matches_stored_evaluation']}."
            )
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
