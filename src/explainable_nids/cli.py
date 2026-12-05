"""CLI entry point for Explainable-NIDS (Milestone 1: audit & clean)."""

from __future__ import annotations

import argparse
from pathlib import Path

from explainable_nids.config import load_label_mapping_config, load_paths_config
from explainable_nids.data.audit import run_dataset_audit
from explainable_nids.data.clean import run_dataset_cleaning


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
    return parser


def main(argv: list[str] | None = None) -> int:
    """Execute the requested CLI subcommand."""
    parser = build_parser()
    args = parser.parse_args(argv)

    paths_cfg = load_paths_config()
    mapping_cfg = load_label_mapping_config(repo_root=paths_cfg.root)
    raw_dir = args.raw_dir or paths_cfg.raw_dir
    output_dir = args.output_dir or paths_cfg.reports_tables_dir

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

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
