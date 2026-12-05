"""Minimal CLI entry point for Explainable-NIDS (Milestone 1B: audit only)."""

from __future__ import annotations

import argparse
from pathlib import Path

from explainable_nids.config import load_label_mapping_config, load_paths_config
from explainable_nids.data.audit import run_dataset_audit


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
    audit_parser.add_argument(
        "--raw-dir",
        type=Path,
        default=None,
        help="Directory containing canonical CICIDS2017 CSVs (defaults to configs/paths.yaml).",
    )
    audit_parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for JSON/Markdown audit reports (defaults to reports/tables).",
    )
    audit_parser.add_argument(
        "--chunk-size",
        type=int,
        default=100_000,
        help="Rows per CSV chunk (default: 100000).",
    )
    audit_parser.add_argument(
        "--sampling-interval",
        type=float,
        default=0.25,
        help="psutil RSS sampling interval in seconds (default: 0.25).",
    )
    audit_parser.add_argument(
        "--min-available-ram-mb",
        type=float,
        default=256.0,
        help="Minimum available host RAM (MiB) required before starting audit (default: 256.0).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Execute the requested CLI subcommand."""
    parser = build_parser()
    args = parser.parse_args(argv)

    paths_cfg = load_paths_config()
    mapping_cfg = load_label_mapping_config(repo_root=paths_cfg.root)

    if args.command == "audit":
        raw_dir = args.raw_dir or paths_cfg.raw_dir
        output_dir = args.output_dir or paths_cfg.reports_tables_dir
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

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
