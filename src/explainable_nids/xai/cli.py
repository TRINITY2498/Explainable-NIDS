"""Standalone M4 CLI entry point (keeps M1-M3 CLI untouched)."""

from __future__ import annotations

import argparse
from pathlib import Path

from explainable_nids.config import load_label_mapping_config, load_paths_config
from explainable_nids.models.trainer import SUPPORTED_MODELS
from explainable_nids.preprocessing.split import SUPPORTED_SPLIT_TASKS
from explainable_nids.xai.explainer import (
    DEFAULT_BACKGROUND_SAMPLES,
    DEFAULT_EXPLAIN_INSTANCES,
    DEFAULT_LIME_NUM_SAMPLES,
    DEFAULT_MLP_BACKGROUND_SAMPLES,
    DEFAULT_PERTURBATION_SCALE,
    run_all_saved_models_xai,
    validate_completed_xai_output,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="explainable-nids-xai",
        description="Milestone M4 Explainable AI (SHAP, LIME, additivity, agreement, stability) CLI.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    explain_p = subparsers.add_parser(
        "explain",
        help="Run bounded SHAP, LIME, additivity, Jaccard, and stability checks on saved models.",
    )
    explain_p.add_argument("--processed-dir", type=Path, default=None)
    explain_p.add_argument("--splits-dir", type=Path, default=None)
    explain_p.add_argument("--models-dir", type=Path, default=None)
    explain_p.add_argument("--xai-dir", type=Path, default=None)
    explain_p.add_argument("--output-dir", type=Path, default=None)
    explain_p.add_argument(
        "--target-column",
        choices=(*SUPPORTED_SPLIT_TASKS.keys(), "both"),
        default="both",
    )
    explain_p.add_argument(
        "--models",
        nargs="+",
        choices=(*SUPPORTED_MODELS, "all"),
        default=["all"],
    )
    explain_p.add_argument("--explain-instances", type=int, default=DEFAULT_EXPLAIN_INSTANCES)
    explain_p.add_argument("--background-samples", type=int, default=DEFAULT_BACKGROUND_SAMPLES)
    explain_p.add_argument("--mlp-background-samples", type=int, default=DEFAULT_MLP_BACKGROUND_SAMPLES)
    explain_p.add_argument("--lime-num-samples", type=int, default=DEFAULT_LIME_NUM_SAMPLES)
    explain_p.add_argument("--perturbation-scale", type=float, default=DEFAULT_PERTURBATION_SCALE)
    explain_p.add_argument("--random-state", type=int, default=42)
    explain_p.add_argument("--chunk-size", type=int, default=50_000)
    explain_p.add_argument("--sampling-interval", type=float, default=0.25)
    explain_p.add_argument("--min-available-ram-mb", type=float, default=256.0)

    val_p = subparsers.add_parser("validate-xai", help="Validate saved M4 XAI manifests and checksums.")
    val_p.add_argument("--xai-dir", type=Path, default=None)
    val_p.add_argument("--target-column", choices=(*SUPPORTED_SPLIT_TASKS.keys(), "both"), default="both")
    val_p.add_argument("--models", nargs="+", choices=(*SUPPORTED_MODELS, "all"), default=["all"])
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    paths_cfg = load_paths_config()
    mapping_cfg = load_label_mapping_config(repo_root=paths_cfg.root)
    targets = ("label_9", "label_15") if args.target_column == "both" else (args.target_column,)
    selected_models = SUPPORTED_MODELS if "all" in args.models else tuple(dict.fromkeys(args.models))

    if args.command == "explain":
        aggregate = run_all_saved_models_xai(
            processed_dir=args.processed_dir or paths_cfg.processed_dir,
            splits_dir=args.splits_dir or (paths_cfg.artifacts_dir / "splits"),
            models_dir=args.models_dir or (paths_cfg.artifacts_dir / "models"),
            xai_root_dir=args.xai_dir or (paths_cfg.artifacts_dir / "xai"),
            mapping_cfg=mapping_cfg,
            targets=targets,
            model_keys=selected_models,
            explain_instances=args.explain_instances,
            background_samples=args.background_samples,
            mlp_background_samples=args.mlp_background_samples,
            lime_num_samples=args.lime_num_samples,
            perturbation_scale=args.perturbation_scale,
            random_state=args.random_state,
            chunk_size=args.chunk_size,
            sampling_interval_sec=args.sampling_interval,
            min_available_ram_mb=args.min_available_ram_mb,
            reports_tables_dir=args.output_dir or paths_cfg.reports_tables_dir,
        )
        for res in aggregate["results"]:
            add = res["additivity"]
            add_str = (
                f"{add['status']}({add['max_abs_residual_predicted_class']:.2e})"
                if add.get("available")
                else "unavailable"
            )
            print(
                f"XAI ({res['target_column']} / {res['model_key']}): run_id={res['xai_run_id']}, "
                f"explained={res['explained_instance_count']}, additivity={add_str}, "
                f"j5={res['jaccard_agreement']['mean_jaccard_at_5']}, "
                f"j10={res['jaccard_agreement']['mean_jaccard_at_10']}, "
                f"lime_seed_j5={res['stability']['lime_multi_seed']['mean_jaccard_at_5']}, "
                f"shap_pert_j5={res['stability']['perturbation']['shap_mean_jaccard_at_5']}, "
                f"peak RSS={res['memory_usage']['peak_rss_mb']} MiB, elapsed={res['execution_time_sec']}s."
            )
        if aggregate["incomplete"]:
            for err in aggregate["incomplete"]:
                print(f"INCOMPLETE ({err['target_column']} / {err['model_key']}): {err['error']}")
            return 1
        return 0

    if args.command == "validate-xai":
        xai_root = args.xai_dir or (paths_cfg.artifacts_dir / "xai")
        for tcol in targets:
            for mkey in selected_models:
                manifest = validate_completed_xai_output(xai_root / tcol / mkey)
                print(f"XAI valid ({tcol} / {mkey}): run_id={manifest['xai_run_id']}.")
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
