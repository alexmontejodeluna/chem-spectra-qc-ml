"""CLI entrypoint for running the chemometrics preprocessing ablation benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .models import run_ablation_benchmark
from .plotting import render_spectra_dashboard


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="chem-spectra-qc",
        description="FTIR/XRD chemometrics preprocessing ablation & PCA quality-control benchmark",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p_run = sub.add_parser("run", help="Run unseen-instrument ablation benchmark and generate dashboard")
    p_run.add_argument("--output-dir", type=Path, default=Path("outputs"))
    p_run.add_argument("--chart-path", type=Path, default=Path("assets/spectra_qc_overview.png"))

    args = parser.parse_args()
    if args.command == "run":
        args.output_dir.mkdir(parents=True, exist_ok=True)
        report = run_ablation_benchmark(seed=42)
        render_spectra_dashboard(report, output_path=args.chart_path)

        summary = {
            "dataset_summary": report["dataset_summary"],
            "ablation": report["ablation"],
            "chart": str(args.chart_path),
        }
        (args.output_dir / "ablation_report.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
