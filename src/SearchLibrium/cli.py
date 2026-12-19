"""Console entry point for running SearchLibrium experiments.

The ``searchlibrium`` command loads a validated JSON or YAML configuration,
reads a CSV dataset in long format, and runs ``Experiment.run()``.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from .experiment import Experiment
from .experiment_config import ExperimentConfig


def _load_config(path: Path) -> ExperimentConfig:
    suffix = path.suffix.lower()
    if suffix in {".yaml", ".yml"}:
        return ExperimentConfig.from_yaml(path)
    if suffix == ".json":
        return ExperimentConfig.from_json(path)
    raise ValueError(
        f"unsupported configuration file type {path.suffix!r}; "
        "use .json, .yaml or .yml"
    )


def _run_command(args: argparse.Namespace) -> int:
    config = _load_config(Path(args.config))
    data = pd.read_csv(args.data)
    result = Experiment(config, data).run(manifest_path=args.manifest)
    print(f"status: {result.status}")
    artifact = result.manifest.get("artifacts", {}).get("run")
    if artifact:
        print(f"artifact: {artifact}")
    if args.manifest:
        print(f"manifest: {args.manifest}")
    return 0 if result.status == "success" else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="searchlibrium",
        description="Run a validated SearchLibrium experiment from a config file.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser(
        "run", help="Run an experiment from a JSON or YAML config file."
    )
    run_parser.add_argument("config", help="Path to the JSON or YAML config file.")
    run_parser.add_argument(
        "--data", required=True, help="Path to the long-format CSV data file."
    )
    run_parser.add_argument(
        "--manifest", help="Optional path to write the run manifest JSON file."
    )
    run_parser.set_defaults(func=_run_command)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
