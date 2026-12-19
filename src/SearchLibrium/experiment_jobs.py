"""Run one experiment candidate job and write PBS job scripts.

PBS scripts call ``python -m SearchLibrium.experiment_jobs`` with one
candidate config, the long-format data file and optional site files.
"""
from __future__ import annotations

import argparse
import json
import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import pandas as pd

from .experiment import Experiment, _safe_artifact_stem
from .experiment_config import ExperimentConfig


@dataclass(frozen=True)
class PbsJob:
    """Paths for one generated candidate PBS job."""

    name: str
    config_path: Path
    manifest_path: Path
    script_path: Path


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    """Load one experiment config from a JSON or YAML file."""
    source = Path(path)
    suffix = source.suffix.lower()
    if suffix == ".json":
        return ExperimentConfig.from_json(source)
    if suffix in (".yaml", ".yml"):
        return ExperimentConfig.from_yaml(source)
    raise ValueError("config must be a .json, .yaml or .yml file")


def _match_distance_labels(labels, ids) -> list:
    if set(labels.tolist()) == set(ids.tolist()):
        return labels.tolist()
    by_text = {str(value): value for value in ids.tolist()}
    mapped = [by_text.get(str(label)) for label in labels.tolist()]
    if (
        any(value is None for value in mapped)
        or len(set(mapped)) != len(mapped)
    ):
        raise ValueError(
            "distance matrix site ids must match site_attributes site ids"
        )
    return mapped


def run_experiment_job(
    config_path: str | Path,
    data_path: str | Path,
    *,
    site_attributes_path: str | Path | None = None,
    site_distances_path: str | Path | None = None,
    manifest_path: str | Path | None = None,
):
    """Run one candidate job and return its :class:`ExperimentResult`."""
    config = load_experiment_config(config_path)
    data = pd.read_csv(data_path)
    site_attributes = (
        None if site_attributes_path is None
        else pd.read_csv(site_attributes_path)
    )
    site_distances = (
        None if site_distances_path is None
        else pd.read_csv(site_distances_path, index_col=0)
    )
    if site_attributes is not None and site_distances is not None:
        if config.site_id_column is None:
            ids = site_attributes.index.to_series()
        elif config.site_id_column in site_attributes.columns:
            ids = site_attributes[config.site_id_column]
        else:
            ids = None
        if ids is not None:
            site_distances.index = _match_distance_labels(
                site_distances.index, ids,
            )
            site_distances.columns = _match_distance_labels(
                site_distances.columns, ids,
            )
    return Experiment(
        config, data,
        site_attributes=site_attributes,
        site_distances=site_distances,
    ).run(manifest_path=manifest_path)


def _job_command(python_executable, config_path, data_path, manifest_path,
                 site_attributes_path, site_distances_path) -> list[str]:
    command = [
        str(python_executable), "-u", "-m", "SearchLibrium.experiment_jobs",
        "--config", str(config_path),
        "--data", str(data_path),
        "--manifest", str(manifest_path),
    ]
    if site_attributes_path is not None:
        command.extend(["--site-attributes", str(site_attributes_path)])
    if site_distances_path is not None:
        command.extend(["--site-distances", str(site_distances_path)])
    return command


def _pbs_script(
    job_name: str,
    command: Sequence[str],
    *,
    walltime: str,
    ncpus: int,
    memory: str,
) -> str:
    return "\n".join([
        "#!/bin/bash -l",
        f"#PBS -N sl_{job_name}",
        f"#PBS -l walltime={walltime}",
        f"#PBS -l select=1:ncpus={ncpus}:mem={memory}",
        "#PBS -j eo",
        "#PBS -m n",
        "",
        'cd "${PBS_O_WORKDIR:-.}"',
        "",
        shlex.join(command),
        "",
    ])


def write_pbs_candidate_jobs(
    configs: Sequence[ExperimentConfig],
    data_path: str | Path,
    work_dir: str | Path,
    *,
    site_attributes_path: str | Path | None = None,
    site_distances_path: str | Path | None = None,
    python_executable: str = "python",
    walltime: str = "04:00:00",
    ncpus: int = 1,
    memory: str = "16gb",
) -> tuple[PbsJob, ...]:
    """Write one config, manifest target and PBS script per candidate."""
    candidates = list(configs)
    if not candidates:
        raise ValueError("configs must contain at least one candidate")
    if any(
        not isinstance(candidate, ExperimentConfig)
        for candidate in candidates
    ):
        raise TypeError("configs must contain ExperimentConfig instances")
    names = [candidate.name for candidate in candidates]
    if len(set(names)) != len(names):
        raise ValueError("candidate config names must be unique")
    if (
        isinstance(ncpus, bool)
        or not isinstance(ncpus, int)
        or ncpus < 1
    ):
        raise ValueError("ncpus must be a positive integer")
    root = Path(work_dir)
    data_path = Path(data_path).resolve()
    site_attributes_path = (
        None if site_attributes_path is None
        else Path(site_attributes_path).resolve()
    )
    site_distances_path = (
        None if site_distances_path is None
        else Path(site_distances_path).resolve()
    )
    configs_dir = root / "configs"
    manifests_dir = root / "manifests"
    jobs_dir = root / "jobs"
    jobs = []
    for candidate in candidates:
        stem = _safe_artifact_stem(candidate.name)
        config_path = (configs_dir / f"{stem}.json").resolve()
        candidate.to_json(config_path)
        manifest_path = (manifests_dir / f"{stem}.json").resolve()
        script_path = (jobs_dir / f"job_{stem}.pbs").resolve()
        command = _job_command(
            python_executable, config_path, data_path, manifest_path,
            site_attributes_path, site_distances_path,
        )
        script_path.parent.mkdir(parents=True, exist_ok=True)
        script_path.write_text(
            _pbs_script(
                stem, command, walltime=walltime, ncpus=ncpus,
                memory=memory,
            ),
            encoding="utf-8",
        )
        jobs.append(PbsJob(
            name=candidate.name,
            config_path=config_path,
            manifest_path=manifest_path,
            script_path=script_path,
        ))
    return tuple(jobs)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run one SearchLibrium experiment candidate job."
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--site-attributes")
    parser.add_argument("--site-distances")
    parser.add_argument("--manifest")
    args = parser.parse_args(argv)
    result = run_experiment_job(
        args.config, args.data,
        site_attributes_path=args.site_attributes,
        site_distances_path=args.site_distances,
        manifest_path=args.manifest,
    )
    print(json.dumps({
        "name": result.config.name,
        "status": result.status,
        "selection_score": result.selection_score,
    }, sort_keys=True))
    return 0 if result.status == "success" else 1


if __name__ == "__main__":
    raise SystemExit(main())
