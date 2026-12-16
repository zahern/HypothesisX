"""Grouped data splitting and the initial ``Experiment.run()`` facade.

Only the NumPy MNL contract is implemented. The split assigns whole groups from
``ExperimentConfig.group_column`` to one partition, so no respondent appears in
more than one partition. ``Experiment.run()`` translates the validated settings
to the existing ``MultinomialLogit`` estimator and fits the training rows only.
"""
from __future__ import annotations

import json
import platform
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .experiment_config import ExperimentConfig
from .multinomial_logit import MultinomialLogit


_MNL_METHODS = {"slsqp": "slsqp", "bfgs": "bfgs", "l-bfgs-b": "L-BFGS-B"}
_MANIFEST_PACKAGES = ("SearchLibrium", "numpy", "scipy", "pandas")


@dataclass(frozen=True)
class ExperimentSplit:
    """Row positions and group labels for the three partitions."""

    train_idx: np.ndarray
    validation_idx: np.ndarray
    test_idx: np.ndarray
    train_groups: tuple[Any, ...]
    validation_groups: tuple[Any, ...]
    test_groups: tuple[Any, ...]


@dataclass(frozen=True)
class ExperimentResult:
    """Result of ``Experiment.run()``."""

    config: ExperimentConfig
    model: MultinomialLogit
    split: ExperimentSplit
    manifest: dict[str, Any]


def _package_version(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        if name == "SearchLibrium":
            version_file = Path(__file__).with_name("version.txt")
            try:
                return version_file.read_text(encoding="utf-8").strip() or "unknown"
            except OSError:
                pass
        return "unknown"


def build_run_manifest(config: ExperimentConfig) -> dict[str, Any]:
    """Return a JSON-serialisable manifest for an experiment run.

    The manifest records the configuration and runtime versions only. It does
    not copy any experiment data.
    """
    if not isinstance(config, ExperimentConfig):
        raise TypeError("config must be an ExperimentConfig")
    config_payload = config.to_dict()
    config_payload["utility_variables"] = list(config.utility_variables)
    return {
        "config": config_payload,
        "package_versions": {
            name: _package_version(name) for name in _MANIFEST_PACKAGES
        },
        "python_version": platform.python_version(),
    }


def _write_manifest(manifest: dict[str, Any], path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def grouped_split(data: pd.DataFrame, config: ExperimentConfig) -> ExperimentSplit:
    """Split rows by whole ``config.group_column`` values.

    The unique groups are sorted, shuffled with ``config.random_seed`` and cut
    into test, validation and training groups. Every row of a group stays in
    exactly one partition, and the three partitions cover all rows.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")
    if not isinstance(config, ExperimentConfig):
        raise TypeError("config must be an ExperimentConfig")
    group_column = config.group_column
    if group_column not in data.columns:
        raise ValueError(f"group column {group_column!r} is not in the data")
    groups = data[group_column]
    if groups.isna().any():
        raise ValueError(f"group column {group_column!r} contains missing values")
    unique_groups = list(pd.unique(groups))
    try:
        unique_groups = sorted(unique_groups)
    except TypeError as exc:
        raise ValueError("group column values must be mutually comparable") from exc
    n_groups = len(unique_groups)
    if n_groups < 3:
        raise ValueError("grouped split needs at least 3 groups")
    n_test = max(1, int(round(config.test_fraction * n_groups)))
    n_validation = max(1, int(round(config.validation_fraction * n_groups)))
    while n_test + n_validation > n_groups - 1:
        if n_validation >= n_test and n_validation > 1:
            n_validation -= 1
        elif n_test > 1:
            n_test -= 1
        else:
            raise ValueError(
                "not enough groups for non-empty train, validation and test splits"
            )
    order = np.random.default_rng(config.random_seed).permutation(n_groups)
    test_groups = [unique_groups[i] for i in order[:n_test]]
    validation_groups = [unique_groups[i] for i in order[n_test:n_test + n_validation]]
    train_groups = [unique_groups[i] for i in order[n_test + n_validation:]]
    group_values = groups.to_numpy()

    def _rows(selected: list[Any]) -> np.ndarray:
        return np.flatnonzero(np.isin(group_values, selected))

    return ExperimentSplit(
        train_idx=_rows(train_groups),
        validation_idx=_rows(validation_groups),
        test_idx=_rows(test_groups),
        train_groups=tuple(train_groups),
        validation_groups=tuple(validation_groups),
        test_groups=tuple(test_groups),
    )


class Experiment:
    """Run one validated experiment configuration against long-format data."""

    def __init__(self, config: ExperimentConfig, data: pd.DataFrame | None = None):
        if not isinstance(config, ExperimentConfig):
            raise TypeError("config must be an ExperimentConfig")
        if data is not None and not isinstance(data, pd.DataFrame):
            raise TypeError("data must be a pandas DataFrame")
        self.config = config
        self.data = data

    def run(
        self,
        data: pd.DataFrame | None = None,
        manifest_path: str | Path | None = None,
    ) -> ExperimentResult:
        config = self.config
        config.validate_execution_support()
        frame = self.data if data is None else data
        if not isinstance(frame, pd.DataFrame):
            raise TypeError("data must be a pandas DataFrame")
        case_column = self._validate_data(frame)
        X_all, y_all, alts_all, ids_all, avail_all = self._mnl_frame_arrays(
            frame, case_column,
        )
        split = grouped_split(frame, config)
        train_idx = split.train_idx
        X = X_all[train_idx]
        y = y_all[train_idx]
        alts = alts_all[train_idx]
        ids = ids_all[train_idx]
        avail = None if avail_all is None else avail_all[train_idx]
        model = MultinomialLogit(_jax=False)
        model.setup(
            X=X,
            y=y,
            varnames=list(config.utility_variables),
            alts=alts,
            ids=ids,
            isvars=[],
            transvars=[],
            avail=avail,
            fit_intercept=config.fit_intercept,
            maxiter=config.max_iterations,
            method=_MNL_METHODS[config.optimizer],
            scipy_optimisation=True,
            l1_penalty=0.0,
            l2_penalty=0.0,
            ftol=1e-6,
            gtol=1e-6,
            return_grad=True,
            return_hess=True,
        )
        model.fit()
        manifest = build_run_manifest(config)
        if manifest_path is not None:
            _write_manifest(manifest, manifest_path)
        return ExperimentResult(
            config=config, model=model, split=split, manifest=manifest,
        )

    def _validate_data(self, frame: pd.DataFrame) -> str:
        config = self.config
        if not config.utility_variables:
            raise ValueError("utility_variables must name at least one data column")
        required = [
            config.group_column,
            config.choice_column,
            config.alternative_column,
            *config.utility_variables,
        ]
        if config.choice_id_column is not None:
            required.append(config.choice_id_column)
        if config.availability_column is not None:
            required.append(config.availability_column)
        missing = [name for name in dict.fromkeys(required) if name not in frame.columns]
        if missing:
            raise ValueError(f"data is missing required column(s): {missing}")
        if frame.empty:
            raise ValueError("data is empty")
        case_column = config.choice_id_column or config.group_column
        for name in (
            config.group_column,
            config.choice_column,
            config.alternative_column,
            case_column,
        ):
            if frame[name].isna().any():
                raise ValueError(f"column {name!r} contains missing values")
        cases_per_group = frame[[case_column, config.group_column]].drop_duplicates()
        duplicated_cases = cases_per_group[case_column].duplicated()
        if duplicated_cases.any():
            bad = cases_per_group.loc[duplicated_cases, case_column].iloc[0]
            raise ValueError(
                f"choice situation {bad!r} appears in more than one group; "
                "a choice situation must belong to one group"
            )
        return case_column

    def _mnl_frame_arrays(self, frame: pd.DataFrame, case_column: str):
        config = self.config
        choice_raw = frame[config.choice_column]
        if pd.api.types.is_bool_dtype(choice_raw):
            chosen = choice_raw.astype(float).to_numpy()
        else:
            numeric = pd.to_numeric(choice_raw, errors="coerce")
            values = set(numeric.dropna().unique().tolist())
            if numeric.isna().any() or not values <= {0.0, 1.0}:
                raise ValueError(
                    f"choice column {config.choice_column!r} must contain boolean or 0/1 values"
                )
            chosen = numeric.astype(float).to_numpy()
        case_codes, uniques = pd.factorize(frame[case_column], sort=False)
        block_starts = np.r_[0, np.flatnonzero(case_codes[1:] != case_codes[:-1]) + 1]
        if len(block_starts) != len(uniques):
            raise ValueError(
                "rows for each choice situation must form one contiguous block"
            )
        block_ends = np.r_[block_starts[1:], len(frame)]
        lengths = block_ends - block_starts
        n_alternatives = int(lengths[0])
        if np.any(lengths != n_alternatives):
            raise ValueError(
                "each choice situation must have the same number of alternatives"
            )
        if n_alternatives < 2:
            raise ValueError("each choice situation needs at least two alternatives")
        alt_values = frame[config.alternative_column].to_numpy()
        first_alts = set(alt_values[block_starts[0]:block_ends[0]].tolist())
        for start, end in zip(block_starts[1:], block_ends[1:]):
            if set(alt_values[start:end].tolist()) != first_alts:
                raise ValueError(
                    "each choice situation must contain the same set of alternatives"
                )
        n_cases = len(uniques)
        case_of_row = np.repeat(np.arange(n_cases), n_alternatives)
        chosen_per_case = np.bincount(case_of_row, weights=chosen, minlength=n_cases)
        if np.any(chosen_per_case != 1.0):
            raise ValueError(
                "each choice situation must have exactly one chosen alternative"
            )
        try:
            X = frame[list(config.utility_variables)].to_numpy(dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("utility_variables must contain numeric columns") from exc
        if not np.all(np.isfinite(X)):
            raise ValueError("utility_variables must contain only finite values")
        avail = None
        if config.availability_column is not None:
            avail_raw = pd.to_numeric(frame[config.availability_column], errors="coerce")
            avail_values = set(avail_raw.dropna().unique().tolist())
            if avail_raw.isna().any() or not avail_values <= {0.0, 1.0}:
                raise ValueError(
                    f"availability column {config.availability_column!r} must contain 0/1 values"
                )
            avail = avail_raw.astype(float).to_numpy()
            if np.any((chosen > 0) & (avail <= 0)):
                raise ValueError("chosen alternative must be available")
            available_per_case = np.bincount(case_of_row, weights=avail, minlength=n_cases)
            if np.any(available_per_case <= 0):
                raise ValueError(
                    "each choice situation needs at least one available alternative"
                )
        return X, chosen, alt_values, frame[case_column].to_numpy(), avail
