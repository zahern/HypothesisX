"""Grouped data splitting and the initial ``Experiment.run()`` facade.

Only the NumPy MNL contract is implemented. The split assigns whole groups from
``ExperimentConfig.group_column`` to one partition, so no respondent appears in
more than one partition. ``Experiment.run()`` translates the validated settings
to the existing ``MultinomialLogit`` estimator and fits the training rows only.
"""
from __future__ import annotations

import json
import math
import os
import platform
import re
from bisect import bisect_left, bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from .bi_acdc import (
    BIACDCConditionalLogit,
    BIACDCMixedLogit,
    BIACDCSearchSpace,
    BIACDCSpec,
    fitted_loglik,
    prepare_acdc2_fold,
    prepare_acdc2_frame,
    warm_start_vector,
)
from .experiment_config import BI_ACDC_FAMILIES, ExperimentConfig
from .multinomial_logit import MultinomialLogit


_MNL_METHODS = {"slsqp": "slsqp", "bfgs": "bfgs", "l-bfgs-b": "L-BFGS-B"}
_MANIFEST_PACKAGES = ("SearchLibrium", "numpy", "scipy", "pandas")
_CANDIDATE_COMPARABLE_FIELDS = (
    "selection_objective",
    "validation_method",
    "group_column",
    "choice_column",
    "alternative_column",
    "choice_id_column",
    "availability_column",
    "validation_fraction",
    "test_fraction",
    "validation_folds",
    "random_seed",
    "time_column",
    "spatial_column",
)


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
class ExperimentFoldResult:
    """One fitted fold of grouped cross-validation."""

    fold: int
    split: ExperimentSplit
    model: MultinomialLogit | BIACDCConditionalLogit
    validation_loglik: float
    validation_log_loss: float | None = None


@dataclass(frozen=True)
class ExperimentResult:
    """Result of ``Experiment.run()``.

    Holdout methods set ``model``, ``split`` and ``validation_loglik``.
    Grouped cross-validation sets ``folds`` and ``mean_validation_loglik``
    instead, leaving ``model`` and ``split`` as ``None``.
    """

    config: ExperimentConfig
    model: MultinomialLogit | BIACDCConditionalLogit | None
    split: ExperimentSplit | None
    manifest: dict[str, Any]
    validation_loglik: float | None = None
    validation_log_loss: float | None = None
    folds: tuple[ExperimentFoldResult, ...] = ()
    mean_validation_loglik: float | None = None
    selection_score: float | None = None
    selection_direction: str | None = None
    status: str = "success"


@dataclass(frozen=True)
class CandidateResult:
    """One candidate in a candidate search."""

    index: int
    name: str
    config: ExperimentConfig
    status: str
    selection_score: float | None
    selection_direction: str
    error: str | None = None
    result: ExperimentResult | None = None


@dataclass(frozen=True)
class CandidateSearchResult:
    """Ranked outcomes of ``Experiment.search_candidates()``."""

    selection_objective: str
    selection_direction: str
    candidates: tuple[CandidateResult, ...]
    best: CandidateResult | None
    history_path: str | None = None

    @property
    def status(self) -> str:
        return "success" if self.best is not None else "failed"

    @property
    def failed(self) -> tuple[CandidateResult, ...]:
        return tuple(
            candidate for candidate in self.candidates
            if candidate.status == "failed"
        )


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


def build_run_manifest(
    config: ExperimentConfig,
    artifacts: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Return a JSON-serialisable manifest for an experiment run.

    The manifest records the configuration, runtime versions, and links to
    saved run artifacts only. It does not copy any experiment data. Artifact
    links should be relative to the manifest location.
    """
    if not isinstance(config, ExperimentConfig):
        raise TypeError("config must be an ExperimentConfig")
    if artifacts is not None and not isinstance(artifacts, Mapping):
        raise TypeError("artifacts must be a mapping when provided")
    config_payload = config.to_dict()
    return {
        "config": config_payload,
        "artifacts": dict(artifacts) if artifacts else {},
        "package_versions": {
            name: _package_version(name) for name in _MANIFEST_PACKAGES
        },
        "python_version": platform.python_version(),
    }


def _write_manifest(manifest: dict[str, Any], path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(
            manifest, indent=2, sort_keys=True, allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )


def _finite_number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _safe_artifact_stem(name: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._-")
    return (stem or "experiment")[:80]


def _run_artifact_path(config: ExperimentConfig) -> Path:
    filename = f"{_safe_artifact_stem(config.name)}_run_artifact.json"
    return (Path(config.output_dir) / filename).resolve(strict=False)


def _validate_artifact_destination(
    artifact_path: Path, manifest_path: str | Path | None,
) -> None:
    if artifact_path.exists() and artifact_path.is_dir():
        raise ValueError("run artifact path points to an existing directory")
    if artifact_path.parent.exists() and not artifact_path.parent.is_dir():
        raise ValueError("run artifact parent path is not a directory")
    if manifest_path is not None:
        manifest_resolved = Path(manifest_path).resolve(strict=False)
        if manifest_resolved == artifact_path:
            raise ValueError(
                "manifest_path must differ from the run artifact path"
            )


def _model_coefficients(model: MultinomialLogit) -> dict[str, float | None]:
    names_raw = getattr(model, "coeff_names", None)
    names = [] if names_raw is None else list(names_raw)
    raw = getattr(model, "coeff_est", None)
    if raw is None:
        return {}
    try:
        values = np.asarray(raw, dtype=float).ravel().tolist()
    except (TypeError, ValueError):
        return {}
    coefficients: dict[str, float | None] = {}
    for index, value in enumerate(values):
        name = str(names[index]) if index < len(names) else f"param_{index}"
        coefficients[name] = _finite_number(value)
    return coefficients


def _model_trace(model) -> list[dict[str, Any]]:
    result = getattr(model, "result_", None)
    raw_trace = result.get("trace") if isinstance(result, Mapping) else None
    if not raw_trace:
        return []
    trace = []
    for entry in raw_trace:
        if not isinstance(entry, Mapping):
            continue
        trace.append({
            "iteration": entry.get("iteration"),
            "loglike": _finite_number(entry.get("loglike")),
        })
    return trace


def _json_safe_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            str(key): _json_safe_value(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_json_safe_value(item) for item in value]
    if isinstance(value, (bool, str)) or value is None:
        return value
    if isinstance(value, (int, np.integer)):
        return int(value)
    return _finite_number(value)


def _model_variance_boundaries(model) -> dict[str, Any] | None:
    """Return variance diagnostics for a converged model, else None."""
    if not bool(getattr(model, "converged", False)):
        return None
    result = getattr(model, "result_", None)
    if isinstance(result, Mapping) and "variance_boundaries" in result:
        cached = result.get("variance_boundaries")
        if cached is not None:
            return _json_safe_value(cached)
    method = getattr(model, "variance_diagnostics", None)
    if not callable(method):
        return None
    return _json_safe_value(method())


def _model_boundary_flag(model) -> bool | None:
    """Return True when a converged MXL fit is at a variance boundary.

    Return None when the model has no variance diagnostics or did not
    converge.
    """
    boundaries = _model_variance_boundaries(model)
    if not isinstance(boundaries, Mapping):
        return None
    return bool(boundaries.get("at_boundary", False))


def _models_boundary_flag(models: Sequence) -> bool | None:
    """Aggregate boundary flags across fitted models."""
    flags = [_model_boundary_flag(model) for model in models]
    if any(flag is True for flag in flags):
        return True
    if flags and all(flag is False for flag in flags):
        return False
    return None


def _result_boundary_flag(result) -> bool | None:
    """Return the boundary flag for a holdout or grouped-CV result."""
    if result is None:
        return None
    if result.model is not None:
        return _model_boundary_flag(result.model)
    if result.folds:
        return _models_boundary_flag(
            [fold.model for fold in result.folds]
        )
    return None


def _model_inference_status(model) -> str | None:
    result = getattr(model, "result_", None)
    if isinstance(result, dict):
        status = result.get("inference_status")
        if isinstance(status, str):
            return status
    status = getattr(model, "inference_status", None)
    if isinstance(status, str):
        return status
    return None


def _model_bic_basis(model) -> tuple[int | None, str | None]:
    result = getattr(model, "result_", None)
    if not isinstance(result, dict):
        return None, None
    size = result.get("bic_sample_size")
    basis = result.get("bic_sample_basis")
    if isinstance(size, bool) or not isinstance(size, (int, np.integer)):
        size = None
    else:
        size = int(size)
    if not isinstance(basis, str):
        basis = None
    return size, basis


def _model_diagnostics(model: MultinomialLogit) -> dict[str, Any]:
    return {
        "converged": bool(getattr(model, "converged", False)),
        "loglik": _finite_number(getattr(model, "loglik", None)),
        "aic": _finite_number(getattr(model, "aic", None)),
        "bic": _finite_number(getattr(model, "bic", None)),
        "trace": _model_trace(model),
        "variance_boundaries": _model_variance_boundaries(model),
        "inference_status": _model_inference_status(model),
    }


def _build_run_artifact(result: "ExperimentResult") -> dict[str, Any]:
    config = result.config
    holdout = None
    if result.model is not None:
        holdout = {
            "validation_loglik": _finite_number(result.validation_loglik),
            "validation_log_loss": _finite_number(result.validation_log_loss),
            "coefficients": _model_coefficients(result.model),
            "diagnostics": _model_diagnostics(result.model),
        }
    folds = []
    for fold in result.folds:
        folds.append({
            "fold": fold.fold,
            "validation_loglik": _finite_number(fold.validation_loglik),
            "validation_log_loss": _finite_number(fold.validation_log_loss),
            "coefficients": _model_coefficients(fold.model),
            "diagnostics": _model_diagnostics(fold.model),
        })
    mean_validation_log_loss = (
        _finite_number(result.validation_log_loss) if result.folds else None
    )
    return {
        "schema_version": 1,
        "config_schema_version": config.schema_version,
        "kind": "experiment_run",
        "name": config.name,
        "status": result.status,
        "validation_method": config.validation_method,
        "estimation_objective": config.estimation_objective,
        "selection_objective": config.selection_objective,
        "selection_score": _finite_number(result.selection_score),
        "selection_direction": result.selection_direction,
        "holdout": holdout,
        "folds": folds,
        "mean_validation_loglik": _finite_number(result.mean_validation_loglik),
        "mean_validation_log_loss": mean_validation_log_loss,
    }


def _candidate_trace(candidate: CandidateResult) -> list[dict[str, Any]]:
    result = candidate.result
    if result is None:
        return []
    if result.model is not None:
        return _model_trace(result.model)
    return [
        {"fold": fold.fold, "trace": _model_trace(fold.model)}
        for fold in result.folds
    ]


def _candidate_comparison_entry(candidate: CandidateResult) -> dict[str, Any]:
    result = candidate.result
    entry = {
        "index": candidate.index,
        "name": candidate.name,
        "status": candidate.status,
        "selection_score": _finite_number(candidate.selection_score),
        "selection_direction": candidate.selection_direction,
        "error": candidate.error,
        "validation_loglik": None,
        "validation_log_loss": None,
        "converged": False,
        "bic": None,
        "bic_sample_size": None,
        "bic_sample_basis": None,
        "variance_boundary": None,
        "trace": _candidate_trace(candidate),
    }
    if result is None:
        return entry
    entry["validation_loglik"] = _finite_number(result.validation_loglik)
    entry["validation_log_loss"] = _finite_number(result.validation_log_loss)
    model = result.model
    if model is not None:
        entry["converged"] = bool(getattr(model, "converged", False))
        entry["bic"] = _finite_number(getattr(model, "bic", None))
    elif result.folds:
        entry["converged"] = all(
            bool(getattr(fold.model, "converged", False))
            for fold in result.folds
        )
        bics = [getattr(fold.model, "bic", None) for fold in result.folds]
        if bics and all(bic is not None for bic in bics):
            entry["bic"] = _finite_number(
                np.mean([float(bic) for bic in bics])
            )
    if model is not None:
        size, basis = _model_bic_basis(model)
        entry["bic_sample_size"] = size
        entry["bic_sample_basis"] = basis
    elif result.folds:
        bases = [_model_bic_basis(fold.model) for fold in result.folds]
        if bases and all(pair == bases[0] for pair in bases):
            entry["bic_sample_size"], entry["bic_sample_basis"] = bases[0]
    entry["variance_boundary"] = _result_boundary_flag(result)
    return entry


def _search_artifact_path(config: ExperimentConfig) -> Path:
    filename = f"{_safe_artifact_stem(config.name)}_search_history.json"
    return (Path(config.output_dir) / filename).resolve(strict=False)


def _build_search_artifact(
    search: CandidateSearchResult,
) -> dict[str, Any]:
    best = search.best
    return {
        "schema_version": 1,
        "kind": "candidate_search",
        "status": search.status,
        "selection_objective": search.selection_objective,
        "selection_direction": search.selection_direction,
        "best": None if best is None else {
            "index": best.index,
            "name": best.name,
            "selection_score": _finite_number(best.selection_score),
        },
        "candidates": [
            _candidate_comparison_entry(candidate)
            for candidate in search.candidates
        ],
    }


def _write_artifact(artifact: dict[str, Any], path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(artifact, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _manifest_artifact_link(
    artifact_path: Path, manifest_path: str | Path | None,
) -> str:
    """Return a portable artifact link relative to the manifest location.

    When no manifest path is given, the link is relative to the current
    working directory, where an in-memory manifest is read from.
    """
    if manifest_path is None:
        manifest_dir = Path.cwd()
    else:
        manifest_dir = Path(manifest_path).resolve(strict=False).parent
    try:
        relative = os.path.relpath(artifact_path, manifest_dir)
    except ValueError:
        # Windows cannot make a relative path across different drives.
        return artifact_path.as_posix()
    return Path(relative).as_posix()


def _finalize_run(
    result: "ExperimentResult",
    artifact_path: Path | None,
    manifest_path: str | Path | None,
) -> "ExperimentResult":
    artifacts = None
    if artifact_path is not None:
        _write_artifact(_build_run_artifact(result), artifact_path)
        artifacts = {"run": _manifest_artifact_link(artifact_path, manifest_path)}
    manifest = build_run_manifest(result.config, artifacts)
    if manifest_path is not None:
        _write_manifest(manifest, manifest_path)
    return replace(result, manifest=manifest)


def _validated_groups(data: pd.DataFrame, config: ExperimentConfig):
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
    return groups.to_numpy(), unique_groups


def _indices_for_groups(group_values: np.ndarray, selected: list[Any]) -> np.ndarray:
    return np.flatnonzero(np.isin(group_values, selected))


def grouped_split(data: pd.DataFrame, config: ExperimentConfig) -> ExperimentSplit:
    """Split rows by whole ``config.group_column`` values.

    The unique groups are sorted, shuffled with ``config.random_seed`` and cut
    into test, validation and training groups. Every row of a group stays in
    exactly one partition, and the three partitions cover all rows.
    """
    group_values, unique_groups = _validated_groups(data, config)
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

    return ExperimentSplit(
        train_idx=_indices_for_groups(group_values, train_groups),
        validation_idx=_indices_for_groups(group_values, validation_groups),
        test_idx=_indices_for_groups(group_values, test_groups),
        train_groups=tuple(train_groups),
        validation_groups=tuple(validation_groups),
        test_groups=tuple(test_groups),
    )


def spatial_holdout_split(
    data: pd.DataFrame, config: ExperimentConfig,
) -> ExperimentSplit:
    """Split rows by whole ``config.spatial_column`` values.

    Spatial units are sorted, shuffled with ``config.random_seed`` and cut
    into test, validation and training units. Each group must belong to one
    spatial unit, so no spatial unit, group or choice set is split.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")
    if not isinstance(config, ExperimentConfig):
        raise TypeError("config must be an ExperimentConfig")
    if config.spatial_column is None:
        raise ValueError("spatial_column is required for spatial_holdout")
    spatial_column = config.spatial_column
    if spatial_column not in data.columns:
        raise ValueError(
            f"spatial column {spatial_column!r} is not in the data"
        )
    spatial = data[spatial_column]
    if spatial.isna().any():
        raise ValueError(
            f"spatial column {spatial_column!r} contains missing values"
        )
    group_values, _unique_groups = _validated_groups(data, config)
    group_spatial = data[[config.group_column, spatial_column]].drop_duplicates()
    spanning = group_spatial[config.group_column].duplicated()
    if spanning.any():
        bad = group_spatial.loc[spanning, config.group_column].iloc[0]
        raise ValueError(
            f"group {bad!r} belongs to more than one spatial unit"
        )
    spatial_values = spatial.to_numpy()
    unique_spatial = list(pd.unique(spatial_values))
    try:
        unique_spatial = sorted(unique_spatial)
    except TypeError as exc:
        raise ValueError(
            "spatial column values must be mutually comparable"
        ) from exc
    n_units = len(unique_spatial)
    if n_units < 3:
        raise ValueError("spatial holdout needs at least 3 spatial units")
    n_test = max(1, int(round(config.test_fraction * n_units)))
    n_validation = max(1, int(round(config.validation_fraction * n_units)))
    while n_test + n_validation > n_units - 1:
        if n_validation >= n_test and n_validation > 1:
            n_validation -= 1
        elif n_test > 1:
            n_test -= 1
        else:
            raise ValueError(
                "not enough spatial units for non-empty train, validation "
                "and test splits"
            )
    order = np.random.default_rng(config.random_seed).permutation(n_units)
    test_units = [unique_spatial[i] for i in order[:n_test]]
    validation_units = [
        unique_spatial[i] for i in order[n_test:n_test + n_validation]
    ]
    train_units = [
        unique_spatial[i] for i in order[n_test + n_validation:]
    ]
    train_idx = _indices_for_groups(spatial_values, train_units)
    validation_idx = _indices_for_groups(spatial_values, validation_units)
    test_idx = _indices_for_groups(spatial_values, test_units)
    return ExperimentSplit(
        train_idx=train_idx,
        validation_idx=validation_idx,
        test_idx=test_idx,
        train_groups=tuple(pd.unique(group_values[train_idx])),
        validation_groups=tuple(pd.unique(group_values[validation_idx])),
        test_groups=tuple(pd.unique(group_values[test_idx])),
    )


def grouped_cv_splits(
    data: pd.DataFrame, config: ExperimentConfig,
) -> tuple[ExperimentSplit, ...]:
    """Create grouped cross-validation folds with a held-out test set.

    Test groups are reserved first using ``config.test_fraction``. The other
    groups are shuffled with ``config.random_seed`` and divided into
    ``config.validation_folds`` folds. Each fold validates on one whole fold
    and trains on the remaining non-test groups. The test groups stay outside
    training and validation in every fold.
    """
    group_values, unique_groups = _validated_groups(data, config)
    n_groups = len(unique_groups)
    n_test = max(1, int(round(config.test_fraction * n_groups)))
    n_folds = config.validation_folds
    n_pool = n_groups - n_test
    if n_pool < n_folds + 1:
        raise ValueError(
            f"grouped_cv needs at least {n_folds + 1} non-test groups for "
            f"{n_folds} folds with non-empty training folds; only "
            f"{n_pool} remain after reserving {n_test} test group(s)"
        )
    order = np.random.default_rng(config.random_seed).permutation(n_groups)
    shuffled = [unique_groups[i] for i in order]
    test_groups = shuffled[:n_test]
    pool = shuffled[n_test:]
    test_idx = _indices_for_groups(group_values, test_groups)
    test_groups_tuple = tuple(test_groups)
    splits = []
    for fold_positions in np.array_split(np.arange(len(pool)), n_folds):
        validation_positions = set(fold_positions.tolist())
        validation_groups = [pool[i] for i in fold_positions]
        train_groups = [
            group for i, group in enumerate(pool)
            if i not in validation_positions
        ]
        train_idx = _indices_for_groups(group_values, train_groups)
        validation_idx = _indices_for_groups(group_values, validation_groups)
        splits.append(ExperimentSplit(
            train_idx=train_idx,
            validation_idx=validation_idx,
            test_idx=test_idx,
            train_groups=tuple(train_groups),
            validation_groups=tuple(validation_groups),
            test_groups=test_groups_tuple,
        ))
    return tuple(splits)


def temporal_holdout_split(
    data: pd.DataFrame, config: ExperimentConfig,
) -> ExperimentSplit:
    """Create a chronological train/validation/test split by whole groups.

    Rows are ordered by ``config.time_column`` and cut at two time gaps. A gap
    is eligible only when no group crosses it and all rows on the later side
    have a strictly later time. The cutoffs are placed near the configured
    validation and test fractions.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")
    if not isinstance(config, ExperimentConfig):
        raise TypeError("config must be an ExperimentConfig")
    if config.time_column is None:
        raise ValueError("time_column is required for temporal_holdout")
    group_values, unique_groups = _validated_groups(data, config)
    time_column = config.time_column
    if time_column not in data.columns:
        raise ValueError(f"time column {time_column!r} is not in the data")
    times = data[time_column]
    if times.isna().any():
        raise ValueError(f"time column {time_column!r} contains missing values")
    case_column = config.choice_id_column or config.group_column
    if case_column not in data.columns:
        raise ValueError(f"case column {case_column!r} is not in the data")
    case_times = data.groupby(case_column, sort=False)[time_column].nunique(
        dropna=False,
    )
    if (case_times > 1).any():
        raise ValueError(
            "each choice situation must have a single time value for temporal holdout"
        )
    if len(unique_groups) < 3:
        raise ValueError("temporal holdout needs at least 3 groups")
    times_array = times.to_numpy()
    try:
        sorted_positions = np.argsort(times_array, kind="stable")
        sorted_times = times_array[sorted_positions]
        time_increases = np.asarray(sorted_times[:-1] < sorted_times[1:], dtype=bool)
    except TypeError as exc:
        raise ValueError("time column values must be mutually comparable") from exc
    group_codes, _ = pd.factorize(group_values, sort=False)
    sorted_codes = group_codes[sorted_positions]
    n_rows = len(sorted_positions)
    last_position = np.full(len(unique_groups), -1, dtype=int)
    np.maximum.at(last_position, sorted_codes, np.arange(n_rows))
    group_end = last_position[sorted_codes]
    prefix_max_end = np.maximum.accumulate(group_end)
    boundary_positions = np.arange(1, n_rows)
    valid = (prefix_max_end[:-1] < boundary_positions) & time_increases
    candidates = (np.flatnonzero(valid) + 1).tolist()
    if len(candidates) < 2:
        raise ValueError(
            "temporal holdout needs two time cutoffs that do not split any group"
        )
    target_train = (
        1.0 - config.validation_fraction - config.test_fraction
    ) * n_rows
    target_validation_end = (1.0 - config.test_fraction) * n_rows
    best_pair = None
    best_key = None
    for first_cut in candidates:
        start = bisect_right(candidates, first_cut)
        if start >= len(candidates):
            continue
        position = bisect_left(candidates, target_validation_end, start)
        for candidate_index in (position - 1, position):
            if start <= candidate_index < len(candidates):
                second_cut = candidates[candidate_index]
                cost = (
                    abs(first_cut - target_train)
                    + abs(second_cut - target_validation_end)
                )
                key = (cost, first_cut, second_cut)
                if best_key is None or key < best_key:
                    best_key = key
                    best_pair = (first_cut, second_cut)
    if best_pair is None:
        raise ValueError(
            "temporal holdout needs two time cutoffs that do not split any group"
        )
    first_cut, second_cut = best_pair
    sorted_groups = group_values[sorted_positions]
    return ExperimentSplit(
        train_idx=sorted_positions[:first_cut],
        validation_idx=sorted_positions[first_cut:second_cut],
        test_idx=sorted_positions[second_cut:],
        train_groups=tuple(pd.unique(sorted_groups[:first_cut])),
        validation_groups=tuple(pd.unique(sorted_groups[first_cut:second_cut])),
        test_groups=tuple(pd.unique(sorted_groups[second_cut:])),
    )


def _new_mnl(
    config: ExperimentConfig, X, y, alts, ids, avail,
) -> MultinomialLogit:
    options = config.optimizer_options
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
        maxiter=int(options.get("maxiter", config.max_iterations)),
        method=_MNL_METHODS[config.optimizer],
        scipy_optimisation=True,
        l1_penalty=0.0,
        l2_penalty=0.0,
        ftol=float(options.get("ftol", 1e-6)),
        gtol=float(options.get("gtol", 1e-6)),
        return_grad=True,
        return_hess=True,
    )
    return model


def _bi_acdc_fit_kwargs(config: ExperimentConfig) -> dict:
    """Return the SciPy method and options for one BI-ACDC fit."""
    options = dict(config.optimizer_options)
    options.setdefault("maxiter", int(config.max_iterations))
    return {"method": config.optimizer, "options": options}


def _bi_acdc_required_columns(
    config: ExperimentConfig, spec,
) -> list[str]:
    columns = []
    if spec.include_distance:
        columns.append(config.distance_column)
    columns.extend(spec.landuse)
    for g in config.acdc_variables:
        columns.extend([f"AC_{g}", f"AS_{g}"])
    for individual, _target in spec.interactions:
        columns.append(individual)
    return list(dict.fromkeys(columns))


def _validate_prepared_bi_acdc_frame(
    prepared: pd.DataFrame,
    config: ExperimentConfig,
    spec,
):
    required = _bi_acdc_required_columns(config, spec)
    missing = [name for name in required if name not in prepared.columns]
    if missing:
        raise ValueError(f"data is missing required column(s): {missing}")
    return prepared


def _prepare_bi_acdc_frame(
    frame: pd.DataFrame,
    config: ExperimentConfig,
    site_attributes: pd.DataFrame | None,
    site_distances,
):
    """Build fold-local AC/AS columns for the rows of one split."""
    prepared = frame
    spec = config.bi_acdc_spec()
    if config.acdc_variables:
        acdc_columns = [
            name
            for g in config.acdc_variables
            for name in (f"AC_{g}", f"AS_{g}")
        ]
        if site_attributes is not None and site_distances is not None:
            prepared = prepare_acdc2_frame(
                frame,
                alternative_column=config.alternative_column,
                attribute_names=config.acdc_variables,
                site_attributes=site_attributes,
                distances=site_distances,
                site_id_column=config.site_id_column,
                substitute_threshold=config.substitute_threshold,
                distance_power=config.distance_power,
            )
        else:
            missing = [
                name for name in acdc_columns if name not in frame.columns
            ]
            if missing:
                raise ValueError(
                    "site_attributes and site_distances are required to "
                    f"build BI-ACDC AC/AS columns; missing: {missing}"
                )
    return (
        _validate_prepared_bi_acdc_frame(prepared, config, spec),
        spec,
    )


def _prepare_bi_acdc_fold(
    frame: pd.DataFrame,
    config: ExperimentConfig,
    split: ExperimentSplit,
    site_attributes: pd.DataFrame | None,
    site_distances,
):
    """Prepare the train and validation frames of one fold."""
    spec = config.bi_acdc_spec()
    if (
        config.acdc_variables
        and site_attributes is not None
        and site_distances is not None
    ):
        train_frame, validation_frame = prepare_acdc2_fold(
            frame,
            train_idx=split.train_idx,
            validation_idx=split.validation_idx,
            alternative_column=config.alternative_column,
            attribute_names=config.acdc_variables,
            site_attributes=site_attributes,
            distances=site_distances,
            site_id_column=config.site_id_column,
            substitute_threshold=config.substitute_threshold,
            distance_power=config.distance_power,
        )
        train_frame = _validate_prepared_bi_acdc_frame(
            train_frame, config, spec,
        )
        validation_frame = _validate_prepared_bi_acdc_frame(
            validation_frame, config, spec,
        )
        return train_frame, validation_frame, spec
    train_frame, _ = _prepare_bi_acdc_frame(
        frame.iloc[split.train_idx], config, site_attributes, site_distances,
    )
    validation_frame, _ = _prepare_bi_acdc_frame(
        frame.iloc[split.validation_idx], config,
        site_attributes, site_distances,
    )
    return train_frame, validation_frame, spec


def _bi_acdc_arrays(
    experiment,
    prepared: pd.DataFrame,
    config: ExperimentConfig,
    case_column: str,
    spec,
):
    _unused, chosen, alt_long, ids_long, avail = (
        experiment._mnl_frame_arrays(prepared, case_column)
    )
    ids_array = np.asarray(ids_long)
    n_cases = int(np.sum(np.r_[True, ids_array[1:] != ids_array[:-1]]))
    if n_cases < 1 or len(chosen) % n_cases != 0:
        raise ValueError("choice situations must form equal-length blocks")
    n_alternatives = len(chosen) // n_cases
    y = chosen.reshape(n_cases, n_alternatives).argmax(axis=1)
    avail_wide = (
        None if avail is None
        else avail.reshape(n_cases, n_alternatives) > 0
    )
    required = _bi_acdc_required_columns(config, spec)
    try:
        data = {
            name: prepared[name].to_numpy(dtype=float).reshape(
                n_cases, n_alternatives,
            )
            for name in required
        }
    except (TypeError, ValueError) as exc:
        raise ValueError("BI-ACDC columns must be numeric") from exc
    panels = prepared[config.group_column].to_numpy().reshape(
        n_cases, n_alternatives,
    )[:, 0]
    return data, y, avail_wide, panels


def _fit_and_score_bi_acdc(
    experiment,
    config: ExperimentConfig,
    split: ExperimentSplit,
    frame: pd.DataFrame,
    case_column: str,
    site_attributes: pd.DataFrame | None,
    site_distances,
    warm_start=None,
):
    train_frame, validation_frame, spec = _prepare_bi_acdc_fold(
        frame, config, split, site_attributes, site_distances,
    )
    train_data, y_train, avail_train, train_panels = _bi_acdc_arrays(
        experiment, train_frame, config, case_column, spec,
    )
    if config.model_family == "bi_acdc_mxl":
        model = BIACDCMixedLogit(
            spec, n_draws=config.random_draws, seed=config.random_seed,
            correlated=config.correlated_random_coefficients,
        )
    else:
        model = BIACDCConditionalLogit(spec)
    fit_kwargs = _bi_acdc_fit_kwargs(config)
    if config.panel_integration:
        fit_kwargs["panels"] = train_panels
    else:
        fit_kwargs["cluster_panels"] = train_panels
    if warm_start is not None:
        fit_kwargs["start"] = warm_start
    model.fit(
        train_data, y_train, availability=avail_train,
        distance=config.distance_column,
        **fit_kwargs,
    )
    validation_data, y_val, avail_val, validation_panels = _bi_acdc_arrays(
        experiment, validation_frame, config, case_column, spec,
    )
    validation_loglik = fitted_loglik(
        model, validation_data, y_val, avail_val,
        distance=config.distance_column,
        panels=validation_panels if config.panel_integration else None,
    )
    return model, validation_loglik, -validation_loglik / len(y_val)


def _fit_and_score(
    config: ExperimentConfig,
    split: ExperimentSplit,
    X_all,
    y_all,
    alts_all,
    ids_all,
    avail_all,
):
    train_idx = split.train_idx
    train_avail = None if avail_all is None else avail_all[train_idx]
    model = _new_mnl(
        config,
        X_all[train_idx],
        y_all[train_idx],
        alts_all[train_idx],
        ids_all[train_idx],
        train_avail,
    )
    model.fit()
    validation_idx = split.validation_idx
    validation_avail = (
        None if avail_all is None else avail_all[validation_idx]
    )
    evaluator = _new_mnl(
        config,
        X_all[validation_idx],
        y_all[validation_idx],
        alts_all[validation_idx],
        ids_all[validation_idx],
        validation_avail,
    )
    betas = np.asarray(model.coeff_est, dtype=float)
    utility = evaluator._mnl_utility(betas, evaluator.X)
    masked = (
        np.where(evaluator.avail > 0, utility, -np.inf)
        if evaluator.avail is not None else utility
    )
    logp = (
        np.sum(evaluator.y * utility, axis=1)
        - logsumexp(masked, axis=1)
    )
    return model, float(np.sum(logp)), -float(np.mean(logp))


def _selection_score(
    config: ExperimentConfig,
    likelihood_score: float | None,
    log_loss_score: float | None,
    models: Sequence[MultinomialLogit],
) -> tuple[float | None, str]:
    if config.selection_objective == "validation_loglikelihood":
        score = likelihood_score
    elif config.selection_objective == "validation_log_loss":
        score = log_loss_score
    else:
        bics = [getattr(model, "bic", None) for model in models]
        if not bics or any(bic is None for bic in bics):
            score = None
        else:
            score = float(np.mean([float(bic) for bic in bics]))
    converged = bool(models) and all(
        bool(getattr(model, "converged", False)) for model in models
    )
    if score is None or not math.isfinite(score) or not converged:
        return None, "failed"
    return float(score), "success"


def _bi_acdc_spec_distance(left: BIACDCSpec, right: BIACDCSpec) -> int:
    """Return how many coefficient and random terms differ between specs."""
    terms = set(left.coef_names) ^ set(right.coef_names)
    random_terms = set(left.random.items()) ^ set(right.random.items())
    return (
        len(terms) + len(random_terms)
        + int(left.correlated != right.correlated)
    )


def _candidate_warm_start(outcomes, candidate, candidate_spec):
    """Use the nearest earlier successful BI-ACDC fit as a warm start."""
    best = None
    for outcome in outcomes:
        result = outcome.result
        if outcome.status != "success" or result is None:
            continue
        if candidate.validation_method == "grouped_cv":
            models = [fold.model for fold in result.folds]
        elif result.model is not None:
            models = [result.model]
        else:
            continue
        if not models or any(
            not isinstance(model, BIACDCConditionalLogit)
            for model in models
        ):
            continue
        distance = _bi_acdc_spec_distance(
            outcome.config.bi_acdc_spec(), candidate_spec,
        )
        starts = tuple(
            warm_start_vector(
                model, candidate_spec,
                correlated=candidate.correlated_random_coefficients,
            )
            for model in models
        )
        if all(start is None for start in starts):
            continue
        key = (distance, -outcome.index)
        if best is None or key < best[0]:
            value = starts[0] if len(starts) == 1 else starts
            best = (key, value)
    return None if best is None else best[1]


def _run_candidate(
    index, candidate, outcomes, frame, site_attributes, site_distances,
    direction,
) -> CandidateResult:
    """Fit one candidate and classify the outcome."""
    warm_start = None
    if candidate.model_family in BI_ACDC_FAMILIES:
        warm_start = _candidate_warm_start(
            outcomes, candidate, candidate.bi_acdc_spec(),
        )
    try:
        experiment = Experiment(
            candidate, frame,
            site_attributes=site_attributes,
            site_distances=site_distances,
        )
        run_result = (
            experiment.run() if warm_start is None
            else experiment.run(warm_start=warm_start)
        )
    except Exception as exc:
        return CandidateResult(
            index=index,
            name=candidate.name,
            config=candidate,
            status="failed",
            selection_score=None,
            selection_direction=candidate.selection_direction,
            error=f"{type(exc).__name__}: {exc}",
        )
    score = run_result.selection_score
    if (
        run_result.status == "success"
        and _result_boundary_flag(run_result) is True
    ):
        return CandidateResult(
            index=index,
            name=candidate.name,
            config=candidate,
            status="boundary",
            selection_score=None,
            selection_direction=run_result.selection_direction or direction,
            error=(
                "BI-ACDC mixed logit fit is at a variance boundary; "
                "not eligible for selection"
            ),
            result=run_result,
        )
    if (
        run_result.status != "success"
        or score is None
        or not math.isfinite(score)
    ):
        return CandidateResult(
            index=index,
            name=candidate.name,
            config=candidate,
            status="failed",
            selection_score=None,
            selection_direction=run_result.selection_direction or direction,
            error="experiment run did not produce a finite selection score",
            result=run_result,
        )
    return CandidateResult(
        index=index,
        name=candidate.name,
        config=candidate,
        status="success",
        selection_score=float(score),
        selection_direction=run_result.selection_direction or direction,
        result=run_result,
    )


def _best_candidate(outcomes, direction) -> CandidateResult | None:
    successful = [
        outcome for outcome in outcomes
        if outcome.status == "success"
        and outcome.selection_score is not None
    ]
    if not successful:
        best = None
    elif direction == "maximize":
        best = max(
            successful,
            key=lambda outcome: (outcome.selection_score, -outcome.index),
        )
    else:
        best = min(
            successful,
            key=lambda outcome: (outcome.selection_score, outcome.index),
        )
    return best


def _release_design(outcome: CandidateResult) -> None:
    """Free the design matrix and draws of a candidate that was not selected."""
    result = outcome.result
    if result is None:
        return
    for model in [result.model, *(fold.model for fold in result.folds)]:
        if model is not None:
            model.X = None
            if isinstance(model, BIACDCMixedLogit):
                model.eps = None


class Experiment:
    """Run one validated experiment configuration against long-format data."""

    def __init__(
        self,
        config: ExperimentConfig,
        data: pd.DataFrame | None = None,
        *,
        site_attributes: pd.DataFrame | None = None,
        site_distances=None,
    ):
        if not isinstance(config, ExperimentConfig):
            raise TypeError("config must be an ExperimentConfig")
        if data is not None and not isinstance(data, pd.DataFrame):
            raise TypeError("data must be a pandas DataFrame")
        self.config = config
        self.data = data
        self.site_attributes = site_attributes
        self.site_distances = site_distances

    def run(
        self,
        data: pd.DataFrame | None = None,
        manifest_path: str | Path | None = None,
        *,
        site_attributes: pd.DataFrame | None = None,
        site_distances=None,
        warm_start=None,
    ) -> ExperimentResult:
        config = self.config
        if warm_start is not None and config.model_family not in BI_ACDC_FAMILIES:
            raise ValueError("warm_start is only supported for BI-ACDC models")
        config.validate_preflight(manifest_path)
        artifact_path = _run_artifact_path(config) if config.save_model else None
        if artifact_path is not None:
            _validate_artifact_destination(artifact_path, manifest_path)
        frame = self.data if data is None else data
        if not isinstance(frame, pd.DataFrame):
            raise TypeError("data must be a pandas DataFrame")
        site_attributes = (
            self.site_attributes if site_attributes is None else site_attributes
        )
        site_distances = (
            self.site_distances if site_distances is None else site_distances
        )
        case_column = self._validate_data(frame)
        if config.model_family in BI_ACDC_FAMILIES:
            return self._run_bi_acdc(
                frame, case_column, artifact_path, manifest_path,
                site_attributes, site_distances, warm_start,
            )
        X_all, y_all, alts_all, ids_all, avail_all = self._mnl_frame_arrays(
            frame, case_column,
        )
        if config.validation_method == "grouped_cv":
            folds = []
            for fold_index, fold_split in enumerate(
                grouped_cv_splits(frame, config)
            ):
                model, validation_loglik, validation_log_loss = _fit_and_score(
                    config, fold_split,
                    X_all, y_all, alts_all, ids_all, avail_all,
                )
                folds.append(ExperimentFoldResult(
                    fold=fold_index,
                    split=fold_split,
                    model=model,
                    validation_loglik=validation_loglik,
                    validation_log_loss=validation_log_loss,
                ))
            fold_tuple = tuple(folds)
            mean_validation_loglik = float(np.mean(
                [fold.validation_loglik for fold in fold_tuple]
            ))
            mean_validation_log_loss = float(np.mean([
                fold.validation_log_loss for fold in fold_tuple
            ]))
            selection_score, status = _selection_score(
                config,
                mean_validation_loglik,
                mean_validation_log_loss,
                [fold.model for fold in fold_tuple],
            )
            return _finalize_run(
                ExperimentResult(
                    config=config,
                    model=None,
                    split=None,
                    manifest={},
                    folds=fold_tuple,
                    mean_validation_loglik=mean_validation_loglik,
                    validation_log_loss=mean_validation_log_loss,
                    selection_score=selection_score,
                    selection_direction=config.selection_direction,
                    status=status,
                ),
                artifact_path,
                manifest_path,
            )
        if config.validation_method == "temporal_holdout":
            split = temporal_holdout_split(frame, config)
        elif config.validation_method == "spatial_holdout":
            split = spatial_holdout_split(frame, config)
        else:
            split = grouped_split(frame, config)
        model, validation_loglik, validation_log_loss = _fit_and_score(
            config, split, X_all, y_all, alts_all, ids_all, avail_all,
        )
        selection_score, status = _selection_score(
            config, validation_loglik, validation_log_loss, [model],
        )
        return _finalize_run(
            ExperimentResult(
                config=config,
                model=model,
                split=split,
                manifest={},
                validation_loglik=validation_loglik,
                validation_log_loss=validation_log_loss,
                selection_score=selection_score,
                selection_direction=config.selection_direction,
                status=status,
            ),
            artifact_path,
            manifest_path,
        )

    def search_candidates(
        self,
        candidate_configs: Sequence[ExperimentConfig],
        data: pd.DataFrame | None = None,
        *,
        site_attributes: pd.DataFrame | None = None,
        site_distances=None,
    ) -> CandidateSearchResult:
        """Run comparable candidate configs and choose the best selection score.

        With ``selection_objective="bic"``, all candidates must use the same
        ``panel_integration`` setting. Panel-integrated BI-ACDC MXL fits use
        the number of panels as the BIC sample size, while other fits use
        the number of cases, so mixed candidates have BIC values on different
        scales. Other selection objectives allow mixed panel integration.
        """
        if (
            isinstance(candidate_configs, (str, bytes))
            or not isinstance(candidate_configs, Sequence)
        ):
            raise TypeError(
                "candidate_configs must be a sequence of ExperimentConfig"
            )
        candidates = list(candidate_configs)
        if not candidates:
            raise ValueError("candidate_configs must contain at least one config")
        if any(not isinstance(candidate, ExperimentConfig) for candidate in candidates):
            raise TypeError(
                "candidate_configs must contain ExperimentConfig instances"
            )
        reference = candidates[0]
        if reference.selection_objective == "bic":
            for candidate in candidates[1:]:
                if candidate.panel_integration != reference.panel_integration:
                    raise ValueError(
                        "BIC search cannot compare candidates that mix "
                        "panel_integration; BIC uses panels as the sample "
                        "size for panel-integrated fits and cases otherwise"
                    )
        for candidate in candidates[1:]:
            differing = [
                field_name
                for field_name in _CANDIDATE_COMPARABLE_FIELDS
                if getattr(candidate, field_name) != getattr(reference, field_name)
            ]
            if differing:
                raise ValueError(
                    "candidate configs need the same validation and selection "
                    f"settings; differing fields: {differing}"
                )
        frame = self.data if data is None else data
        if not isinstance(frame, pd.DataFrame):
            raise TypeError("data must be a pandas DataFrame")
        site_attributes = (
            self.site_attributes if site_attributes is None else site_attributes
        )
        site_distances = (
            self.site_distances if site_distances is None else site_distances
        )
        direction = reference.selection_direction
        outcomes = []
        for index, candidate in enumerate(candidates):
            outcomes.append(_run_candidate(
                index, candidate, outcomes, frame,
                site_attributes, site_distances, direction,
            ))
        return self._finish_search(
            reference, direction, outcomes, _best_candidate(outcomes, direction),
        )

    def _finish_search(self, reference, direction, outcomes, best):
        search = CandidateSearchResult(
            selection_objective=reference.selection_objective,
            selection_direction=direction,
            candidates=tuple(outcomes),
            best=best,
        )
        if self.config.save_search_history:
            history_path = _search_artifact_path(self.config)
            _validate_artifact_destination(history_path, None)
            _write_artifact(_build_search_artifact(search), history_path)
            search = replace(
                search,
                history_path=_manifest_artifact_link(history_path, None),
            )
        return search

    def search_space(
        self,
        space: BIACDCSearchSpace,
        data: pd.DataFrame | None = None,
        *,
        site_attributes: pd.DataFrame | None = None,
        site_distances=None,
        include_mixed: bool = False,
        max_candidates: int = 1000,
    ) -> CandidateSearchResult:
        """Search a BI-ACDC specification space for the best utility.

        Starting from the distance-only model and from the model with every
        main effect, the search repeatedly fits all specifications one change
        away and moves to the best, until no change helps. Required terms of
        ``space`` are added first, and only specifications that have them all
        can be selected. With ``include_mixed``, random coefficients are then
        added to the selected fixed-coefficient model.

        Each specification is fitted once with this experiment's validation
        and selection settings. This is a local search: it does not guarantee
        the global best. Selecting on a validation score uses the validation
        data, so report performance on the test split.
        """
        if not isinstance(space, BIACDCSearchSpace):
            raise TypeError("space must be a BIACDCSearchSpace")
        config = self.config
        if config.model_family not in BI_ACDC_FAMILIES:
            raise ValueError("search_space needs a BI-ACDC model_family")
        if (
            isinstance(max_candidates, bool)
            or not isinstance(max_candidates, int) or max_candidates < 1
        ):
            raise ValueError("max_candidates must be a positive integer")
        if (
            include_mixed and config.panel_integration
            and config.selection_objective == "bic"
        ):
            raise ValueError(
                "BIC cannot compare panel-integrated mixed logit with "
                "conditional logit; use a validation objective"
            )
        frame = self.data if data is None else data
        if not isinstance(frame, pd.DataFrame):
            raise TypeError("data must be a pandas DataFrame")
        site_attributes = (
            self.site_attributes if site_attributes is None else site_attributes
        )
        site_distances = (
            self.site_distances if site_distances is None else site_distances
        )
        direction = config.selection_direction
        sign = -1.0 if direction == "maximize" else 1.0
        base = replace(config, save_model=False)
        outcomes, specs, fitted = [], [], {}
        best = None  # (key, index)

        def rank(index):
            outcome = outcomes[index]
            if outcome.status != "success":
                return (math.inf, math.inf)
            return (space.shortfall(specs[index]), sign * outcome.selection_score)

        def evaluate(spec):
            nonlocal best
            if spec.key() in fitted:
                return fitted[spec.key()]
            if len(outcomes) >= max_candidates:
                return None
            index = len(outcomes)
            candidate = space.to_config(
                base, spec, f"{config.name}_{index:04d}",
            )
            outcomes.append(_run_candidate(
                index, candidate, outcomes, frame,
                site_attributes, site_distances, direction,
            ))
            specs.append(spec)
            fitted[spec.key()] = index
            key = rank(index)
            if best is None or key < best[0]:
                if best is not None:
                    _release_design(outcomes[best[1]])
                best = (key, index)
            else:
                _release_design(outcomes[index])
            return index

        def climb(index, **moves):
            while index is not None and math.isfinite(rank(index)[0]):
                tried = [evaluate(spec)
                         for spec in space.neighbours(specs[index], **moves)]
                tried = [i for i in tried if i is not None]
                step = min(tried, key=lambda i: (rank(i), i), default=index)
                if not rank(step) < rank(index):
                    return
                index = step

        for start in space.starts():
            climb(evaluate(start))
        if include_mixed and best is not None:
            climb(best[1], include_mixed=True, structural=False)
        chosen = None
        if best is not None and best[0][0] == 0:
            chosen = outcomes[best[1]]
        return self._finish_search(config, direction, outcomes, chosen)

    def _run_bi_acdc(
        self,
        frame: pd.DataFrame,
        case_column: str,
        artifact_path: Path | None,
        manifest_path: str | Path | None,
        site_attributes: pd.DataFrame | None,
        site_distances,
        warm_start=None,
    ) -> ExperimentResult:
        config = self.config
        if config.validation_method == "grouped_cv":
            folds = []
            for fold_index, fold_split in enumerate(
                grouped_cv_splits(frame, config)
            ):
                if isinstance(warm_start, (list, tuple)):
                    fold_start = (
                        warm_start[fold_index]
                        if fold_index < len(warm_start) else None
                    )
                else:
                    fold_start = warm_start
                model, validation_loglik, validation_log_loss = (
                    _fit_and_score_bi_acdc(
                        self, config, fold_split, frame, case_column,
                        site_attributes, site_distances,
                        warm_start=fold_start,
                    )
                )
                folds.append(ExperimentFoldResult(
                    fold=fold_index,
                    split=fold_split,
                    model=model,
                    validation_loglik=validation_loglik,
                    validation_log_loss=validation_log_loss,
                ))
            fold_tuple = tuple(folds)
            mean_validation_loglik = float(np.mean(
                [fold.validation_loglik for fold in fold_tuple]
            ))
            mean_validation_log_loss = float(np.mean([
                fold.validation_log_loss for fold in fold_tuple
            ]))
            selection_score, status = _selection_score(
                config,
                mean_validation_loglik,
                mean_validation_log_loss,
                [fold.model for fold in fold_tuple],
            )
            return _finalize_run(
                ExperimentResult(
                    config=config,
                    model=None,
                    split=None,
                    manifest={},
                    folds=fold_tuple,
                    mean_validation_loglik=mean_validation_loglik,
                    validation_log_loss=mean_validation_log_loss,
                    selection_score=selection_score,
                    selection_direction=config.selection_direction,
                    status=status,
                ),
                artifact_path,
                manifest_path,
            )
        if config.validation_method == "temporal_holdout":
            split = temporal_holdout_split(frame, config)
        elif config.validation_method == "spatial_holdout":
            split = spatial_holdout_split(frame, config)
        else:
            split = grouped_split(frame, config)
        model, validation_loglik, validation_log_loss = _fit_and_score_bi_acdc(
            self, config, split, frame, case_column,
            site_attributes, site_distances, warm_start=warm_start,
        )
        selection_score, status = _selection_score(
            config, validation_loglik, validation_log_loss, [model],
        )
        return _finalize_run(
            ExperimentResult(
                config=config,
                model=model,
                split=split,
                manifest={},
                validation_loglik=validation_loglik,
                validation_log_loss=validation_log_loss,
                selection_score=selection_score,
                selection_direction=config.selection_direction,
                status=status,
            ),
            artifact_path,
            manifest_path,
        )

    def _validate_data(self, frame: pd.DataFrame) -> str:
        config = self.config
        if (
            not config.utility_variables
            and config.model_family not in BI_ACDC_FAMILIES
        ):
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
        if config.validation_method == "temporal_holdout":
            if config.time_column is None:
                raise ValueError("time_column is required for temporal_holdout")
            required.append(config.time_column)
        if config.validation_method == "spatial_holdout":
            if config.spatial_column is None:
                raise ValueError("spatial_column is required for spatial_holdout")
            required.append(config.spatial_column)
        missing = [name for name in dict.fromkeys(required) if name not in frame.columns]
        if missing:
            raise ValueError(f"data is missing required column(s): {missing}")
        if frame.empty:
            raise ValueError("data is empty")
        case_column = config.choice_id_column or config.group_column
        checked_columns = [
            config.group_column,
            config.choice_column,
            config.alternative_column,
            case_column,
        ]
        if config.validation_method == "temporal_holdout":
            checked_columns.append(config.time_column)
        if config.validation_method == "spatial_holdout":
            checked_columns.append(config.spatial_column)
        for name in checked_columns:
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
