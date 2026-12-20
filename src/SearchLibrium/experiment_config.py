"""Validated, serialisable experiment settings. No estimator behaviour is changed.

``ExperimentConfig`` is the configuration contract for the Python API, CLI and
future UI. Execution of the initial NumPy MNL contract lives in
``SearchLibrium.experiment``.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
import json
import math


MODEL_FAMILIES = frozenset({"mnl", "nested_logit", "mixed_logit", "rrm", "hybrid_choice", "sd_hybrid"})
BACKENDS = frozenset({"numpy", "jax", "numba", "larch"})
SELECTION_OBJECTIVES = frozenset({"validation_loglikelihood", "validation_log_loss", "bic"})
SELECTION_DIRECTIONS = {
    "validation_loglikelihood": "maximize",
    "validation_log_loss": "minimize",
    "bic": "minimize",
}
VALIDATION_METHODS = frozenset({"grouped_holdout", "grouped_cv", "temporal_holdout"})
OPTIMIZERS = frozenset({"slsqp", "bfgs", "l-bfgs-b"})
OPTIMIZER_OPTIONS = frozenset({"maxiter", "ftol", "gtol"})
CONFIG_SCHEMA_VERSION = 1

# Only combinations that have a tested execution adapter belong here. A model
# family or backend being present in the schema does not make it runnable.
EXECUTION_CAPABILITIES: dict[tuple[str, str], frozenset[str]] = {
    ("mnl", "numpy"): VALIDATION_METHODS,
}


def supported_validation_methods(model_family: str, backend: str) -> frozenset[str]:
    """Return the validation methods supported for a model/backend pair."""
    return EXECUTION_CAPABILITIES.get((model_family, backend), frozenset())


def _validate_optimizer_options(options: Mapping[str, Any]) -> None:
    if not isinstance(options, Mapping):
        raise ValueError("optimizer_options must be a mapping")
    if any(not isinstance(key, str) for key in options):
        raise ValueError("optimizer_options keys must be strings")
    unknown = set(options) - OPTIMIZER_OPTIONS
    if unknown:
        raise ValueError(f"unsupported optimizer option(s): {sorted(unknown)}")
    for key, value in options.items():
        if key == "maxiter":
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(
                    "optimizer_options['maxiter'] must be a positive integer"
                )
        elif key in ("ftol", "gtol"):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(
                    f"optimizer_options[{key!r}] must be a positive finite number"
                )


def _validate_safe_output_path(
    value: str | Path, field_name: str, *, expect: str,
) -> Path:
    if isinstance(value, Path):
        raw = str(value)
    elif isinstance(value, str):
        raw = value
    else:
        raise ValueError(f"{field_name} must be a string or path")
    if not raw.strip():
        raise ValueError(f"{field_name} must be nonempty")
    if "\x00" in raw:
        raise ValueError(f"{field_name} must not contain null bytes")
    path = Path(raw)
    if any(part == ".." for part in path.parts):
        raise ValueError(
            f"{field_name} must not contain parent-directory traversal"
        )
    if path.is_absolute():
        resolved = path.resolve(strict=False)
    else:
        cwd = Path.cwd().resolve()
        resolved = (cwd / path).resolve(strict=False)
        if not resolved.is_relative_to(cwd):
            raise ValueError(
                f"{field_name} must stay inside the working directory"
            )
    if expect == "directory":
        if resolved.exists() and not resolved.is_dir():
            raise ValueError(f"{field_name} points to an existing file")
    else:
        if resolved.exists() and resolved.is_dir():
            raise ValueError(f"{field_name} points to an existing directory")
        parent = resolved.parent
        if parent.exists() and not parent.is_dir():
            raise ValueError(f"{field_name} parent path is not a directory")
    return resolved


@dataclass(frozen=True)
class ExperimentConfig:
    """A reproducible experiment specification, independent of model fitting."""

    name: str
    model_family: str = "mnl"
    backend: str = "numpy"
    estimation_objective: str = "maximum_likelihood"
    selection_objective: str = "validation_loglikelihood"
    validation_method: str = "grouped_holdout"
    group_column: str = "respondent_id"
    choice_column: str = "choice"
    alternative_column: str = "alt"
    choice_id_column: str | None = None
    availability_column: str | None = None
    utility_variables: tuple[str, ...] = ()
    fit_intercept: bool = False
    validation_fraction: float = 0.2
    test_fraction: float = 0.2
    random_seed: int = 12345
    optimizer: str = "slsqp"
    optimizer_options: dict[str, Any] = field(default_factory=dict)
    max_iterations: int = 2000
    output_dir: str = "results"
    print_summary: bool = True
    print_search_progress: bool = False
    print_iterations: bool = False
    save_model: bool = True
    save_predictions: bool = False
    save_search_history: bool = True
    validation_folds: int = 5
    time_column: str | None = None
    schema_version: int = CONFIG_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name must be nonempty")
        if (
            isinstance(self.schema_version, bool)
            or not isinstance(self.schema_version, int)
            or self.schema_version < 1
        ):
            raise ValueError("schema_version must be a positive integer")
        if self.schema_version != CONFIG_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported config schema_version: {self.schema_version}; "
                f"current version is {CONFIG_SCHEMA_VERSION}"
            )
        if self.model_family not in MODEL_FAMILIES:
            raise ValueError(f"unknown model_family: {self.model_family}")
        if self.backend not in BACKENDS:
            raise ValueError(f"unknown backend: {self.backend}")
        if self.estimation_objective != "maximum_likelihood":
            raise ValueError("unsupported estimation_objective")
        if self.selection_objective not in SELECTION_OBJECTIVES:
            raise ValueError("unsupported selection_objective")
        if self.validation_method not in VALIDATION_METHODS:
            raise ValueError("unsupported validation_method")
        for key in ("group_column", "choice_column", "alternative_column"):
            value = getattr(self, key)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{key} must be nonempty")
        for key in ("choice_id_column", "availability_column"):
            value = getattr(self, key)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{key} must be None or a nonempty string")
        variables = self.utility_variables
        if isinstance(variables, str) or not isinstance(variables, (list, tuple)):
            raise ValueError("utility_variables must be a list or tuple of column names")
        if any(not isinstance(v, str) or not v.strip() for v in variables):
            raise ValueError("utility_variables must contain nonempty column names")
        if len(set(variables)) != len(variables):
            raise ValueError("utility_variables must not repeat a column")
        object.__setattr__(self, "utility_variables", tuple(variables))
        if not isinstance(self.fit_intercept, bool):
            raise ValueError("fit_intercept must be boolean")
        if isinstance(self.test_fraction, bool) or not isinstance(self.test_fraction, (int, float)) or not math.isfinite(self.test_fraction) or not 0 < self.test_fraction < 1:
            raise ValueError("test_fraction must be strictly between 0 and 1")
        if isinstance(self.validation_fraction, bool) or not isinstance(self.validation_fraction, (int, float)) or not math.isfinite(self.validation_fraction) or not 0 < self.validation_fraction < 1:
            raise ValueError("validation_fraction must be strictly between 0 and 1")
        if self.test_fraction + self.validation_fraction >= 1:
            raise ValueError("test_fraction + validation_fraction must be less than 1")
        if isinstance(self.validation_folds, bool) or not isinstance(self.validation_folds, int) or self.validation_folds < 2:
            raise ValueError("validation_folds must be an integer of at least 2")
        if self.time_column is not None and (not isinstance(self.time_column, str) or not self.time_column.strip()):
            raise ValueError("time_column must be None or a nonempty string")
        if self.validation_method == "temporal_holdout" and self.time_column is None:
            raise ValueError("time_column is required for temporal_holdout")
        if isinstance(self.random_seed, bool) or not isinstance(self.random_seed, int) or not 0 <= self.random_seed <= 2**32 - 1:
            raise ValueError("random_seed must be a 32-bit unsigned integer")
        if isinstance(self.max_iterations, bool) or not isinstance(self.max_iterations, int) or self.max_iterations <= 0:
            raise ValueError("max_iterations must be a positive integer")
        if not isinstance(self.optimizer, str) or self.optimizer.strip().lower() not in OPTIMIZERS:
            raise ValueError(f"unsupported optimizer: {self.optimizer}")
        object.__setattr__(self, "optimizer", self.optimizer.strip().lower())
        if not isinstance(self.optimizer_options, Mapping):
            raise ValueError("optimizer_options must be a mapping")
        object.__setattr__(self, "optimizer_options", dict(self.optimizer_options))
        if not isinstance(self.output_dir, str) or not self.output_dir.strip():
            raise ValueError("output_dir must be nonempty")
        for key in ("print_summary", "print_search_progress", "print_iterations", "save_model", "save_predictions", "save_search_history"):
            if not isinstance(getattr(self, key), bool):
                raise ValueError(f"{key} must be boolean")

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "ExperimentConfig":
        if not isinstance(values, dict):
            raise ValueError("configuration must be a mapping")
        payload = dict(values)
        if "schema_version" not in payload:
            payload["schema_version"] = CONFIG_SCHEMA_VERSION
        version = payload["schema_version"]
        if isinstance(version, bool) or not isinstance(version, int) or version < 1:
            raise ValueError("schema_version must be a positive integer")
        if version > CONFIG_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported config schema_version: {version}; "
                f"current version is {CONFIG_SCHEMA_VERSION}"
            )
        allowed = set(cls.__dataclass_fields__)
        unknown = set(payload) - allowed
        if unknown:
            raise ValueError(f"unknown configuration fields: {sorted(unknown)}")
        return cls(**payload)

    @classmethod
    def from_json(cls, path: str | Path) -> "ExperimentConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ExperimentConfig":
        """Load configuration from YAML without constructing Python objects."""
        try:
            import yaml
        except ImportError as exc:
            raise ImportError(
                "PyYAML is required to load YAML configurations; "
                "install it with 'pip install pyyaml'."
            ) from exc
        try:
            values = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        except (yaml.YAMLError, UnicodeDecodeError) as exc:
            raise ValueError(f"invalid YAML configuration: {exc}") from exc
        return cls.from_dict(values)

    def to_dict(self) -> dict[str, Any]:
        """Return a canonical, JSON-safe mapping for this configuration."""
        payload = asdict(self)
        payload["utility_variables"] = list(self.utility_variables)
        payload["optimizer_options"] = {
            key: payload["optimizer_options"][key]
            for key in sorted(payload["optimizer_options"])
        }
        return {key: payload[key] for key in sorted(payload)}

    def to_json(self, path: str | Path) -> None:
        """Write canonical JSON with deterministic key order and formatting."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(
                self.to_dict(), indent=2, sort_keys=True, allow_nan=False,
            ) + "\n",
            encoding="utf-8",
        )

    @property
    def selection_direction(self) -> str:
        """Return 'maximize' or 'minimize' for the selection objective."""
        return SELECTION_DIRECTIONS[self.selection_objective]

    def validate_execution_support(self) -> None:
        """Prevent config validation being mistaken for implemented fitting support.

        Capabilities come from the explicit execution table. Combinations that
        are not listed there fail before any fitting work.
        """
        methods = EXECUTION_CAPABILITIES.get((self.model_family, self.backend))
        if methods is None or self.validation_method not in methods:
            raise NotImplementedError(
                "experiment execution adapter not yet validated for "
                f"model_family={self.model_family!r}, backend={self.backend!r}, "
                f"validation_method={self.validation_method!r}"
            )

    def validate_preflight(self, manifest_path: str | Path | None = None) -> None:
        """Validate execution support, optimizer options and output paths.

        This runs before data loading or fitting. It does not create any output
        files or directories.
        """
        self.validate_execution_support()
        _validate_optimizer_options(self.optimizer_options)
        _validate_safe_output_path(
            self.output_dir, "output_dir", expect="directory",
        )
        if manifest_path is not None:
            _validate_safe_output_path(
                manifest_path, "manifest_path", expect="file",
            )
