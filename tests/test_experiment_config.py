"""Configuration-contract tests; no estimator or real survey data required."""
import json
import pytest
from SearchLibrium.experiment_config import ExperimentConfig


def test_defaults_and_round_trip(tmp_path):
    config = ExperimentConfig(name="mnl_smoke")
    path = tmp_path / "nested" / "config.json"
    config.to_json(path)
    assert ExperimentConfig.from_json(path) == config
    assert json.loads(path.read_text())["test_fraction"] == 0.2


def test_unknown_field_rejected():
    with pytest.raises(ValueError, match="unknown configuration fields"):
        ExperimentConfig.from_dict({"name": "x", "unrecognised": 1})


@pytest.mark.parametrize("changes", [
    {"model_family": "unknown"}, {"backend": "gpu"},
    {"selection_objective": "training_accuracy"},
    {"validation_method": "random_rows"},
    {"estimation_objective": "bic"},
    {"test_fraction": 0}, {"test_fraction": 1},
    {"test_fraction": float("nan")}, {"test_fraction": float("inf")},
    {"random_seed": -1}, {"random_seed": True},
    {"max_iterations": 0}, {"max_iterations": 1.5},
    {"output_dir": ""}, {"group_column": ""},
    {"save_model": "false"},
])
def test_invalid_configuration_rejected(changes):
    with pytest.raises(ValueError):
        ExperimentConfig(name="test", **changes)


def test_unsupported_execution_fails_explicitly():
    with pytest.raises(NotImplementedError, match="not yet validated"):
        ExperimentConfig(name="test", model_family="hybrid_choice", backend="jax").validate_execution_support()


def test_supported_configuration_is_not_a_claim_of_fit():
    config = ExperimentConfig(name="test", model_family="mnl", backend="numpy")
    assert config.validate_execution_support() is None
    assert not hasattr(config, "run")
