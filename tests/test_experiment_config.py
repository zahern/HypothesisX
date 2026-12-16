"""Configuration, grouped-split and NumPy MNL run-contract tests."""
import importlib.metadata
import json
import platform

import numpy as np
import pandas as pd
import pytest

from SearchLibrium.experiment import Experiment, grouped_split
from SearchLibrium.experiment_config import ExperimentConfig
from SearchLibrium.multinomial_logit import MultinomialLogit


def test_defaults_and_round_trip(tmp_path):
    config = ExperimentConfig(
        name="mnl_smoke", utility_variables=("x1", "x2"),
    )
    path = tmp_path / "nested" / "config.json"
    config.to_json(path)
    assert ExperimentConfig.from_json(path) == config
    assert json.loads(path.read_text())["test_fraction"] == 0.2
    assert config.utility_variables == ("x1", "x2")


def test_yaml_round_trip(tmp_path):
    config = ExperimentConfig(
        name="mnl_yaml",
        utility_variables=("x1", "x2"),
        choice_id_column="case_id",
        optimizer="l-bfgs-b",
    )
    path = tmp_path / "nested" / "config.yaml"
    path.parent.mkdir()
    path.write_text(
        "name: mnl_yaml\n"
        "utility_variables:\n"
        "  - x1\n"
        "  - x2\n"
        "choice_id_column: case_id\n"
        "optimizer: l-bfgs-b\n",
        encoding="utf-8",
    )
    assert ExperimentConfig.from_yaml(path) == config


def test_yaml_empty_and_non_mapping_roots_rejected(tmp_path):
    path = tmp_path / "config.yaml"
    for content in ("", "- name\n- test\n", "just a string\n", "[]\n"):
        path.write_text(content, encoding="utf-8")
        with pytest.raises(ValueError, match="configuration must be a mapping"):
            ExperimentConfig.from_yaml(path)


def test_yaml_malformed_rejected(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("name: [unclosed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid YAML configuration"):
        ExperimentConfig.from_yaml(path)


def test_yaml_unsafe_object_rejected(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(
        "!!python/object/apply:os.system ['echo unsafe']\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="invalid YAML configuration"):
        ExperimentConfig.from_yaml(path)


def test_yaml_unknown_field_rejected(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("name: test\nunrecognised: 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown configuration fields"):
        ExperimentConfig.from_yaml(path)


def test_yaml_invalid_value_rejected(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("name: test\ntest_fraction: 0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="test_fraction"):
        ExperimentConfig.from_yaml(path)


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
    {"validation_fraction": 0}, {"validation_fraction": 1},
    {"validation_fraction": float("nan")},
    {"test_fraction": 0.8, "validation_fraction": 0.2},
    {"random_seed": -1}, {"random_seed": True},
    {"max_iterations": 0}, {"max_iterations": 1.5},
    {"optimizer": "nelder-mead"}, {"optimizer": 3},
    {"choice_column": ""}, {"alternative_column": ""},
    {"choice_id_column": ""}, {"availability_column": 4},
    {"utility_variables": "x1"}, {"utility_variables": ("x1", "x1")},
    {"utility_variables": ("x1", "")}, {"fit_intercept": "yes"},
    {"output_dir": ""}, {"group_column": ""},
    {"save_model": "false"},
])
def test_invalid_configuration_rejected(changes):
    with pytest.raises(ValueError):
        ExperimentConfig(name="test", **changes)


def test_unsupported_execution_fails_explicitly():
    with pytest.raises(NotImplementedError, match="not yet validated"):
        ExperimentConfig(name="test", model_family="hybrid_choice", backend="jax").validate_execution_support()
    with pytest.raises(NotImplementedError, match="not yet validated"):
        ExperimentConfig(name="test", validation_method="grouped_cv").validate_execution_support()


def test_supported_configuration_is_not_a_claim_of_fit():
    config = ExperimentConfig(name="test", model_family="mnl", backend="numpy")
    assert config.validate_execution_support() is None
    assert not hasattr(config, "run")


def _synthetic_choice_frame(n_groups=24, cases_per_group=2, seed=41):
    rng = np.random.default_rng(seed)
    rows = []
    for group in range(n_groups):
        for case in range(cases_per_group):
            case_id = group * cases_per_group + case
            x1 = rng.normal(size=3)
            x2 = rng.normal(size=3)
            utility = 1.2 * x1 - 0.7 * x2 + rng.gumbel(size=3)
            chosen_alt = int(np.argmax(utility)) + 1
            for alt in (1, 2, 3):
                rows.append({
                    "respondent_id": group,
                    "choice_id": case_id,
                    "alt": alt,
                    "choice": alt == chosen_alt,
                    "x1": x1[alt - 1],
                    "x2": x2[alt - 1],
                })
    return pd.DataFrame(rows)


def _run_config(**overrides):
    values = dict(
        name="synthetic_mnl",
        group_column="respondent_id",
        choice_id_column="choice_id",
        choice_column="choice",
        alternative_column="alt",
        utility_variables=("x1", "x2"),
        validation_fraction=0.2,
        test_fraction=0.2,
        random_seed=7,
        max_iterations=1000,
        optimizer="bfgs",
    )
    values.update(overrides)
    return ExperimentConfig(**values)


def test_grouped_split_keeps_groups_whole_and_disjoint():
    frame = _synthetic_choice_frame()
    split = grouped_split(frame, _run_config())
    positions = [set(split.train_idx), set(split.validation_idx), set(split.test_idx)]
    assert positions[0].isdisjoint(positions[1])
    assert positions[0].isdisjoint(positions[2])
    assert positions[1].isdisjoint(positions[2])
    assert set().union(*positions) == set(range(len(frame)))
    groups = [set(split.train_groups), set(split.validation_groups),
              set(split.test_groups)]
    assert groups[0].isdisjoint(groups[1])
    assert groups[0].isdisjoint(groups[2])
    assert groups[1].isdisjoint(groups[2])
    for indices, expected_groups in (
        (split.train_idx, groups[0]),
        (split.validation_idx, groups[1]),
        (split.test_idx, groups[2]),
    ):
        assert len(indices) > 0
        assert set(frame.iloc[indices]["respondent_id"]) == expected_groups


def test_grouped_split_is_reproducible_by_seed():
    frame = _synthetic_choice_frame()
    first = grouped_split(frame, _run_config(random_seed=13))
    same = grouped_split(frame, _run_config(random_seed=13))
    other = grouped_split(frame, _run_config(random_seed=14))
    for name in ("train_idx", "validation_idx", "test_idx"):
        np.testing.assert_array_equal(getattr(first, name), getattr(same, name))
    assert first.train_groups == same.train_groups
    assert first.validation_groups == same.validation_groups
    assert first.test_groups == same.test_groups
    assert first.test_groups != other.test_groups


@pytest.mark.parametrize("fit_intercept", [False, True])
def test_config_driven_mnl_matches_direct_estimator(fit_intercept):
    frame = _synthetic_choice_frame()
    config = _run_config(fit_intercept=fit_intercept)
    result = Experiment(config, frame).run()
    train = frame.iloc[result.split.train_idx]
    direct = MultinomialLogit(_jax=False)
    direct.setup(
        X=train[["x1", "x2"]].to_numpy(dtype=float),
        y=train["choice"].astype(float).to_numpy(),
        varnames=["x1", "x2"],
        alts=train["alt"].to_numpy(),
        ids=train["choice_id"].to_numpy(),
        isvars=[],
        transvars=[],
        avail=None,
        fit_intercept=fit_intercept,
        maxiter=config.max_iterations,
        method="bfgs",
        scipy_optimisation=True,
        l1_penalty=0.0,
        l2_penalty=0.0,
        ftol=1e-6,
        gtol=1e-6,
    )
    direct.fit()
    assert result.model.converged is True
    assert result.model.N == train["choice_id"].nunique()
    assert list(result.model.coeff_names) == list(direct.coeff_names)
    np.testing.assert_allclose(
        result.model.coeff_est, direct.coeff_est, rtol=0, atol=1e-10,
    )
    assert result.model.loglik == pytest.approx(direct.loglik, abs=1e-10)


def test_config_driven_mnl_with_availability_matches_direct_estimator():
    frame = _synthetic_choice_frame()
    frame["available"] = 1.0
    masked_cases = frame["choice_id"].unique()[::2]
    mask_rows = frame["choice_id"].isin(masked_cases) & (frame["alt"] == 3)
    replace = mask_rows & frame["choice"]
    for case in frame.loc[replace, "choice_id"].unique():
        frame.loc[(frame["choice_id"] == case) & (frame["alt"] == 1), "choice"] = True
    frame.loc[replace, "choice"] = False
    frame.loc[mask_rows, "available"] = 0.0
    config = _run_config(availability_column="available")
    result = Experiment(config, frame).run()
    train = frame.iloc[result.split.train_idx]
    direct = MultinomialLogit(_jax=False)
    direct.setup(
        X=train[["x1", "x2"]].to_numpy(dtype=float),
        y=train["choice"].astype(float).to_numpy(),
        varnames=["x1", "x2"],
        alts=train["alt"].to_numpy(),
        ids=train["choice_id"].to_numpy(),
        isvars=[],
        transvars=[],
        avail=train["available"].to_numpy(dtype=float),
        fit_intercept=False,
        maxiter=config.max_iterations,
        method="bfgs",
        scipy_optimisation=True,
        l1_penalty=0.0,
        l2_penalty=0.0,
        ftol=1e-6,
        gtol=1e-6,
    )
    direct.fit()
    assert result.model.converged is True
    assert list(result.model.coeff_names) == list(direct.coeff_names)
    np.testing.assert_allclose(
        result.model.coeff_est, direct.coeff_est, rtol=0, atol=1e-10,
    )
    assert result.model.loglik == pytest.approx(direct.loglik, abs=1e-10)


def test_experiment_run_ignores_test_rows():
    frame = _synthetic_choice_frame()
    config = _run_config()
    first = Experiment(config, frame).run()
    changed = frame.copy()
    test_rows = changed.index[first.split.test_idx]
    changed.loc[test_rows, "x1"] = changed.loc[test_rows, "x1"] * 100.0
    second = Experiment(config, changed).run()
    np.testing.assert_array_equal(first.split.test_idx, second.split.test_idx)
    np.testing.assert_allclose(
        first.model.coeff_est, second.model.coeff_est, rtol=0, atol=1e-12,
    )


def test_experiment_run_validates_data_contract():
    frame = _synthetic_choice_frame()
    with pytest.raises(ValueError, match="utility_variables"):
        Experiment(_run_config(utility_variables=()), frame).run()
    missing_column = frame.drop(columns=["x2"])
    with pytest.raises(ValueError, match="missing required column"):
        Experiment(_run_config(), missing_column).run()


def test_run_manifest_records_config_and_package_versions(
    tmp_path, monkeypatch,
):
    versions = {
        "SearchLibrium": "0.0.320",
        "numpy": "2.0.0",
        "scipy": "1.10.0",
        "pandas": "2.0.0",
    }
    monkeypatch.setattr(
        importlib.metadata, "version", lambda name: versions[name],
    )
    frame = _synthetic_choice_frame()
    config = _run_config()
    manifest_path = tmp_path / "run" / "manifest.json"
    result = Experiment(config, frame).run(manifest_path=manifest_path)
    expected_config = config.to_dict()
    expected_config["utility_variables"] = list(config.utility_variables)
    assert result.manifest == {
        "config": expected_config,
        "package_versions": versions,
        "python_version": platform.python_version(),
    }
    assert json.loads(manifest_path.read_text(encoding="utf-8")) == result.manifest
