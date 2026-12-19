"""Configuration, grouped-split and NumPy MNL run-contract tests."""
import importlib.metadata
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import SearchLibrium.experiment as experiment_module
from SearchLibrium.experiment import (
    Experiment,
    ExperimentResult,
    grouped_cv_splits,
    grouped_split,
    spatial_holdout_split,
    temporal_holdout_split,
)
from SearchLibrium.experiment_config import (
    CONFIG_SCHEMA_VERSION,
    EXECUTION_CAPABILITIES,
    ExperimentConfig,
    supported_validation_methods,
)
from SearchLibrium.multinomial_logit import MultinomialLogit


@pytest.fixture(autouse=True)
def _isolate_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


def test_defaults_and_round_trip(tmp_path):
    config = ExperimentConfig(
        name="mnl_smoke", utility_variables=("x1", "x2"),
    )
    path = tmp_path / "nested" / "config.json"
    config.to_json(path)
    assert ExperimentConfig.from_json(path) == config
    assert json.loads(path.read_text())["test_fraction"] == 0.2
    assert config.utility_variables == ("x1", "x2")


def test_config_schema_version_defaults_and_round_trips(tmp_path):
    assert CONFIG_SCHEMA_VERSION == 1
    config = ExperimentConfig(name="schema_defaults")
    assert config.schema_version == CONFIG_SCHEMA_VERSION
    assert ExperimentConfig.from_dict(
        {"name": "legacy"}
    ).schema_version == CONFIG_SCHEMA_VERSION
    assert ExperimentConfig.from_dict(
        {"name": "explicit", "schema_version": CONFIG_SCHEMA_VERSION}
    ) == ExperimentConfig(name="explicit")

    legacy_yaml = tmp_path / "legacy.yaml"
    legacy_yaml.write_text("name: legacy_yaml\n", encoding="utf-8")
    assert ExperimentConfig.from_yaml(
        legacy_yaml
    ).schema_version == CONFIG_SCHEMA_VERSION

    path = tmp_path / "config.json"
    config.to_json(path)
    assert ExperimentConfig.from_json(path) == config
    assert json.loads(
        path.read_text(encoding="utf-8")
    )["schema_version"] == CONFIG_SCHEMA_VERSION


@pytest.mark.parametrize("version", [0, -1, True, "1", 1.5, None])
def test_invalid_config_schema_versions_rejected(version):
    with pytest.raises(ValueError, match="schema_version"):
        ExperimentConfig.from_dict({"name": "bad", "schema_version": version})
    with pytest.raises(ValueError, match="schema_version"):
        ExperimentConfig(name="bad", schema_version=version)


def test_future_config_schema_version_rejected():
    future = CONFIG_SCHEMA_VERSION + 1
    with pytest.raises(ValueError, match="unsupported config schema_version"):
        ExperimentConfig.from_dict({"name": "future", "schema_version": future})
    with pytest.raises(ValueError, match="unsupported config schema_version"):
        ExperimentConfig(name="future", schema_version=future)


def test_canonical_serialization_is_stable_across_input_order(tmp_path):
    values_a = {
        "name": "canonical",
        "utility_variables": ["x1", "x2"],
        "optimizer": "bfgs",
        "optimizer_options": {"gtol": 1e-5, "maxiter": 250, "ftol": 1e-7},
    }
    values_b = {
        "optimizer_options": {"ftol": 1e-7, "maxiter": 250, "gtol": 1e-5},
        "optimizer": "bfgs",
        "utility_variables": ["x1", "x2"],
        "name": "canonical",
    }
    first = ExperimentConfig.from_dict(values_a)
    second = ExperimentConfig.from_dict(values_b)
    assert first == second
    payload = first.to_dict()
    assert list(payload) == sorted(payload)
    assert payload["schema_version"] == CONFIG_SCHEMA_VERSION
    assert payload["utility_variables"] == ["x1", "x2"]
    assert list(payload["optimizer_options"]) == ["ftol", "gtol", "maxiter"]
    json.dumps(payload, allow_nan=False)
    assert ExperimentConfig.from_dict(payload) == first

    first_path = tmp_path / "first.json"
    second_path = tmp_path / "second.json"
    first.to_json(first_path)
    second.to_json(second_path)
    first_text = first_path.read_text(encoding="utf-8")
    assert first_text == second_path.read_text(encoding="utf-8")
    assert first_text.endswith("\n")
    assert json.loads(first_text) == payload

    yaml_a = tmp_path / "a.yaml"
    yaml_b = tmp_path / "b.yaml"
    yaml_a.write_text(
        "schema_version: 1\n"
        "name: canonical\n"
        "utility_variables: [x1, x2]\n"
        "optimizer: bfgs\n"
        "optimizer_options:\n"
        "  gtol: 1.0e-5\n"
        "  maxiter: 250\n"
        "  ftol: 1.0e-7\n",
        encoding="utf-8",
    )
    yaml_b.write_text(
        "optimizer_options:\n"
        "  maxiter: 250\n"
        "  ftol: 1.0e-7\n"
        "  gtol: 1.0e-5\n"
        "optimizer: bfgs\n"
        "utility_variables: [x1, x2]\n"
        "name: canonical\n",
        encoding="utf-8",
    )
    yaml_first = ExperimentConfig.from_yaml(yaml_a)
    yaml_second = ExperimentConfig.from_yaml(yaml_b)
    assert yaml_first == yaml_second == first
    yaml_json = tmp_path / "yaml.json"
    yaml_second.to_json(yaml_json)
    assert yaml_json.read_text(encoding="utf-8") == first_text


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
    {"validation_method": "temporal_holdout"},
    {"validation_method": "spatial_holdout"},
    {"validation_folds": 1}, {"validation_folds": True},
    {"validation_folds": 2.5}, {"time_column": ""},
    {"time_column": 4}, {"spatial_column": ""},
    {"spatial_column": 4}, {"estimation_objective": "bic"},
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
        ExperimentConfig(
            name="test", model_family="nested_logit", backend="numpy",
            validation_method="grouped_cv",
        ).validate_execution_support()
    with pytest.raises(NotImplementedError, match="not yet validated"):
        ExperimentConfig(
            name="test", model_family="mnl", backend="jax",
            validation_method="temporal_holdout", time_column="time",
        ).validate_execution_support()
    frame = _synthetic_choice_frame()
    with pytest.raises(NotImplementedError, match="not yet validated"):
        Experiment(
            _run_config(model_family="mixed_logit", validation_method="grouped_cv"),
            frame,
        ).run()
    with pytest.raises(NotImplementedError, match="not yet validated"):
        Experiment(
            _run_config(backend="jax", validation_method="grouped_cv"), frame,
        ).run()


def test_supported_configuration_is_not_a_claim_of_fit():
    for overrides in (
        {},
        {"validation_method": "grouped_cv"},
        {"validation_method": "temporal_holdout", "time_column": "time"},
        {"validation_method": "spatial_holdout", "spatial_column": "zone"},
    ):
        config = ExperimentConfig(
            name="test", model_family="mnl", backend="numpy", **overrides,
        )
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


def test_schema_version_appears_in_manifest_and_artifact(tmp_path):
    frame = _synthetic_choice_frame()
    config = _run_config(output_dir=str(tmp_path / "out"))
    manifest_path = tmp_path / "manifest.json"
    result = Experiment(config, frame).run(manifest_path=manifest_path)
    assert result.manifest["config"]["schema_version"] == CONFIG_SCHEMA_VERSION
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["config"]["schema_version"] == CONFIG_SCHEMA_VERSION
    artifact_link = manifest["artifacts"]["run"]
    assert artifact_link == "out/synthetic_mnl_run_artifact.json"
    artifact = json.loads(
        (manifest_path.parent / artifact_link).read_text(encoding="utf-8")
    )
    assert artifact["config_schema_version"] == CONFIG_SCHEMA_VERSION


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
    config = _run_config(output_dir=str(tmp_path / "out"))
    manifest_path = tmp_path / "run" / "manifest.json"
    result = Experiment(config, frame).run(manifest_path=manifest_path)
    artifact_path = (tmp_path / "out" / "synthetic_mnl_run_artifact.json").resolve()
    assert artifact_path.is_file()
    expected_config = config.to_dict()
    expected_config["utility_variables"] = list(config.utility_variables)
    assert result.manifest == {
        "config": expected_config,
        "artifacts": {"run": "../out/synthetic_mnl_run_artifact.json"},
        "package_versions": versions,
        "python_version": platform.python_version(),
    }
    assert json.loads(manifest_path.read_text(encoding="utf-8")) == result.manifest
    artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
    assert artifact["status"] == "success"
    assert artifact["holdout"]["validation_loglik"] == pytest.approx(
        result.validation_loglik
    )


def test_grouped_holdout_run_saves_artifact_linked_from_manifest(tmp_path):
    frame = _synthetic_choice_frame()
    config = _run_config(output_dir=str(tmp_path / "out"))
    manifest_path = tmp_path / "manifest.json"
    result = Experiment(config, frame).run(manifest_path=manifest_path)
    artifact_link = result.manifest["artifacts"]["run"]
    assert artifact_link == "out/synthetic_mnl_run_artifact.json"
    artifact_path = manifest_path.parent / artifact_link
    assert artifact_path.is_file()
    artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
    assert artifact["schema_version"] == 1
    assert artifact["kind"] == "experiment_run"
    assert artifact["name"] == config.name
    assert artifact["status"] == result.status == "success"
    assert artifact["validation_method"] == "grouped_holdout"
    assert artifact["estimation_objective"] == config.estimation_objective
    assert artifact["selection_objective"] == config.selection_objective
    assert artifact["selection_direction"] == "maximize"
    assert artifact["selection_score"] == pytest.approx(result.selection_score)
    assert artifact["folds"] == []
    assert artifact["mean_validation_loglik"] is None
    assert artifact["mean_validation_log_loss"] is None
    holdout = artifact["holdout"]
    assert holdout["validation_loglik"] == pytest.approx(result.validation_loglik)
    assert holdout["validation_log_loss"] == pytest.approx(
        result.validation_log_loss
    )
    assert list(holdout["coefficients"]) == list(result.model.coeff_names)
    np.testing.assert_allclose(
        list(holdout["coefficients"].values()), result.model.coeff_est,
        rtol=0, atol=1e-15,
    )
    assert holdout["diagnostics"]["converged"] is True
    assert holdout["diagnostics"]["loglik"] == pytest.approx(result.model.loglik)
    assert holdout["diagnostics"]["bic"] == pytest.approx(result.model.bic)


def test_manifest_artifact_link_without_manifest_path_is_relative_to_cwd(tmp_path):
    frame = _synthetic_choice_frame()
    config = _run_config(output_dir=str(tmp_path / "out"))
    result = Experiment(config, frame).run()
    artifact_link = result.manifest["artifacts"]["run"]
    assert artifact_link == "out/synthetic_mnl_run_artifact.json"
    assert not Path(artifact_link).is_absolute()
    artifact_path = Path.cwd() / artifact_link
    assert artifact_path.is_file()
    assert artifact_path.resolve() == (
        tmp_path / "out" / "synthetic_mnl_run_artifact.json"
    ).resolve()
    artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
    assert artifact["status"] == result.status == "success"


def test_grouped_cv_run_saves_fold_coefficients_and_scores(tmp_path):
    frame = _synthetic_choice_frame()
    config = _run_config(
        validation_method="grouped_cv", validation_folds=3,
        output_dir=str(tmp_path / "out"),
    )
    manifest_path = tmp_path / "manifest.json"
    result = Experiment(config, frame).run(manifest_path=manifest_path)
    artifact_path = manifest_path.parent / result.manifest["artifacts"]["run"]
    assert artifact_path.is_file()
    artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
    assert artifact["status"] == result.status == "success"
    assert artifact["validation_method"] == "grouped_cv"
    assert artifact["holdout"] is None
    assert artifact["mean_validation_loglik"] == pytest.approx(
        result.mean_validation_loglik
    )
    assert artifact["mean_validation_log_loss"] == pytest.approx(
        result.validation_log_loss
    )
    assert artifact["selection_score"] == pytest.approx(result.selection_score)
    assert [entry["fold"] for entry in artifact["folds"]] == [0, 1, 2]
    for entry, fold in zip(artifact["folds"], result.folds):
        assert entry["fold"] == fold.fold
        assert entry["validation_loglik"] == pytest.approx(
            fold.validation_loglik
        )
        assert entry["validation_log_loss"] == pytest.approx(
            fold.validation_log_loss
        )
        assert list(entry["coefficients"]) == list(fold.model.coeff_names)
        np.testing.assert_allclose(
            list(entry["coefficients"].values()), fold.model.coeff_est,
            rtol=0, atol=1e-15,
        )
        assert entry["diagnostics"]["converged"] is True
        assert entry["diagnostics"]["loglik"] == pytest.approx(
            fold.model.loglik
        )


def test_temporal_holdout_run_saves_artifact(tmp_path):
    frame = _synthetic_choice_frame(n_groups=8, seed=46)
    frame["time"] = frame["respondent_id"]
    config = _run_config(
        validation_method="temporal_holdout", time_column="time",
        output_dir=str(tmp_path / "out"),
    )
    manifest_path = tmp_path / "manifest.json"
    result = Experiment(config, frame).run(manifest_path=manifest_path)
    artifact_path = manifest_path.parent / result.manifest["artifacts"]["run"]
    assert artifact_path.is_file()
    artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
    assert artifact["validation_method"] == "temporal_holdout"
    assert artifact["status"] == result.status == "success"
    assert artifact["holdout"]["validation_loglik"] == pytest.approx(
        result.validation_loglik
    )
    assert list(artifact["holdout"]["coefficients"]) == list(
        result.model.coeff_names
    )


def test_run_artifact_does_not_copy_row_level_data(tmp_path):
    frame = _synthetic_choice_frame()
    frame["respondent_id"] = frame["respondent_id"].map(
        lambda value: f"respondent_secret_{value}"
    )
    frame["choice_id"] = frame["choice_id"].map(
        lambda value: f"choice_secret_{value}"
    )
    frame["private_note"] = "row_level_secret"
    config = _run_config(output_dir=str(tmp_path / "out"))
    manifest_path = tmp_path / "manifest.json"
    result = Experiment(config, frame).run(manifest_path=manifest_path)
    artifact_link = result.manifest["artifacts"]["run"]
    assert not Path(artifact_link).is_absolute()
    artifact_text = (
        manifest_path.parent / artifact_link
    ).read_text(encoding="utf-8")
    manifest_text = json.dumps(result.manifest)
    for secret in (
        "respondent_secret_", "choice_secret_", "row_level_secret",
    ):
        assert secret not in artifact_text
        assert secret not in manifest_text
    artifact = json.loads(artifact_text)
    for key in (
        "rows", "indices", "split", "train_idx", "validation_idx",
        "test_idx", "train_groups", "validation_groups", "test_groups",
        "respondent_id", "choice_id", "choice", "alt",
    ):
        assert key not in artifact


def test_run_artifact_records_failed_status(tmp_path, monkeypatch):
    frame = _synthetic_choice_frame()
    config = _run_config(output_dir=str(tmp_path / "out"))
    monkeypatch.setattr(
        experiment_module, "_selection_score",
        lambda *args, **kwargs: (None, "failed"),
    )
    manifest_path = tmp_path / "manifest.json"
    result = Experiment(config, frame).run(manifest_path=manifest_path)
    artifact_path = manifest_path.parent / result.manifest["artifacts"]["run"]
    artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
    assert result.status == "failed"
    assert artifact["status"] == "failed"
    assert artifact["selection_score"] is None
    assert artifact["holdout"]["coefficients"]
    assert artifact["holdout"]["diagnostics"]["converged"] is True


def test_save_model_false_skips_artifact_but_keeps_manifest(tmp_path):
    frame = _synthetic_choice_frame()
    output_dir = tmp_path / "out"
    config = _run_config(output_dir=str(output_dir), save_model=False)
    result = Experiment(config, frame).run()
    assert result.manifest["artifacts"] == {}
    assert not output_dir.exists()


def _direct_train_fit(frame, train_idx, config):
    train = frame.iloc[train_idx]
    direct = MultinomialLogit(_jax=False)
    direct.setup(
        X=train[list(config.utility_variables)].to_numpy(dtype=float),
        y=train[config.choice_column].astype(float).to_numpy(),
        varnames=list(config.utility_variables),
        alts=train[config.alternative_column].to_numpy(),
        ids=train[config.choice_id_column].to_numpy(),
        isvars=[],
        transvars=[],
        avail=None,
        fit_intercept=config.fit_intercept,
        maxiter=config.max_iterations,
        method="bfgs",
        scipy_optimisation=True,
        l1_penalty=0.0,
        l2_penalty=0.0,
        ftol=1e-6,
        gtol=1e-6,
    )
    direct.fit()
    return direct


def test_grouped_cv_splits_keep_groups_whole_and_isolate_test():
    frame = _synthetic_choice_frame()
    config = _run_config(validation_method="grouped_cv", validation_folds=3)
    splits = grouped_cv_splits(frame, config)
    assert len(splits) == 3
    all_groups = set(frame["respondent_id"])
    test_groups = set(splits[0].test_groups)
    assert test_groups
    validated_groups = []
    for split in splits:
        train_groups = set(split.train_groups)
        validation_groups = set(split.validation_groups)
        assert train_groups
        assert validation_groups
        assert set(split.test_groups) == test_groups
        assert train_groups.isdisjoint(validation_groups)
        assert train_groups.isdisjoint(test_groups)
        assert validation_groups.isdisjoint(test_groups)
        assert train_groups | validation_groups | test_groups == all_groups
        train_idx = set(split.train_idx)
        validation_idx = set(split.validation_idx)
        test_idx = set(split.test_idx)
        assert train_idx.isdisjoint(validation_idx)
        assert train_idx.isdisjoint(test_idx)
        assert validation_idx.isdisjoint(test_idx)
        assert train_idx | validation_idx | test_idx == set(range(len(frame)))
        assert set(frame.iloc[split.train_idx]["respondent_id"]) == train_groups
        assert (
            set(frame.iloc[split.validation_idx]["respondent_id"])
            == validation_groups
        )
        assert set(frame.iloc[split.test_idx]["respondent_id"]) == test_groups
        validated_groups.append(validation_groups)
    combined_validation = set().union(*validated_groups)
    assert combined_validation.isdisjoint(test_groups)
    assert combined_validation | test_groups == all_groups
    assert (
        sum(len(groups) for groups in validated_groups)
        == len(combined_validation)
    )


def test_grouped_cv_splits_are_reproducible_by_seed():
    frame = _synthetic_choice_frame()
    settings = dict(
        validation_method="grouped_cv", validation_folds=3, random_seed=13,
    )
    first = grouped_cv_splits(frame, _run_config(**settings))
    same = grouped_cv_splits(frame, _run_config(**settings))
    other = grouped_cv_splits(frame, _run_config(**{**settings, "random_seed": 14}))
    for left, right in zip(first, same):
        for name in ("train_idx", "validation_idx", "test_idx"):
            np.testing.assert_array_equal(getattr(left, name), getattr(right, name))
        assert left.train_groups == right.train_groups
        assert left.validation_groups == right.validation_groups
        assert left.test_groups == right.test_groups
    assert any(
        not np.array_equal(left.train_idx, right.train_idx)
        or not np.array_equal(left.validation_idx, right.validation_idx)
        for left, right in zip(first, other)
    )


def test_grouped_cv_run_matches_direct_estimator_and_aggregates_scores():
    frame = _synthetic_choice_frame()
    config = _run_config(validation_method="grouped_cv", validation_folds=3)
    result = Experiment(config, frame).run()
    assert result.model is None
    assert result.split is None
    assert result.validation_loglik is None
    assert len(result.folds) == 3
    assert [fold.fold for fold in result.folds] == [0, 1, 2]
    assert result.mean_validation_loglik == pytest.approx(
        np.mean([fold.validation_loglik for fold in result.folds])
    )
    for fold in result.folds:
        assert fold.model.converged is True
        assert np.isfinite(fold.validation_loglik)
        assert set(fold.split.test_idx).isdisjoint(fold.split.train_idx)
        assert set(fold.split.test_idx).isdisjoint(fold.split.validation_idx)
        assert set(fold.split.train_idx).isdisjoint(fold.split.validation_idx)
    fold = result.folds[0]
    direct = _direct_train_fit(frame, fold.split.train_idx, config)
    assert list(fold.model.coeff_names) == list(direct.coeff_names)
    np.testing.assert_allclose(
        fold.model.coeff_est, direct.coeff_est, rtol=0, atol=1e-10,
    )
    assert fold.model.loglik == pytest.approx(direct.loglik, abs=1e-10)
    train = frame.iloc[fold.split.train_idx]
    assert fold.model.N == train["choice_id"].nunique()


def test_grouped_cv_run_ignores_test_rows():
    frame = _synthetic_choice_frame()
    config = _run_config(validation_method="grouped_cv", validation_folds=3)
    first = Experiment(config, frame).run()
    changed = frame.copy()
    test_rows = changed.index[first.folds[0].split.test_idx]
    changed.loc[test_rows, "x1"] *= 100.0
    second = Experiment(config, changed).run()
    for left, right in zip(first.folds, second.folds):
        np.testing.assert_allclose(
            left.model.coeff_est, right.model.coeff_est, rtol=0, atol=1e-12,
        )
        assert left.validation_loglik == pytest.approx(
            right.validation_loglik, abs=1e-12,
        )


def test_grouped_cv_rejects_too_many_folds_and_missing_groups():
    frame = _synthetic_choice_frame(n_groups=6)
    config = _run_config(validation_method="grouped_cv", validation_folds=6)
    with pytest.raises(ValueError, match="non-test groups"):
        Experiment(config, frame).run()
    missing = frame.drop(columns=["respondent_id"])
    with pytest.raises(ValueError, match="group column"):
        grouped_cv_splits(
            missing,
            _run_config(validation_method="grouped_cv", validation_folds=2),
        )


def test_temporal_holdout_split_orders_rows_and_keeps_groups_whole():
    frame = _synthetic_choice_frame(n_groups=8, seed=43)
    frame["time"] = frame["respondent_id"]
    reordered = pd.concat(
        [
            frame[frame["respondent_id"] == group]
            for group in reversed(range(8))
        ],
        ignore_index=True,
    )
    config = _run_config(
        validation_method="temporal_holdout", time_column="time",
    )
    split = temporal_holdout_split(reordered, config)
    train_idx = set(split.train_idx)
    validation_idx = set(split.validation_idx)
    test_idx = set(split.test_idx)
    assert train_idx.isdisjoint(validation_idx)
    assert train_idx.isdisjoint(test_idx)
    assert validation_idx.isdisjoint(test_idx)
    assert train_idx | validation_idx | test_idx == set(range(len(reordered)))
    assert set(split.train_groups) == {0, 1, 2, 3, 4}
    assert set(split.validation_groups) == {5}
    assert set(split.test_groups) == {6, 7}
    for indices, expected in (
        (split.train_idx, set(split.train_groups)),
        (split.validation_idx, set(split.validation_groups)),
        (split.test_idx, set(split.test_groups)),
    ):
        assert set(reordered.iloc[indices]["respondent_id"]) == expected
    train_times = reordered.iloc[split.train_idx]["time"]
    validation_times = reordered.iloc[split.validation_idx]["time"]
    test_times = reordered.iloc[split.test_idx]["time"]
    assert train_times.max() < validation_times.min()
    assert validation_times.max() < test_times.min()


def test_temporal_holdout_adjusts_cutoffs_around_spanning_group():
    frame = _synthetic_choice_frame(n_groups=8, seed=44)
    frame["time"] = frame["respondent_id"].map(
        {0: 1, 1: 2, 2: 3, 3: 4, 4: 5, 5: 6, 6: 7, 7: 9}
    )
    group_cases = frame.loc[
        frame["respondent_id"] == 3, "choice_id"
    ].unique()
    assert len(group_cases) == 2
    frame.loc[
        (frame["respondent_id"] == 3) & (frame["choice_id"] == group_cases[1]),
        "time",
    ] = 8
    config = _run_config(
        validation_method="temporal_holdout", time_column="time",
    )
    split = temporal_holdout_split(frame, config)
    assert set(split.train_groups) == {0, 1, 2}
    assert set(split.validation_groups) == {3, 4, 5, 6}
    assert set(split.test_groups) == {7}
    for indices, expected in (
        (split.train_idx, set(split.train_groups)),
        (split.validation_idx, set(split.validation_groups)),
        (split.test_idx, set(split.test_groups)),
    ):
        assert set(frame.iloc[indices]["respondent_id"]) == expected
    train_times = frame.iloc[split.train_idx]["time"]
    validation_times = frame.iloc[split.validation_idx]["time"]
    test_times = frame.iloc[split.test_idx]["time"]
    assert train_times.max() < validation_times.min()
    assert validation_times.max() < test_times.min()


def test_spatial_holdout_split_keeps_spatial_units_and_groups_whole():
    frame = _synthetic_choice_frame(n_groups=12, seed=48)
    frame["zone"] = frame["respondent_id"] % 4
    config = _run_config(
        validation_method="spatial_holdout", spatial_column="zone",
        validation_fraction=0.25, test_fraction=0.25, random_seed=13,
    )
    split = spatial_holdout_split(frame, config)
    partitions = [split.train_idx, split.validation_idx, split.test_idx]
    positions = [set(part) for part in partitions]
    assert positions[0].isdisjoint(positions[1])
    assert positions[0].isdisjoint(positions[2])
    assert positions[1].isdisjoint(positions[2])
    assert set().union(*positions) == set(range(len(frame)))
    zone_sets = [set(frame.iloc[part]["zone"]) for part in partitions]
    assert zone_sets[0].isdisjoint(zone_sets[1])
    assert zone_sets[0].isdisjoint(zone_sets[2])
    assert zone_sets[1].isdisjoint(zone_sets[2])
    assert set().union(*zone_sets) == {0, 1, 2, 3}
    group_sets = [
        set(split.train_groups), set(split.validation_groups),
        set(split.test_groups),
    ]
    for indices, expected in zip(partitions, group_sets):
        assert len(indices) > 0
        assert set(frame.iloc[indices]["respondent_id"]) == expected
    assert group_sets[0].isdisjoint(group_sets[1])
    assert group_sets[0].isdisjoint(group_sets[2])
    assert group_sets[1].isdisjoint(group_sets[2])
    same = spatial_holdout_split(frame, config)
    for name in ("train_idx", "validation_idx", "test_idx"):
        np.testing.assert_array_equal(
            getattr(split, name), getattr(same, name),
        )


def test_spatial_holdout_validates_spatial_data():
    frame = _synthetic_choice_frame(n_groups=12, seed=49)
    frame["zone"] = frame["respondent_id"] % 3
    config = _run_config(
        validation_method="spatial_holdout", spatial_column="zone",
    )
    with pytest.raises(ValueError, match="missing required column"):
        Experiment(config, frame.drop(columns=["zone"])).run()
    missing = frame.copy()
    missing.loc[missing.index[0], "zone"] = np.nan
    with pytest.raises(ValueError, match="contains missing values"):
        spatial_holdout_split(missing, config)
    spanning = frame.copy()
    spanning.loc[spanning.index[0], "zone"] = 99
    with pytest.raises(ValueError, match="more than one spatial unit"):
        spatial_holdout_split(spanning, config)
    few = frame.copy()
    few["zone"] = 0
    with pytest.raises(ValueError, match="at least 3 spatial units"):
        spatial_holdout_split(few, config)


def test_spatial_holdout_run_matches_direct_estimator(tmp_path):
    frame = _synthetic_choice_frame(n_groups=24, seed=49)
    frame["zone"] = frame["respondent_id"] % 4
    config = _run_config(
        validation_method="spatial_holdout", spatial_column="zone",
        output_dir=str(tmp_path / "out"),
    )
    manifest_path = tmp_path / "manifest.json"
    result = Experiment(config, frame).run(manifest_path=manifest_path)
    assert result.status == "success"
    assert result.split is not None
    assert result.model is not None and result.model.converged
    assert np.isfinite(result.validation_loglik)
    direct = _direct_train_fit(frame, result.split.train_idx, config)
    np.testing.assert_allclose(
        result.model.coeff_est, direct.coeff_est, rtol=0, atol=1e-10,
    )
    artifact_path = manifest_path.parent / result.manifest["artifacts"]["run"]
    artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
    assert artifact["status"] == "success"
    assert artifact["validation_method"] == "spatial_holdout"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["config"]["spatial_column"] == "zone"
    changed = frame.copy()
    changed.loc[changed.index[result.split.test_idx], "x1"] *= 100.0
    second = Experiment(config, changed).run()
    np.testing.assert_allclose(
        result.model.coeff_est, second.model.coeff_est, rtol=0, atol=1e-12,
    )


def test_temporal_holdout_rejects_split_when_group_crosses_every_cutoff():
    frame = _synthetic_choice_frame(n_groups=4, seed=45)
    frame["time"] = frame["respondent_id"].map({0: 1, 1: 2, 2: 3, 3: 4})
    group_cases = frame.loc[
        frame["respondent_id"] == 0, "choice_id"
    ].unique()
    frame.loc[
        (frame["respondent_id"] == 0) & (frame["choice_id"] == group_cases[1]),
        "time",
    ] = 100
    config = _run_config(
        validation_method="temporal_holdout", time_column="time",
    )
    with pytest.raises(ValueError, match="two time cutoffs"):
        temporal_holdout_split(frame, config)


def test_temporal_holdout_run_matches_direct_estimator_and_ignores_test_rows():
    frame = _synthetic_choice_frame(n_groups=8, seed=46)
    frame["time"] = frame["respondent_id"]
    config = _run_config(
        validation_method="temporal_holdout", time_column="time",
    )
    result = Experiment(config, frame).run()
    assert result.model is not None
    assert result.split is not None
    assert result.folds == ()
    assert result.mean_validation_loglik is None
    assert result.model.converged is True
    assert np.isfinite(result.validation_loglik)
    direct = _direct_train_fit(frame, result.split.train_idx, config)
    assert list(result.model.coeff_names) == list(direct.coeff_names)
    np.testing.assert_allclose(
        result.model.coeff_est, direct.coeff_est, rtol=0, atol=1e-10,
    )
    assert result.model.loglik == pytest.approx(direct.loglik, abs=1e-10)
    train = frame.iloc[result.split.train_idx]
    assert result.model.N == train["choice_id"].nunique()
    changed = frame.copy()
    test_rows = changed.index[result.split.test_idx]
    changed.loc[test_rows, "x1"] *= 100.0
    second = Experiment(config, changed).run()
    np.testing.assert_allclose(
        result.model.coeff_est, second.model.coeff_est, rtol=0, atol=1e-12,
    )
    assert result.validation_loglik == pytest.approx(
        second.validation_loglik, abs=1e-12,
    )


def test_temporal_holdout_validates_time_data():
    frame = _synthetic_choice_frame(n_groups=6, seed=47)
    config = _run_config(
        validation_method="temporal_holdout", time_column="time",
    )
    with pytest.raises(ValueError, match="missing required column"):
        Experiment(config, frame).run()
    frame["time"] = frame["respondent_id"]
    missing = frame.copy()
    missing.loc[missing.index[0], "time"] = np.nan
    with pytest.raises(ValueError, match="contains missing values"):
        temporal_holdout_split(missing, config)
    mixed_case = frame.copy()
    mixed_case.loc[mixed_case.index[0], "time"] = 999
    with pytest.raises(ValueError, match="single time value"):
        temporal_holdout_split(mixed_case, config)
    unorderable = frame.copy()
    unorderable["time"] = unorderable["time"].astype(object)
    unorderable.loc[unorderable["respondent_id"] == 0, "time"] = "early"
    with pytest.raises(ValueError, match="mutually comparable"):
        temporal_holdout_split(unorderable, config)


def _forbid_fit(monkeypatch):
    def fail_fit(*args, **kwargs):
        raise AssertionError("fit must not run after a preflight failure")

    monkeypatch.setattr(experiment_module, "_fit_and_score", fail_fit)


def test_selection_objective_and_optimizer_options_round_trip(tmp_path):
    config = _run_config(
        selection_objective="bic",
        optimizer="bfgs",
        optimizer_options={"maxiter": 250, "ftol": 1e-7, "gtol": 1e-5},
    )
    assert config.estimation_objective == "maximum_likelihood"
    assert config.selection_direction == "minimize"
    json_path = tmp_path / "config.json"
    config.to_json(json_path)
    assert ExperimentConfig.from_json(json_path) == config
    yaml_config = ExperimentConfig(
        name="mnl_yaml",
        utility_variables=("x1", "x2"),
        selection_objective="bic",
        optimizer="bfgs",
        optimizer_options={"maxiter": 250, "ftol": 1e-7, "gtol": 1e-5},
    )
    yaml_path = tmp_path / "config.yaml"
    yaml_path.write_text(
        "name: mnl_yaml\n"
        "utility_variables:\n"
        "  - x1\n"
        "  - x2\n"
        "selection_objective: bic\n"
        "optimizer: bfgs\n"
        "optimizer_options:\n"
        "  maxiter: 250\n"
        "  ftol: 1.0e-7\n"
        "  gtol: 1.0e-5\n",
        encoding="utf-8",
    )
    loaded = ExperimentConfig.from_yaml(yaml_path)
    assert loaded == yaml_config
    assert loaded.optimizer_options == {
        "maxiter": 250, "ftol": 1e-7, "gtol": 1e-5,
    }


def test_selection_objectives_do_not_change_the_fitted_model():
    frame = _synthetic_choice_frame()
    results = {
        objective: Experiment(
            _run_config(selection_objective=objective), frame,
        ).run()
        for objective in (
            "validation_loglikelihood", "validation_log_loss", "bic",
        )
    }
    reference = results["validation_loglikelihood"]
    assert reference.status == "success"
    assert reference.selection_direction == "maximize"
    assert reference.selection_score == pytest.approx(reference.validation_loglik)

    log_loss = results["validation_log_loss"]
    n_validation_cases = len(
        frame.iloc[reference.split.validation_idx]["choice_id"].unique()
    )
    assert log_loss.status == "success"
    assert log_loss.selection_direction == "minimize"
    assert log_loss.selection_score == pytest.approx(log_loss.validation_log_loss)
    assert log_loss.validation_log_loss == pytest.approx(
        -log_loss.validation_loglik / n_validation_cases
    )

    bic = results["bic"]
    assert bic.status == "success"
    assert bic.selection_direction == "minimize"
    assert bic.selection_score == pytest.approx(bic.model.bic)

    for result in results.values():
        assert result.config.estimation_objective == "maximum_likelihood"
        np.testing.assert_allclose(
            result.model.coeff_est, reference.model.coeff_est,
            rtol=0, atol=1e-12,
        )
        assert result.model.loglik == pytest.approx(reference.model.loglik, abs=1e-12)


def test_grouped_cv_selection_scores_use_configured_objective():
    frame = _synthetic_choice_frame()
    bic = Experiment(
        _run_config(
            validation_method="grouped_cv", validation_folds=3,
            selection_objective="bic",
        ),
        frame,
    ).run()
    assert bic.status == "success"
    assert bic.selection_direction == "minimize"
    assert bic.selection_score == pytest.approx(
        np.mean([fold.model.bic for fold in bic.folds])
    )
    loss = Experiment(
        _run_config(
            validation_method="grouped_cv", validation_folds=3,
            selection_objective="validation_log_loss",
        ),
        frame,
    ).run()
    assert loss.status == "success"
    assert loss.selection_direction == "minimize"
    assert loss.validation_log_loss == pytest.approx(
        np.mean([fold.validation_log_loss for fold in loss.folds])
    )
    assert loss.selection_score == pytest.approx(loss.validation_log_loss)


def test_temporal_holdout_selection_score_uses_configured_objective():
    frame = _synthetic_choice_frame(n_groups=8, seed=46)
    frame["time"] = frame["respondent_id"]
    result = Experiment(
        _run_config(
            validation_method="temporal_holdout", time_column="time",
            selection_objective="bic",
        ),
        frame,
    ).run()
    assert result.status == "success"
    assert result.selection_direction == "minimize"
    assert result.selection_score == pytest.approx(result.model.bic)


def test_capability_table_is_explicit():
    methods = frozenset({
        "grouped_holdout", "grouped_cv", "temporal_holdout",
        "spatial_holdout",
    })
    assert set(EXECUTION_CAPABILITIES) == {
        ("mnl", "numpy"), ("bi_acdc_cl", "numpy"), ("bi_acdc_mxl", "numpy"),
    }
    assert supported_validation_methods("mnl", "numpy") == methods
    assert supported_validation_methods("bi_acdc_cl", "numpy") == methods
    assert supported_validation_methods("bi_acdc_mxl", "numpy") == methods
    assert supported_validation_methods("mnl", "jax") == frozenset()
    assert supported_validation_methods("bi_acdc_cl", "jax") == frozenset()
    assert supported_validation_methods("nested_logit", "numpy") == frozenset()


def test_new_public_helpers_are_exported():
    import SearchLibrium

    for name in (
        "CONFIG_SCHEMA_VERSION", "EXECUTION_CAPABILITIES",
        "supported_validation_methods", "CandidateResult",
        "CandidateSearchResult", "spatial_holdout_split",
    ):
        assert name in SearchLibrium.__all__
        assert getattr(SearchLibrium, name) is not None


def test_optimizer_options_are_passed_to_estimator():
    frame = _synthetic_choice_frame()
    config = _run_config(
        optimizer="bfgs",
        optimizer_options={"maxiter": 350, "ftol": 1e-7, "gtol": 1e-5},
    )
    result = Experiment(config, frame).run()
    assert result.status == "success"
    assert result.model.maxiter == 350
    assert result.model.ftol == 1e-7
    assert result.model.gtol == 1e-5


@pytest.mark.parametrize("bad_options", [
    {"unknown": 1},
    {"maxiter": 0},
    {"maxiter": True},
    {"maxiter": 2.5},
    {"ftol": 0},
    {"ftol": -1e-6},
    {"ftol": True},
    {"ftol": "1e-6"},
    {"ftol": float("nan")},
    {"gtol": float("inf")},
    {"gtol": None},
])
def test_invalid_optimizer_options_fail_before_fitting(
    bad_options, tmp_path, monkeypatch,
):
    frame = _synthetic_choice_frame()
    output_dir = tmp_path / "out"
    config = _run_config(
        output_dir=str(output_dir), optimizer_options=bad_options,
    )
    _forbid_fit(monkeypatch)
    with pytest.raises(ValueError, match="optimizer"):
        Experiment(config, frame).run()
    assert not output_dir.exists()


def test_optimizer_options_must_be_a_mapping():
    with pytest.raises(ValueError, match="optimizer_options must be a mapping"):
        _run_config(optimizer_options=["ftol"])


def test_unsafe_output_dir_fails_before_fitting(tmp_path, monkeypatch):
    frame = _synthetic_choice_frame()
    _forbid_fit(monkeypatch)
    traversal_target = tmp_path / "escape"
    for value in (
        str(tmp_path / "nested" / ".." / "escape"),
        "bad\x00dir",
    ):
        with pytest.raises(ValueError, match="output_dir"):
            Experiment(_run_config(output_dir=value), frame).run()
    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory", encoding="utf-8")
    with pytest.raises(ValueError, match="existing file"):
        Experiment(_run_config(output_dir=str(blocker)), frame).run()
    assert not traversal_target.exists()


def test_unsafe_manifest_path_fails_before_fitting(tmp_path, monkeypatch):
    frame = _synthetic_choice_frame()
    _forbid_fit(monkeypatch)
    output_dir = tmp_path / "out"
    config = _run_config(output_dir=str(output_dir))
    traversal_target = tmp_path / "escape.json"
    for value in (
        tmp_path / "nested" / ".." / "escape.json",
        "bad\x00.json",
    ):
        with pytest.raises(ValueError, match="manifest_path"):
            Experiment(config, frame).run(manifest_path=value)
    with pytest.raises(ValueError, match="existing directory"):
        Experiment(config, frame).run(manifest_path=tmp_path)
    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory", encoding="utf-8")
    with pytest.raises(ValueError, match="parent path is not a directory"):
        Experiment(config, frame).run(manifest_path=blocker / "manifest.json")
    assert not traversal_target.exists()
    assert not output_dir.exists()


def test_valid_relative_output_paths_work(tmp_path, monkeypatch):
    frame = _synthetic_choice_frame()
    monkeypatch.chdir(tmp_path)
    config = _run_config(output_dir="results")
    result = Experiment(config, frame).run(manifest_path="nested/run.json")
    manifest_path = tmp_path / "nested" / "run.json"
    assert result.status == "success"
    assert manifest_path.is_file()
    assert json.loads(manifest_path.read_text(encoding="utf-8")) == result.manifest
    artifact_link = result.manifest["artifacts"]["run"]
    assert artifact_link == "../results/synthetic_mnl_run_artifact.json"
    artifact_path = (manifest_path.parent / artifact_link).resolve()
    assert artifact_path.is_file()
    assert artifact_path.parent == (tmp_path / "results").resolve()
    assert json.loads(artifact_path.read_text(encoding="utf-8"))["status"] == "success"


@pytest.mark.parametrize("objective,direction", [
    ("validation_loglikelihood", "maximize"),
    ("validation_log_loss", "minimize"),
    ("bic", "minimize"),
])
def test_candidate_search_ranks_by_configured_direction(objective, direction):
    frame = _synthetic_choice_frame()
    configs = [
        _run_config(
            name="both", utility_variables=("x1", "x2"),
            selection_objective=objective,
        ),
        _run_config(
            name="x1_only", utility_variables=("x1",),
            selection_objective=objective,
        ),
        _run_config(
            name="x2_only", utility_variables=("x2",),
            selection_objective=objective,
        ),
    ]
    search = Experiment(configs[0], frame).search_candidates(configs)
    assert search.status == "success"
    assert search.selection_objective == objective
    assert search.selection_direction == direction
    successful = [c for c in search.candidates if c.status == "success"]
    assert len(successful) == len(configs)
    assert all(candidate.selection_direction == direction for candidate in successful)
    assert all(
        candidate.result is not None and candidate.result.status == "success"
        for candidate in successful
    )
    if direction == "maximize":
        expected = max(candidate.selection_score for candidate in successful)
    else:
        expected = min(candidate.selection_score for candidate in successful)
    assert search.best is not None
    assert search.best.selection_score == pytest.approx(expected)


def test_candidate_search_tie_prefers_earliest_candidate():
    frame = _synthetic_choice_frame()
    first = _run_config(name="first")
    second = _run_config(name="second")
    search = Experiment(first, frame).search_candidates([first, second])
    assert search.status == "success"
    assert [candidate.status for candidate in search.candidates] == [
        "success", "success",
    ]
    assert search.candidates[0].selection_score == pytest.approx(
        search.candidates[1].selection_score
    )
    assert search.best is not None
    assert search.best.index == 0
    assert search.best.name == "first"


def test_candidate_search_records_failure_and_never_picks_it():
    frame = _synthetic_choice_frame()
    good = _run_config(name="good")
    bad = _run_config(name="bad", utility_variables=("missing_variable",))
    search = Experiment(good, frame).search_candidates([bad, good])
    assert search.status == "success"
    assert search.candidates[0].status == "failed"
    assert search.candidates[0].selection_score is None
    assert search.candidates[0].error is not None
    assert "missing required column" in search.candidates[0].error
    assert search.candidates[0].result is None
    assert search.candidates[1].status == "success"
    assert search.best is not None
    assert search.best.index == 1
    assert search.failed == (search.candidates[0],)
    all_failed = Experiment(bad, frame).search_candidates([bad])
    assert all_failed.status == "failed"
    assert all_failed.best is None
    assert all_failed.failed == all_failed.candidates


def test_candidate_search_saves_comparison_history(tmp_path):
    frame = _synthetic_choice_frame()
    first = _run_config(name="first", output_dir=str(tmp_path / "out"))
    second = _run_config(
        name="x1_only", utility_variables=("x1",),
        output_dir=str(tmp_path / "out"),
    )
    search = Experiment(first, frame).search_candidates([first, second])
    assert search.status == "success"
    assert search.history_path == "out/first_search_history.json"
    history_path = tmp_path / "out" / "first_search_history.json"
    assert history_path.is_file()
    history = json.loads(history_path.read_text(encoding="utf-8"))
    assert history["kind"] == "candidate_search"
    assert history["status"] == "success"
    assert history["selection_objective"] == "validation_loglikelihood"
    assert history["selection_direction"] == "maximize"
    assert history["best"]["name"] == search.best.name
    by_name = {entry["name"]: entry for entry in history["candidates"]}
    assert by_name["first"]["status"] == "success"
    assert by_name["first"]["selection_score"] == pytest.approx(
        search.candidates[0].selection_score
    )
    assert by_name["first"]["converged"] is True
    assert by_name["first"]["trace"] == []
    assert by_name["x1_only"]["status"] == "success"

    disabled = _run_config(
        name="disabled", output_dir=str(tmp_path / "disabled"),
        save_search_history=False, save_model=False,
    )
    disabled_search = Experiment(disabled, frame).search_candidates([disabled])
    assert disabled_search.history_path is None
    assert not (tmp_path / "disabled").exists()


def test_candidate_search_marks_run_without_score_as_failed(monkeypatch):
    frame = _synthetic_choice_frame()
    config = _run_config(name="failed")
    failed_result = ExperimentResult(
        config=config,
        model=None,
        split=None,
        manifest={},
        selection_score=None,
        selection_direction=config.selection_direction,
        status="failed",
    )
    monkeypatch.setattr(
        Experiment,
        "run",
        lambda self, data=None, manifest_path=None: failed_result,
    )
    search = Experiment(config, frame).search_candidates([config])
    assert search.status == "failed"
    assert search.best is None
    assert search.candidates[0].status == "failed"
    assert "finite selection score" in search.candidates[0].error
    assert search.candidates[0].result is failed_result


@pytest.mark.parametrize("change", [
    {"selection_objective": "bic"},
    {"validation_method": "grouped_cv"},
    {"spatial_column": "zone"},
    {"random_seed": 99},
])
def test_candidate_search_rejects_incomparable_configs(change, monkeypatch):
    frame = _synthetic_choice_frame()
    first = _run_config(name="first")
    second = _run_config(name="second", **change)

    def fail_run(*args, **kwargs):
        raise AssertionError("candidate run must not start when settings differ")

    monkeypatch.setattr(Experiment, "run", fail_run)
    with pytest.raises(ValueError, match="differing fields"):
        Experiment(first, frame).search_candidates([first, second])
