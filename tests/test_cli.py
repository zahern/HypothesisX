"""Tests for the ``searchlibrium`` console entry point."""
import json

import numpy as np
import pandas as pd
import pytest

from SearchLibrium import cli
from SearchLibrium.experiment_config import ExperimentConfig


def _write_data(path):
    rng = np.random.default_rng(41)
    rows = []
    for group in range(24):
        for case in range(2):
            case_id = group * 2 + case
            x1 = rng.normal(size=3)
            x2 = rng.normal(size=3)
            utility = 1.2 * x1 - 0.7 * x2 + rng.gumbel(size=3)
            chosen_alt = int(np.argmax(utility)) + 1
            for alt in (1, 2, 3):
                rows.append({
                    "respondent_id": group,
                    "choice_id": case_id,
                    "alt": alt,
                    "choice": int(alt == chosen_alt),
                    "x1": x1[alt - 1],
                    "x2": x2[alt - 1],
                })
    pd.DataFrame(rows).to_csv(path, index=False)


def _write_config(path, **overrides):
    values = dict(
        name="cli_mnl",
        choice_id_column="choice_id",
        utility_variables=("x1", "x2"),
        validation_method="grouped_holdout",
        validation_fraction=0.2,
        test_fraction=0.2,
        random_seed=7,
        max_iterations=1000,
        optimizer="bfgs",
        save_model=True,
    )
    values.update(overrides)
    config = ExperimentConfig(**values)
    if path.suffix == ".json":
        config.to_json(path)
    else:
        assert path.suffix == ".yaml"
        import yaml

        path.write_text(
            yaml.safe_dump(config.to_dict(), sort_keys=False), encoding="utf-8"
        )


@pytest.mark.parametrize("suffix", [".yaml", ".json"])
def test_cli_run_saves_manifest_and_artifact(tmp_path, monkeypatch, capsys, suffix):
    monkeypatch.chdir(tmp_path)
    data_path = tmp_path / "data.csv"
    config_path = tmp_path / f"config{suffix}"
    manifest_path = tmp_path / "manifest.json"
    _write_data(data_path)
    _write_config(config_path)

    exit_code = cli.main([
        "run", str(config_path),
        "--data", str(data_path),
        "--manifest", str(manifest_path),
    ])

    assert exit_code == 0
    output = capsys.readouterr().out
    assert "status: success" in output
    assert "artifact:" in output
    assert "manifest:" in output
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["config"]["name"] == "cli_mnl"
    artifact_path = tmp_path / manifest["artifacts"]["run"]
    assert artifact_path.is_file()
    assert artifact_path.name == "cli_mnl_run_artifact.json"


def test_cli_rejects_unsupported_config_before_fitting(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.chdir(tmp_path)
    data_path = tmp_path / "data.csv"
    config_path = tmp_path / "config.yaml"
    manifest_path = tmp_path / "manifest.json"
    _write_data(data_path)
    _write_config(config_path, model_family="nested_logit", backend="jax")

    exit_code = cli.main([
        "run", str(config_path),
        "--data", str(data_path),
        "--manifest", str(manifest_path),
    ])

    assert exit_code == 2
    assert "error:" in capsys.readouterr().err
    assert not manifest_path.exists()
    assert not (tmp_path / "results").exists()


def test_cli_rejects_unknown_config_file_type(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    data_path = tmp_path / "data.csv"
    config_path = tmp_path / "config.toml"
    _write_data(data_path)
    config_path.write_text("name = 'cli_mnl'\n", encoding="utf-8")

    exit_code = cli.main(["run", str(config_path), "--data", str(data_path)])

    assert exit_code == 2
    assert "unsupported configuration file type" in capsys.readouterr().err
