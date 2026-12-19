"""End-to-end check of an installed SearchLibrium wheel."""
import importlib.metadata
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


CONFIG_YAML = """\
name: wheel_mnl
group_column: respondent_id
choice_id_column: choice_id
choice_column: choice
alternative_column: alt
utility_variables:
  - x1
  - x2
validation_method: grouped_holdout
validation_fraction: 0.2
test_fraction: 0.2
random_seed: 7
max_iterations: 1000
optimizer: bfgs
output_dir: results
save_model: true
"""


_RUNNER = """\
import importlib.metadata
import json
import math
import os
import platform
from pathlib import Path

import numpy as np
import pandas as pd

import SearchLibrium
from SearchLibrium import Experiment, ExperimentConfig, MultinomialLogit


def main():
    expected_site = Path(os.environ["EXPECTED_SITE"]).resolve()
    expected_version = os.environ["EXPECTED_VERSION"]
    package_path = Path(SearchLibrium.__file__).resolve()
    assert expected_site in package_path.parents, (
        f"SearchLibrium imported from {package_path}, "
        f"not installed site {expected_site}"
    )

    frame = pd.read_csv("data.csv")
    config = ExperimentConfig.from_yaml("config.yaml")
    assert config.name == "wheel_mnl"
    assert config.utility_variables == ("x1", "x2")
    assert config.optimizer == "bfgs"

    manifest_path = Path("manifest.json")
    result = Experiment(config, frame).run(manifest_path=manifest_path)
    assert result.status == "success"
    assert result.model is not None and result.model.converged is True
    assert manifest_path.is_file()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest == result.manifest
    assert manifest["config"]["name"] == "wheel_mnl"
    assert manifest["config"]["utility_variables"] == ["x1", "x2"]
    assert manifest["python_version"] == platform.python_version()
    assert manifest["package_versions"]["SearchLibrium"] == expected_version
    assert importlib.metadata.version("SearchLibrium") == expected_version
    for package in ("numpy", "scipy", "pandas"):
        assert (
            manifest["package_versions"][package]
            == importlib.metadata.version(package)
        )
    artifact_link = manifest["artifacts"]["run"]
    assert artifact_link == "results/wheel_mnl_run_artifact.json"
    artifact_path = manifest_path.parent / artifact_link
    assert artifact_path.is_file()
    assert artifact_path.name == "wheel_mnl_run_artifact.json"
    artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
    assert artifact["status"] == result.status
    assert artifact["validation_method"] == "grouped_holdout"
    holdout = artifact["holdout"]
    assert list(holdout["coefficients"]) == list(result.model.coeff_names)
    np.testing.assert_allclose(
        list(holdout["coefficients"].values()),
        result.model.coeff_est,
        rtol=0,
        atol=1e-15,
    )
    assert math.isclose(
        holdout["validation_loglik"],
        result.validation_loglik,
        rel_tol=0,
        abs_tol=1e-12,
    )

    assert result.split is not None
    train = frame.iloc[result.split.train_idx]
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
    assert direct.converged is True
    assert list(result.model.coeff_names) == list(direct.coeff_names)
    np.testing.assert_allclose(
        result.model.coeff_est, direct.coeff_est, rtol=0, atol=1e-10,
    )
    assert math.isclose(
        result.model.loglik, direct.loglik, rel_tol=0, abs_tol=1e-10,
    )


if __name__ == "__main__":
    main()
"""


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _write_synthetic_data(path: Path) -> None:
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


def _offline_build_tools_are_ready() -> bool:
    try:
        version = importlib.metadata.version("setuptools")
    except importlib.metadata.PackageNotFoundError:
        return False
    match = re.match(r"(\d+)\.(\d+)", version)
    if match is None:
        return False
    return (
        (int(match.group(1)), int(match.group(2))) >= (77, 0)
        and importlib.util.find_spec("wheel") is not None
    )


def _run_command(command, *, cwd=None, env=None):
    completed = subprocess.run(
        command,
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        pytest.fail(
            "Command failed with exit code "
            f"{completed.returncode}: {' '.join(str(part) for part in command)}\n"
            f"STDOUT:\n{completed.stdout}\n"
            f"STDERR:\n{completed.stderr}"
        )
    return completed


def _build_and_install_wheel(tmp_path: Path, root: Path) -> Path:
    build_source = tmp_path / "build_source"
    source_package = build_source / "src" / "SearchLibrium"
    source_package.parent.mkdir(parents=True)
    for filename in ("pyproject.toml", "README.md", "LICENSE"):
        shutil.copy2(root / filename, build_source / filename)
    shutil.copytree(
        root / "src" / "SearchLibrium",
        source_package,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )

    dist_dir = tmp_path / "dist"
    dist_dir.mkdir()
    build_env = os.environ.copy()
    build_env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
    build_env["PIP_NO_INPUT"] = "1"
    wheel_command = [
        sys.executable,
        "-m",
        "pip",
        "wheel",
        "--no-deps",
        "--wheel-dir",
        str(dist_dir),
    ]
    if _offline_build_tools_are_ready():
        wheel_command.extend(["--no-build-isolation", "--no-index"])
    wheel_command.append(str(build_source))
    _run_command(wheel_command, cwd=tmp_path, env=build_env)

    # Setuptools normalizes the distribution name to lowercase in wheel
    # filenames, so match the name without depending on case.
    wheels = [
        path
        for path in dist_dir.glob("*.whl")
        if path.name.lower().startswith("searchlibrium-")
    ]
    assert len(wheels) == 1, wheels

    site_dir = tmp_path / "site"
    install_env = os.environ.copy()
    install_env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
    install_env["PIP_NO_INPUT"] = "1"
    _run_command(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-deps",
            "--no-index",
            "--target",
            str(site_dir),
            str(wheels[0]),
        ],
        cwd=tmp_path,
        env=install_env,
    )
    return site_dir


@pytest.mark.slow
def test_installed_wheel_runs_yaml_mnl_and_writes_manifest(tmp_path):
    root = _project_root()
    site_dir = _build_and_install_wheel(tmp_path, root)

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    _write_synthetic_data(run_dir / "data.csv")
    (run_dir / "config.yaml").write_text(CONFIG_YAML, encoding="utf-8")
    runner_path = run_dir / "run_installed.py"
    runner_path.write_text(textwrap.dedent(_RUNNER), encoding="utf-8")

    expected_version = (
        root / "src" / "SearchLibrium" / "version.txt"
    ).read_text(encoding="utf-8").strip()
    run_env = os.environ.copy()
    run_env.pop("PYTHONPATH", None)
    run_env["PYTHONPATH"] = str(site_dir)
    run_env["PYTHONNOUSERSITE"] = "1"
    run_env["EXPECTED_SITE"] = str(site_dir.resolve())
    run_env["EXPECTED_VERSION"] = expected_version
    _run_command([sys.executable, str(runner_path)], cwd=run_dir, env=run_env)

    manifest_path = run_dir / "manifest.json"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["config"]["name"] == "wheel_mnl"
    assert manifest["package_versions"]["SearchLibrium"] == expected_version
    artifact_link = manifest["artifacts"]["run"]
    assert artifact_link == "results/wheel_mnl_run_artifact.json"
    artifact_path = (manifest_path.parent / artifact_link).resolve()
    assert artifact_path.is_file()
    assert artifact_path.parent == (run_dir / "results").resolve()
    artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
    assert artifact["status"] == "success"
    assert "x1" in artifact["holdout"]["coefficients"]
@pytest.mark.slow
def test_installed_wheel_cli_run_writes_manifest_and_artifact(tmp_path):
    root = _project_root()
    site_dir = _build_and_install_wheel(tmp_path, root)

    run_dir = tmp_path / "cli_run"
    run_dir.mkdir()
    _write_synthetic_data(run_dir / "data.csv")
    (run_dir / "config.yaml").write_text(CONFIG_YAML, encoding="utf-8")

    scripts = [
        path for path in site_dir.rglob("searchlibrium*") if path.is_file()
    ]
    assert len(scripts) == 1, scripts

    expected_version = (
        root / "src" / "SearchLibrium" / "version.txt"
    ).read_text(encoding="utf-8").strip()
    run_env = os.environ.copy()
    run_env.pop("PYTHONPATH", None)
    run_env["PYTHONPATH"] = str(site_dir)
    run_env["PYTHONNOUSERSITE"] = "1"
    _run_command(
        [
            str(scripts[0]),
            "run",
            "config.yaml",
            "--data",
            "data.csv",
            "--manifest",
            "manifest.json",
        ],
        cwd=run_dir,
        env=run_env,
    )

    manifest_path = run_dir / "manifest.json"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["config"]["name"] == "wheel_mnl"
    assert manifest["package_versions"]["SearchLibrium"] == expected_version
    artifact_link = manifest["artifacts"]["run"]
    assert artifact_link == "results/wheel_mnl_run_artifact.json"
    artifact_path = (run_dir / artifact_link).resolve()
    assert artifact_path.is_file()
    assert artifact_path.parent == (run_dir / "results").resolve()
    artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
    assert artifact["status"] == "success"
    assert "x1" in artifact["holdout"]["coefficients"]
