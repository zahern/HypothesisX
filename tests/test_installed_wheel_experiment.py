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


BI_ACDC_CONFIG_YAML = """\
name: wheel_bi_acdc
model_family: bi_acdc_cl
choice_id_column: choice_id
landuse_variables:
  - retail
  - recreation
acdc_variables:
  - retail
interactions:
  - [income, retail]
validation_method: grouped_holdout
validation_fraction: 0.2
test_fraction: 0.2
random_seed: 7
max_iterations: 1000
optimizer: bfgs
output_dir: results
save_model: true
"""


BI_ACDC_MXL_CONFIG_YAML = """\
name: wheel_bi_acdc_mxl
model_family: bi_acdc_mxl
group_column: respondent_id
choice_id_column: choice_id
landuse_variables:
  - retail
random_coefficients:
  ln_dist: n
  retail: n
correlated_random_coefficients: true
panel_integration: true
random_draws: 24
validation_method: grouped_holdout
validation_fraction: 0.2
test_fraction: 0.2
random_seed: 7
max_iterations: 500
optimizer: bfgs
output_dir: results
save_model: true
"""


BI_ACDC_SIGN_CONFIG_YAML = """\
name: wheel_bi_acdc_sign
model_family: bi_acdc_mxl
group_column: respondent_id
choice_id_column: choice_id
landuse_variables:
  - retail
random_coefficients:
  ln_dist: nln
  retail: tn
random_draws: 20
validation_method: grouped_holdout
validation_fraction: 0.2
test_fraction: 0.2
random_seed: 7
max_iterations: 500
optimizer: l-bfgs-b
output_dir: results
save_model: true
"""


_BI_ACDC_RUNNER = """\
import importlib.metadata
import json
import math
import os
import platform
from pathlib import Path

import numpy as np
import pandas as pd

import SearchLibrium
from SearchLibrium import Experiment, ExperimentConfig


def build_frame():
    rng = np.random.default_rng(17)
    site_ids = np.array([10, 20, 30, 40, 50])
    attribute_values = rng.uniform(0.1, 1.0, (len(site_ids), 2))
    attribute_values[0, 0] = 0.0
    site_attributes = pd.DataFrame(
        attribute_values, columns=["retail", "recreation"], index=site_ids,
    )
    site_attributes.index.name = "site_id"
    off_diag = rng.uniform(0.5, 4.0, (len(site_ids), len(site_ids)))
    off_diag = (off_diag + off_diag.T) / 2.0
    np.fill_diagonal(off_diag, 0.0)
    distances = pd.DataFrame(off_diag, index=site_ids, columns=site_ids)
    rows = []
    for group in range(30):
        income = float(rng.normal())
        for case in range(2):
            choice_id = group * 2 + case
            distance = rng.uniform(0.3, 5.0, len(site_ids))
            retail = site_attributes["retail"].to_numpy()
            recreation = site_attributes["recreation"].to_numpy()
            utility = (
                -1.0 * np.log(distance)
                + 0.7 * retail
                + 0.4 * recreation
                + 0.4 * income * retail
                + rng.gumbel(size=len(site_ids))
            )
            chosen = site_ids[int(np.argmax(utility))]
            for pos, site in enumerate(site_ids):
                rows.append({
                    "respondent_id": group,
                    "choice_id": choice_id,
                    "alt": int(site),
                    "choice": int(site == chosen),
                    "distance": float(distance[pos]),
                    "retail": float(site_attributes.loc[site, "retail"]),
                    "recreation": float(
                        site_attributes.loc[site, "recreation"]
                    ),
                    "income": income,
                })
    return pd.DataFrame(rows), site_attributes, distances


def build_mxl_frame(sign=False):
    rng = np.random.default_rng(23 if sign else 29)
    site_ids = np.array([10, 20, 30, 40])
    retail_values = np.array([0.0, 0.5, 1.0, 1.5])
    rows = []
    for group in range(60 if sign else 30):
        z1, z2 = rng.standard_normal(2)
        if sign:
            beta_dist = -np.exp(-1.0 + 0.5 * z1)
            beta_retail = abs(0.8 + 0.4 * z2)
        else:
            beta_dist = -1.0 + 0.6 * z1
            beta_retail = 0.8 + 0.4 * (
                0.5 * z1 + np.sqrt(0.75) * z2
            )
        for case in range(3):
            choice_id = group * 3 + case
            distance = rng.uniform(0.3, 5.0, len(site_ids))
            utility = (
                beta_dist * np.log(distance)
                + beta_retail * retail_values
                + rng.gumbel(size=len(site_ids))
            )
            chosen = site_ids[int(np.argmax(utility))]
            for pos, site in enumerate(site_ids):
                rows.append({
                    "respondent_id": group,
                    "choice_id": choice_id,
                    "alt": int(site),
                    "choice": int(site == chosen),
                    "distance": float(distance[pos]),
                    "retail": float(retail_values[pos]),
                })
    return pd.DataFrame(rows)


def main():
    expected_site = Path(os.environ["EXPECTED_SITE"]).resolve()
    expected_version = os.environ["EXPECTED_VERSION"]
    package_path = Path(SearchLibrium.__file__).resolve()
    assert expected_site in package_path.parents, (
        f"SearchLibrium imported from {package_path}, "
        f"not installed site {expected_site}"
    )

    frame, site_attributes, distances = build_frame()
    config = ExperimentConfig.from_yaml("config.yaml")
    assert config.name == "wheel_bi_acdc"
    assert config.model_family == "bi_acdc_cl"
    assert config.optimizer == "bfgs"
    assert config.landuse_variables == ("retail", "recreation")
    assert config.acdc_variables == ("retail",)
    assert config.interactions == (("income", "retail"),)

    manifest_path = Path("manifest.json")
    result = Experiment(
        config, frame, site_attributes=site_attributes,
        site_distances=distances,
    ).run(manifest_path=manifest_path)
    assert result.status == "success"
    assert result.model is not None and result.model.converged is True
    assert "AC_retail" not in frame.columns
    assert manifest_path.is_file()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest == result.manifest
    assert manifest["config"]["model_family"] == "bi_acdc_cl"
    assert manifest["config"]["landuse_variables"] == ["retail", "recreation"]
    assert manifest["config"]["acdc_variables"] == ["retail"]
    assert manifest["config"]["interactions"] == [["income", "retail"]]
    assert manifest["config"]["optimizer"] == "bfgs"
    assert manifest["python_version"] == platform.python_version()
    assert manifest["package_versions"]["SearchLibrium"] == expected_version
    assert importlib.metadata.version("SearchLibrium") == expected_version
    for package in ("numpy", "scipy", "pandas"):
        assert (
            manifest["package_versions"][package]
            == importlib.metadata.version(package)
        )
    artifact_link = manifest["artifacts"]["run"]
    assert artifact_link == "results/wheel_bi_acdc_run_artifact.json"
    artifact_path = manifest_path.parent / artifact_link
    assert artifact_path.is_file()
    artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
    assert artifact["status"] == "success"
    assert artifact["validation_method"] == "grouped_holdout"
    holdout = artifact["holdout"]
    coefficients = holdout["coefficients"]
    assert set(coefficients) == set(result.model.coeff_names)
    assert {"ln_dist", "retail", "AC_retail", "AS_retail"} <= set(
        coefficients
    )
    np.testing.assert_allclose(
        [coefficients[name] for name in result.model.coeff_names],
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
    assert holdout["diagnostics"]["converged"] is True

    mxl_frame = build_mxl_frame()
    mxl_config = ExperimentConfig.from_yaml("config_mxl.yaml")
    assert mxl_config.name == "wheel_bi_acdc_mxl"
    assert mxl_config.model_family == "bi_acdc_mxl"
    assert mxl_config.random_coefficients == {
        "ln_dist": "n", "retail": "n",
    }
    assert mxl_config.correlated_random_coefficients is True
    assert mxl_config.panel_integration is True
    mxl_manifest_path = Path("manifest_mxl.json")
    mxl_result = Experiment(mxl_config, mxl_frame).run(
        manifest_path=mxl_manifest_path,
    )
    assert mxl_result.status == "success"
    assert mxl_result.model is not None
    mxl_model = mxl_result.model
    assert mxl_model.result_["panel"] is True
    assert mxl_model.result_["correlated"] is True
    assert "chol_retail_ln_dist" in mxl_model.coeff_names
    assert mxl_manifest_path.is_file()

    mxl_manifest = json.loads(
        mxl_manifest_path.read_text(encoding="utf-8")
    )
    assert mxl_manifest == mxl_result.manifest
    assert mxl_manifest["config"]["name"] == "wheel_bi_acdc_mxl"
    assert mxl_manifest["config"]["model_family"] == "bi_acdc_mxl"
    assert mxl_manifest["config"]["correlated_random_coefficients"] is True
    assert mxl_manifest["config"]["panel_integration"] is True
    assert mxl_manifest["config"]["random_coefficients"] == {
        "ln_dist": "n", "retail": "n",
    }
    assert mxl_manifest["package_versions"]["SearchLibrium"] == (
        expected_version
    )
    mxl_link = mxl_manifest["artifacts"]["run"]
    assert mxl_link == "results/wheel_bi_acdc_mxl_run_artifact.json"
    mxl_artifact_path = mxl_manifest_path.parent / mxl_link
    assert mxl_artifact_path.is_file()
    mxl_artifact = json.loads(
        mxl_artifact_path.read_text(encoding="utf-8")
    )
    assert mxl_artifact["status"] == "success"
    assert mxl_artifact["validation_method"] == "grouped_holdout"
    mxl_holdout = mxl_artifact["holdout"]
    mxl_coefficients = mxl_holdout["coefficients"]
    assert set(mxl_coefficients) == set(mxl_model.coeff_names)
    assert {
        "sd_ln_dist", "sd_retail", "chol_retail_ln_dist",
    } <= set(mxl_coefficients)
    np.testing.assert_allclose(
        [mxl_coefficients[name] for name in mxl_model.coeff_names],
        mxl_model.coeff_est,
        rtol=0,
        atol=1e-15,
    )
    assert math.isclose(
        mxl_holdout["validation_loglik"],
        mxl_result.validation_loglik,
        rel_tol=0,
        abs_tol=1e-12,
    )
    assert mxl_holdout["diagnostics"]["converged"] is True

    sign_frame = build_mxl_frame(sign=True)
    sign_config = ExperimentConfig.from_yaml("config_sign.yaml")
    assert sign_config.name == "wheel_bi_acdc_sign"
    assert sign_config.model_family == "bi_acdc_mxl"
    assert sign_config.random_coefficients == {
        "ln_dist": "nln", "retail": "tn",
    }
    sign_manifest_path = Path("manifest_sign.json")
    sign_result = Experiment(sign_config, sign_frame).run(
        manifest_path=sign_manifest_path,
    )
    assert sign_result.status == "success"
    assert sign_result.model is not None
    sign_model = sign_result.model
    assert set(sign_model.coeff_names) == {
        "ln_dist", "retail", "sd_ln_dist", "sd_retail",
    }
    assert sign_model.result_["coef"]["sd_ln_dist"] > 0.0
    assert sign_model.result_["coef"]["sd_retail"] > 0.0
    assert math.isfinite(sign_result.validation_loglik)
    assert sign_manifest_path.is_file()
    sign_manifest = json.loads(
        sign_manifest_path.read_text(encoding="utf-8")
    )
    assert sign_manifest == sign_result.manifest
    assert sign_manifest["config"]["random_coefficients"] == {
        "ln_dist": "nln", "retail": "tn",
    }
    sign_link = sign_manifest["artifacts"]["run"]
    assert sign_link == "results/wheel_bi_acdc_sign_run_artifact.json"
    sign_artifact_path = sign_manifest_path.parent / sign_link
    assert sign_artifact_path.is_file()
    sign_artifact = json.loads(
        sign_artifact_path.read_text(encoding="utf-8")
    )
    assert sign_artifact["status"] == "success"
    assert sign_artifact["validation_method"] == "grouped_holdout"
    sign_holdout = sign_artifact["holdout"]
    sign_coefficients = sign_holdout["coefficients"]
    assert set(sign_coefficients) == set(sign_model.coeff_names)
    np.testing.assert_allclose(
        [sign_coefficients[name] for name in sign_model.coeff_names],
        sign_model.coeff_est,
        rtol=0,
        atol=1e-15,
    )
    assert math.isclose(
        sign_holdout["validation_loglik"],
        sign_result.validation_loglik,
        rel_tol=0,
        abs_tol=1e-12,
    )
    assert sign_holdout["diagnostics"]["converged"] is True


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


@pytest.fixture(scope="module")
def installed_site(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("wheel_build")
    root = _project_root()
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
    expected_version = (
        root / "src" / "SearchLibrium" / "version.txt"
    ).read_text(encoding="utf-8").strip()
    return site_dir, expected_version


def _wheel_run_env(site_dir, expected_version):
    run_env = os.environ.copy()
    run_env.pop("PYTHONPATH", None)
    run_env["PYTHONPATH"] = str(site_dir)
    run_env["PYTHONNOUSERSITE"] = "1"
    run_env["EXPECTED_SITE"] = str(site_dir.resolve())
    run_env["EXPECTED_VERSION"] = expected_version
    return run_env


@pytest.mark.slow
def test_installed_wheel_runs_yaml_mnl_and_writes_manifest(
    tmp_path, installed_site,
):
    site_dir, expected_version = installed_site
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    _write_synthetic_data(run_dir / "data.csv")
    (run_dir / "config.yaml").write_text(CONFIG_YAML, encoding="utf-8")
    runner_path = run_dir / "run_installed.py"
    runner_path.write_text(textwrap.dedent(_RUNNER), encoding="utf-8")
    _run_command(
        [sys.executable, str(runner_path)],
        cwd=run_dir,
        env=_wheel_run_env(site_dir, expected_version),
    )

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
def test_installed_wheel_runs_bi_acdc_and_writes_manifest(
    tmp_path, installed_site,
):
    site_dir, expected_version = installed_site
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "config.yaml").write_text(
        BI_ACDC_CONFIG_YAML, encoding="utf-8",
    )
    (run_dir / "config_mxl.yaml").write_text(
        BI_ACDC_MXL_CONFIG_YAML, encoding="utf-8",
    )
    (run_dir / "config_sign.yaml").write_text(
        BI_ACDC_SIGN_CONFIG_YAML, encoding="utf-8",
    )
    runner_path = run_dir / "run_installed.py"
    runner_path.write_text(textwrap.dedent(_BI_ACDC_RUNNER), encoding="utf-8")
    _run_command(
        [sys.executable, str(runner_path)],
        cwd=run_dir,
        env=_wheel_run_env(site_dir, expected_version),
    )

    manifest_path = run_dir / "manifest.json"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["config"]["name"] == "wheel_bi_acdc"
    assert manifest["config"]["model_family"] == "bi_acdc_cl"
    assert manifest["package_versions"]["SearchLibrium"] == expected_version
    artifact_link = manifest["artifacts"]["run"]
    assert artifact_link == "results/wheel_bi_acdc_run_artifact.json"
    artifact_path = (manifest_path.parent / artifact_link).resolve()
    assert artifact_path.is_file()
    assert artifact_path.parent == (run_dir / "results").resolve()
    artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
    assert artifact["status"] == "success"
    assert "AC_retail" in artifact["holdout"]["coefficients"]

    mxl_manifest_path = run_dir / "manifest_mxl.json"
    assert mxl_manifest_path.is_file()
    mxl_manifest = json.loads(
        mxl_manifest_path.read_text(encoding="utf-8")
    )
    assert mxl_manifest["config"]["name"] == "wheel_bi_acdc_mxl"
    assert mxl_manifest["config"]["model_family"] == "bi_acdc_mxl"
    assert mxl_manifest["config"]["correlated_random_coefficients"] is True
    assert mxl_manifest["config"]["panel_integration"] is True
    mxl_link = mxl_manifest["artifacts"]["run"]
    assert mxl_link == "results/wheel_bi_acdc_mxl_run_artifact.json"
    mxl_artifact_path = (run_dir / mxl_link).resolve()
    assert mxl_artifact_path.is_file()
    assert mxl_artifact_path.parent == (run_dir / "results").resolve()
    mxl_artifact = json.loads(
        mxl_artifact_path.read_text(encoding="utf-8")
    )
    assert mxl_artifact["status"] == "success"
    mxl_coefficients = mxl_artifact["holdout"]["coefficients"]
    assert "chol_retail_ln_dist" in mxl_coefficients
    assert {"sd_ln_dist", "sd_retail"} <= set(mxl_coefficients)

    sign_manifest_path = run_dir / "manifest_sign.json"
    assert sign_manifest_path.is_file()
    sign_manifest = json.loads(
        sign_manifest_path.read_text(encoding="utf-8")
    )
    assert sign_manifest["config"]["name"] == "wheel_bi_acdc_sign"
    assert sign_manifest["config"]["model_family"] == "bi_acdc_mxl"
    assert sign_manifest["config"]["random_coefficients"] == {
        "ln_dist": "nln", "retail": "tn",
    }
    sign_link = sign_manifest["artifacts"]["run"]
    assert sign_link == "results/wheel_bi_acdc_sign_run_artifact.json"
    sign_artifact_path = (run_dir / sign_link).resolve()
    assert sign_artifact_path.is_file()
    assert sign_artifact_path.parent == (run_dir / "results").resolve()
    sign_artifact = json.loads(
        sign_artifact_path.read_text(encoding="utf-8")
    )
    assert sign_artifact["status"] == "success"
    sign_coefficients = sign_artifact["holdout"]["coefficients"]
    assert set(sign_coefficients) == {
        "ln_dist", "retail", "sd_ln_dist", "sd_retail",
    }
