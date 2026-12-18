import json

import numpy as np
import pandas as pd
import pytest

from SearchLibrium.bi_acdc import (
    BIACDCConditionalLogit, BIACDCMixedLogit, BIACDCSearchSpace, BIACDCSpec,
    build_design, fitted_case_loglik, identification_report,
    prepare_acdc2_frame, prepare_acdc2_fold,
)
from SearchLibrium.experiment import Experiment, grouped_split
from SearchLibrium.experiment_config import ExperimentConfig
from SearchLibrium.multinomial_logit import MultinomialLogit
from SearchLibrium.spatial.acdc import expanded_acdc2, map_acdc2_to_alternatives


@pytest.fixture(scope="module")
def synthetic():
    rng = np.random.default_rng(7)
    n, j = 3000, 6
    data = {
        "distance": rng.uniform(0.2, 5.0, (n, j)),
        "retail": rng.uniform(0, 1, (n, j)),
        "recreation": rng.uniform(0, 1, (n, j)),
        "AC_retail": rng.uniform(0, 1, (n, j)),
        "AS_retail": rng.uniform(0, 1, (n, j)),
        "income": rng.normal(0, 1, n),
    }
    spec = BIACDCSpec(landuse=("retail", "recreation"), acdc=("retail",),
                      interactions=(("income", "retail"), ("income", "ln_dist")))
    beta = np.array([-1.2, 0.8, 0.5, 0.6, -0.4, 0.7, -0.3])
    v = build_design(data, spec) @ beta + rng.gumbel(size=(n, j))
    return data, spec, beta, v.argmax(axis=1)


def test_individual_only_term_rejected():
    with pytest.raises(ValueError, match="requires main effect"):
        BIACDCSpec(landuse=("retail",), interactions=(("income", "income"),))


def test_empty_spec_rejected():
    with pytest.raises(ValueError, match="at least one term"):
        BIACDCSpec(include_distance=False)


def test_public_package_exports_models():
    from SearchLibrium import BIACDCConditionalLogit as Exported
    assert Exported is BIACDCConditionalLogit


def test_hierarchy_enforced():
    with pytest.raises(ValueError, match="requires main effect"):
        BIACDCSpec(landuse=("retail",), interactions=(("income", "recreation"),))


def test_destination_constant_column_not_identified(synthetic):
    data, *_ = synthetic
    d = dict(data, flat=np.ones_like(data["retail"]))
    spec = BIACDCSpec(landuse=("retail", "flat"))
    rep = identification_report(build_design(d, spec), spec.coef_names)
    assert "flat" in rep["no_within_variation"] and not rep["identified"]


def test_individual_varying_within_case_rejected(synthetic):
    data, *_ = synthetic
    d = dict(data, income=data["retail"])
    with pytest.raises(ValueError, match="varies within choice sets"):
        build_design(d, BIACDCSpec(landuse=("retail",), interactions=(("income", "retail"),)))


def test_cl_recovers_parameters(synthetic):
    data, spec, beta, y = synthetic
    m = BIACDCConditionalLogit(spec).fit(data, y)
    est = np.array(list(m.result_["coef"].values()))
    assert m.result_["model"] == "BI-ACDC-CL"
    np.testing.assert_allclose(est, beta, atol=0.15)


def test_cl_gradient_matches_finite_difference(synthetic):
    data, spec, beta, y = synthetic
    m = BIACDCConditionalLogit(spec)
    m._setup(data, y, None, "distance")
    eps = 1e-6
    fd = np.array([(m.loglike(beta + eps * e) - m.loglike(beta - eps * e)) / (2 * eps)
                   for e in np.eye(len(beta))])
    np.testing.assert_allclose(m.gradient(beta), fd, rtol=1e-5, atol=1e-4)


def test_bi_acdc_cl_likelihood_parity_with_production_mnl(synthetic):
    data, spec, beta, y = synthetic
    reference = BIACDCConditionalLogit(spec)
    reference._setup(data, y, None, "distance")
    X = build_design(data, spec)
    n, j, k = X.shape
    y_long = np.zeros((n, j))
    y_long[np.arange(n), y] = 1.0
    production = MultinomialLogit(_jax=False)
    production.setup(
        X=X.reshape(n * j, k),
        y=y_long.reshape(-1),
        varnames=list(spec.coef_names),
        alts=np.tile(np.arange(j), n),
        ids=np.repeat(np.arange(n), j),
        isvars=[],
        transvars=[],
        avail=None,
        fit_intercept=False,
        return_grad=True,
        return_hess=False,
        method="bfgs",
        scipy_optimisation=True,
        l1_penalty=0.0,
        l2_penalty=0.0,
        ftol=1e-10,
        gtol=1e-8,
        maxiter=2000,
    )
    for point in (beta, np.zeros(k), np.full(k, 0.25)):
        point = np.asarray(point, dtype=float)
        objective, gradient = production.get_loglik_and_gradient(
            point, production.X, production.y, production.weights,
            production.avail,
        )[:2]
        assert -float(objective) == pytest.approx(
            reference.loglike(point), rel=1e-9, abs=1e-8,
        )
        np.testing.assert_allclose(
            -np.asarray(gradient, dtype=float),
            reference.gradient(point),
            rtol=1e-6,
            atol=1e-7,
        )
    fitted_reference = BIACDCConditionalLogit(spec).fit(data, y)
    production.fit()
    assert production.converged
    np.testing.assert_allclose(
        production.coeff_est, fitted_reference.coeff_est, rtol=1e-3, atol=1e-3,
    )
    assert float(production.loglik) == pytest.approx(
        fitted_reference.loglik, rel=1e-5, abs=1e-5,
    )


def test_mxl_reduces_to_cl_at_zero_sd(synthetic):
    data, spec, beta, y = synthetic
    cl = BIACDCConditionalLogit(spec)
    cl._setup(data, y, None, "distance")
    mspec = BIACDCSpec(landuse=spec.landuse, acdc=spec.acdc,
                       interactions=spec.interactions, random={"ln_dist": "n"})
    mx = BIACDCMixedLogit(mspec, n_draws=20)
    mx._setup(data, y, None, "distance")
    mx.eps = mx._draws(len(y))
    assert mx.loglike(np.r_[beta, -30.0]) == pytest.approx(cl.loglike(beta), rel=1e-9)
    assert mspec.model_name == "BI-ACDC-MXL"


def test_search_space_constraints_and_dedup():
    space = BIACDCSearchSpace(landuse=("retail", "recreation"), acdc=("retail",),
                              individual=("income", "age"), min_landuse=1,
                              min_interactions=1, max_interactions=2, max_params=8)
    specs = list(space.iter_specs())
    assert specs and len({s.key() for s in specs}) == len(specs)
    for s in specs:
        assert len(s.landuse) >= 1 and 1 <= len(s.interactions) <= 2
        assert s.n_params <= 8


def _bi_acdc_frame(n_groups=36, cases_per_group=2, seed=17):
    rng = np.random.default_rng(seed)
    site_ids = np.array([10, 20, 30, 40, 50])
    attribute_values = rng.uniform(0.1, 1.0, (len(site_ids), 2))
    attribute_values[0, 0] = 0.0
    attribute_values[2, 0] = 0.0
    site_attributes = pd.DataFrame(
        attribute_values, columns=["retail", "recreation"], index=site_ids,
    )
    site_attributes.index.name = "site_id"
    off_diag = rng.uniform(0.5, 4.0, (len(site_ids), len(site_ids)))
    off_diag = (off_diag + off_diag.T) / 2.0
    np.fill_diagonal(off_diag, 0.0)
    distances = pd.DataFrame(off_diag, index=site_ids, columns=site_ids)
    features = expanded_acdc2(
        site_attributes[["retail", "recreation"]].to_numpy(float),
        distances.to_numpy(float),
        attribute_names=["retail", "recreation"], site_ids=site_ids,
    )
    feature_dict = features.to_dict()
    spec = BIACDCSpec(
        landuse=("retail", "recreation"), acdc=("retail",),
        interactions=(("income", "retail"),),
    )
    beta = np.array([-1.0, 0.7, 0.4, 0.5, -0.3, 0.4])
    rows = []
    for group in range(n_groups):
        income = float(rng.normal())
        for case in range(cases_per_group):
            case_id = group * cases_per_group + case
            distance = rng.uniform(0.3, 5.0, len(site_ids))
            choice_data = {
                "distance": distance[None, :],
                "retail": site_attributes["retail"].to_numpy()[None, :],
                "recreation": site_attributes["recreation"].to_numpy()[None, :],
                "AC_retail": feature_dict["AC_retail"][None, :],
                "AS_retail": feature_dict["AS_retail"][None, :],
                "income": np.array([income]),
            }
            utility = build_design(choice_data, spec)[0] @ beta + rng.gumbel(
                size=len(site_ids)
            )
            chosen = site_ids[int(np.argmax(utility))]
            for pos, site in enumerate(site_ids):
                rows.append({
                    "respondent_id": group,
                    "choice_id": case_id,
                    "alt": int(site),
                    "choice": int(site == chosen),
                    "distance": float(distance[pos]),
                    "retail": float(site_attributes.loc[site, "retail"]),
                    "recreation": float(site_attributes.loc[site, "recreation"]),
                    "income": income,
                })
    return pd.DataFrame(rows), site_attributes, distances


def test_bi_acdc_config_registers_families_and_round_trips(tmp_path):
    config = ExperimentConfig(
        name="cl", model_family="bi_acdc_cl",
        landuse_variables=("retail",), acdc_variables=("retail",),
        interactions=(("income", "ln_dist"),),
    )
    assert config.bi_acdc_spec().model_name == "BI-ACDC-CL"
    config.validate_execution_support()
    path = tmp_path / "config.json"
    config.to_json(path)
    assert ExperimentConfig.from_json(path) == config
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["model_family"] == "bi_acdc_cl"
    assert payload["landuse_variables"] == ["retail"]
    assert payload["interactions"] == [["income", "ln_dist"]]
    mxl = ExperimentConfig(
        name="mxl", model_family="bi_acdc_mxl",
        landuse_variables=("retail",),
        random_coefficients={"ln_dist": "n"},
    )
    assert mxl.bi_acdc_spec().model_name == "BI-ACDC-MXL"
    mxl.validate_execution_support()
    with pytest.raises(ValueError, match="does not accept random_coefficients"):
        ExperimentConfig(
            name="bad", model_family="bi_acdc_cl",
            random_coefficients={"ln_dist": "n"},
        )
    with pytest.raises(ValueError, match="requires at least one random"):
        ExperimentConfig(
            name="bad", model_family="bi_acdc_mxl",
            landuse_variables=("retail",),
        )
    with pytest.raises(ValueError, match="requires main effect"):
        ExperimentConfig(
            name="bad", model_family="bi_acdc_cl",
            landuse_variables=("retail",),
            interactions=(("income", "recreation"),),
        )


def test_prepare_acdc2_frame_matches_expanded_acdc2():
    frame, site_attributes, distances = _bi_acdc_frame(n_groups=9)
    subset = frame.iloc[:25].copy()
    prepared = prepare_acdc2_frame(
        subset, alternative_column="alt", attribute_names=("retail",),
        site_attributes=site_attributes, distances=distances,
    )
    features = expanded_acdc2(
        site_attributes[["retail"]].to_numpy(float),
        distances.to_numpy(float),
        attribute_names=["retail"], site_ids=site_attributes.index.to_numpy(),
    )
    mapped, names = map_acdc2_to_alternatives(
        features, subset["alt"].to_numpy(),
    )
    for index, name in enumerate(names):
        np.testing.assert_allclose(prepared[name], mapped[:, index])
    assert "AC_retail" not in subset.columns


def test_prepare_acdc2_fold_builds_local_columns_on_synthetic_data(
    tmp_path, monkeypatch,
):
    monkeypatch.chdir(tmp_path)
    frame, site_attributes, distances = _bi_acdc_frame(n_groups=20)
    config = ExperimentConfig(
        name="fold_prep", model_family="bi_acdc_cl",
        choice_id_column="choice_id",
        landuse_variables=("retail",), acdc_variables=("retail",),
        substitute_threshold=0.3, distance_power=1.5,
    )
    split = grouped_split(frame, config)
    train_frame, validation_frame = prepare_acdc2_fold(
        frame,
        train_idx=split.train_idx,
        validation_idx=split.validation_idx,
        alternative_column=config.alternative_column,
        attribute_names=config.acdc_variables,
        site_attributes=site_attributes,
        distances=distances,
        substitute_threshold=config.substitute_threshold,
        distance_power=config.distance_power,
    )
    features = expanded_acdc2(
        site_attributes[["retail"]].to_numpy(float),
        distances.to_numpy(float),
        attribute_names=["retail"],
        site_ids=site_attributes.index.to_numpy(),
        substitute_threshold=0.3, distance_power=1.5,
    )
    for subset, prepared in (
        (frame.iloc[split.train_idx], train_frame),
        (frame.iloc[split.validation_idx], validation_frame),
    ):
        assert len(prepared) == len(subset)
        mapped, names = map_acdc2_to_alternatives(
            features, subset["alt"].to_numpy(),
        )
        for index, name in enumerate(names):
            np.testing.assert_allclose(prepared[name], mapped[:, index])
        assert set(prepared["respondent_id"]) == set(subset["respondent_id"])
    assert set(train_frame["respondent_id"]).isdisjoint(
        set(validation_frame["respondent_id"])
    )
    assert "AC_retail" not in frame.columns


def test_bi_acdc_cl_runs_through_experiment_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    frame, site_attributes, distances = _bi_acdc_frame(n_groups=36)
    config = ExperimentConfig(
        name="bi_cl", model_family="bi_acdc_cl",
        choice_id_column="choice_id",
        landuse_variables=("retail", "recreation"),
        acdc_variables=("retail",),
        interactions=(("income", "retail"),),
        validation_method="grouped_holdout",
        validation_fraction=0.2, test_fraction=0.2,
        random_seed=7, output_dir="results", save_model=True,
    )
    result = Experiment(
        config, frame, site_attributes=site_attributes,
        site_distances=distances,
    ).run(manifest_path="manifest.json")
    assert result.status == "success"
    assert result.model is not None and result.model.converged
    assert result.validation_loglik is not None
    assert np.isfinite(result.validation_loglik)
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest == result.manifest
    assert manifest["config"]["model_family"] == "bi_acdc_cl"
    artifact_path = tmp_path / manifest["artifacts"]["run"]
    artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
    assert artifact["status"] == "success"
    coefficients = artifact["holdout"]["coefficients"]
    assert set(coefficients) == set(result.model.coeff_names)
    for name, value in zip(result.model.coeff_names, result.model.coeff_est):
        assert coefficients[name] == pytest.approx(value)
    assert artifact["holdout"]["diagnostics"]["converged"] is True


def test_bi_acdc_cl_grouped_cv_builds_fold_local_columns(
    tmp_path, monkeypatch,
):
    monkeypatch.chdir(tmp_path)
    frame, site_attributes, distances = _bi_acdc_frame(n_groups=30)
    config = ExperimentConfig(
        name="bi_cv", model_family="bi_acdc_cl",
        choice_id_column="choice_id",
        landuse_variables=("retail",), acdc_variables=("retail",),
        validation_method="grouped_cv", validation_folds=3,
        validation_fraction=0.2, test_fraction=0.2,
        random_seed=5, output_dir="results",
    )
    result = Experiment(
        config, frame, site_attributes=site_attributes,
        site_distances=distances,
    ).run()
    assert result.status == "success"
    assert len(result.folds) == 3
    for fold in result.folds:
        assert fold.model.converged
        assert np.isfinite(fold.validation_loglik)


def test_bi_acdc_mxl_runs_through_experiment_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    frame, site_attributes, distances = _bi_acdc_frame(n_groups=36)
    config = ExperimentConfig(
        name="bi_mxl", model_family="bi_acdc_mxl",
        choice_id_column="choice_id",
        landuse_variables=("retail",),
        random_coefficients={"ln_dist": "n"},
        random_draws=30,
        validation_method="grouped_holdout",
        validation_fraction=0.2, test_fraction=0.2,
        random_seed=7, output_dir="results",
    )
    result = Experiment(
        config, frame, site_attributes=site_attributes,
        site_distances=distances,
    ).run(manifest_path="manifest.json")
    assert result.model is not None
    assert list(result.model.coeff_names) == ["ln_dist", "retail", "sd_ln_dist"]
    assert result.status == "success"
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["config"]["random_coefficients"] == {"ln_dist": "n"}
    artifact_path = tmp_path / manifest["artifacts"]["run"]
    artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
    assert set(artifact["holdout"]["coefficients"]) == {
        "ln_dist", "retail", "sd_ln_dist",
    }


def test_bi_acdc_run_requires_site_data_for_acdc_columns(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    frame, _sites, _distances = _bi_acdc_frame(n_groups=9)
    config = ExperimentConfig(
        name="missing", model_family="bi_acdc_cl",
        choice_id_column="choice_id",
        landuse_variables=("retail",), acdc_variables=("retail",),
        output_dir="results",
    )
    with pytest.raises(ValueError, match="site_attributes and site_distances"):
        Experiment(config, frame).run()
