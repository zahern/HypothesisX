import json

import numpy as np
import pandas as pd
import pytest
from scipy.special import logsumexp, ndtr
from scipy.stats import chi2

from SearchLibrium.bi_acdc import (
    BIACDCConditionalLogit, BIACDCMixedLogit, BIACDCSearchSpace, BIACDCSpec,
    build_design, fitted_case_loglik, fitted_loglik,
    identification_report,
    prepare_acdc2_frame, prepare_acdc2_fold, warm_start_vector,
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


def test_search_space_proposes_distributions_and_correlated_candidates():
    space = BIACDCSearchSpace(
        landuse=("retail",), acdc=(), individual=(),
        min_interactions=0, max_interactions=0,
        random_candidates=("ln_dist", "retail"),
    )
    specs = list(space.iter_specs(include_mixed=True))
    assert any(not spec.random for spec in specs)
    mixed = [spec for spec in specs if spec.random]
    single = {
        (name, dist)
        for spec in mixed
        if len(spec.random) == 1
        for name, dist in spec.random.items()
    }
    assert single == {
        (name, dist)
        for name in ("ln_dist", "retail")
        for dist in ("n", "ln", "nln", "tn")
    }
    pair_distributions = {
        tuple(sorted(spec.random.items()))
        for spec in mixed
        if len(spec.random) == 2 and not spec.correlated
    }
    assert len(pair_distributions) == 16
    correlated = [spec for spec in mixed if spec.correlated]
    assert correlated
    assert {
        tuple(sorted(spec.random.items())) for spec in correlated
    } == pair_distributions
    for spec in correlated:
        assert len(spec.random) == 2
        assert spec.n_params == len(spec.coef_names) + 3
    assert all(
        not spec.correlated for spec in mixed if len(spec.random) < 2
    )
    keys = [spec.key() for spec in specs]
    assert len(set(keys)) == len(keys)


def test_search_space_can_disable_correlated_and_limit_random_terms():
    space = BIACDCSearchSpace(
        landuse=("retail",), acdc=(), individual=(),
        min_interactions=0, max_interactions=0,
        random_candidates=("ln_dist", "retail"),
        random_distributions=("n", "ln"), max_random=1,
    )
    mixed = [
        spec for spec in space.iter_specs(include_mixed=True) if spec.random
    ]
    assert mixed and all(
        len(spec.random) == 1 and not spec.correlated for spec in mixed
    )
    assert {d for spec in mixed for d in spec.random.values()} == {"n", "ln"}


def test_search_space_rejects_invalid_random_settings():
    base = dict(landuse=("retail",), acdc=(), individual=())
    with pytest.raises(ValueError, match="unsupported distributions"):
        BIACDCSearchSpace(**base, random_distributions=("n", "bad"))
    with pytest.raises(ValueError, match="must not be empty"):
        BIACDCSearchSpace(**base, random_distributions=())
    with pytest.raises(ValueError, match="max_random"):
        BIACDCSearchSpace(**base, max_random=0)
    with pytest.raises(ValueError, match="at least two random"):
        BIACDCSpec(
            landuse=("retail",), random={"ln_dist": "n"}, correlated=True,
        )


def test_mxl_uses_correlated_from_spec():
    spec = BIACDCSpec(
        landuse=("retail",), acdc=(),
        random={"ln_dist": "n", "retail": "n"}, correlated=True,
    )
    model = BIACDCMixedLogit(spec, n_draws=10)
    assert model.correlated is True
    assert model.chol_pairs == ((1, 0),)
    assert model.n_params == spec.n_params
    with pytest.raises(ValueError, match="correlated"):
        BIACDCMixedLogit(spec, n_draws=10, correlated=False)


def test_config_spec_carries_correlated_flag():
    config = ExperimentConfig(
        name="mxl_corr", model_family="bi_acdc_mxl",
        landuse_variables=("retail", "recreation"),
        random_coefficients={"ln_dist": "n", "retail": "nln"},
        correlated_random_coefficients=True,
    )
    spec = config.bi_acdc_spec()
    assert spec.correlated is True
    assert spec.n_params == len(spec.coef_names) + 3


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
    diagnostics = artifact["holdout"]["diagnostics"]
    assert diagnostics["converged"] is True
    assert diagnostics["inference_status"] == "ok"
    assert diagnostics["trace"]
    assert all(
        np.isfinite(entry["loglike"]) for entry in diagnostics["trace"]
    )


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


def test_bi_acdc_spatial_holdout_builds_fold_local_columns(
    tmp_path, monkeypatch,
):
    monkeypatch.chdir(tmp_path)
    frame, site_attributes, distances = _bi_acdc_frame(n_groups=60)
    frame["zone"] = frame["respondent_id"] % 4
    config = ExperimentConfig(
        name="bi_spatial", model_family="bi_acdc_cl",
        choice_id_column="choice_id",
        landuse_variables=("retail",), acdc_variables=("retail",),
        validation_method="spatial_holdout", spatial_column="zone",
        validation_fraction=0.25, test_fraction=0.25,
        random_seed=7, output_dir="results", save_model=True,
    )
    result = Experiment(
        config, frame, site_attributes=site_attributes,
        site_distances=distances,
    ).run(manifest_path="manifest.json")
    assert result.status == "success"
    assert result.model is not None and result.model.converged
    assert np.isfinite(result.validation_loglik)
    assert result.split is not None
    partitions = (
        result.split.train_idx, result.split.validation_idx,
        result.split.test_idx,
    )
    zone_sets = [set(frame.iloc[idx]["zone"]) for idx in partitions]
    assert zone_sets[0].isdisjoint(zone_sets[1])
    assert zone_sets[0].isdisjoint(zone_sets[2])
    assert zone_sets[1].isdisjoint(zone_sets[2])
    assert "AC_retail" not in frame.columns
    manifest = json.loads(
        (tmp_path / "manifest.json").read_text(encoding="utf-8")
    )
    artifact_path = tmp_path / manifest["artifacts"]["run"]
    artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
    assert artifact["status"] == "success"
    assert artifact["validation_method"] == "spatial_holdout"
    assert set(artifact["holdout"]["coefficients"]) == set(
        result.model.coeff_names
    )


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
    diagnostics = artifact["holdout"]["diagnostics"]
    assert diagnostics["inference_status"] == "ok"
    assert diagnostics["trace"]
    assert all(
        np.isfinite(entry["loglike"]) for entry in diagnostics["trace"]
    )
    boundaries = diagnostics["variance_boundaries"]
    assert boundaries["coefficients"]["ln_dist"]["distribution"] == "n"
    assert boundaries["coefficients"]["ln_dist"]["at_boundary"] is False


def test_bi_acdc_fit_rejects_unsupported_optimizer_options(synthetic):
    data, spec, _beta, y = synthetic
    model = BIACDCConditionalLogit(spec)
    with pytest.raises(ValueError, match="does not support"):
        model.fit(data, y, method="bfgs", options={"ftol": 1e-6})
    with pytest.raises(ValueError, match="unsupported optimizer"):
        model.fit(data, y, method="newton")


def test_bi_acdc_run_passes_optimizer_settings_to_fit(
    tmp_path, monkeypatch,
):
    import SearchLibrium.bi_acdc as bi_acdc_module

    monkeypatch.chdir(tmp_path)
    frame, site_attributes, distances = _bi_acdc_frame(n_groups=36)
    calls = []
    real_minimize = bi_acdc_module.minimize

    def recording_minimize(fun, x0, *args, **kwargs):
        calls.append((kwargs.get("method"), dict(kwargs.get("options") or {})))
        return real_minimize(fun, x0, *args, **kwargs)

    monkeypatch.setattr(bi_acdc_module, "minimize", recording_minimize)
    config = ExperimentConfig(
        name="bi_opts", model_family="bi_acdc_cl",
        choice_id_column="choice_id",
        landuse_variables=("retail",), acdc_variables=("retail",),
        optimizer="slsqp", optimizer_options={"maxiter": 7, "ftol": 1e-4},
        max_iterations=99,
        validation_method="grouped_holdout",
        validation_fraction=0.2, test_fraction=0.2,
        random_seed=7, output_dir="results",
    )
    result = Experiment(
        config, frame, site_attributes=site_attributes,
        site_distances=distances,
    ).run()
    assert result.status == "success"
    assert calls == [("SLSQP", {"maxiter": 7, "ftol": 1e-4})]

    calls.clear()
    limited = ExperimentConfig(
        name="bi_limited", model_family="bi_acdc_cl",
        choice_id_column="choice_id",
        landuse_variables=("retail",), acdc_variables=("retail",),
        optimizer="bfgs", optimizer_options={"gtol": 1e-3},
        max_iterations=1,
        validation_method="grouped_holdout",
        validation_fraction=0.2, test_fraction=0.2,
        random_seed=7, output_dir="results",
    )
    limited_result = Experiment(
        limited, frame, site_attributes=site_attributes,
        site_distances=distances,
    ).run()
    assert calls == [("BFGS", {"gtol": 1e-3, "maxiter": 1})]
    assert limited_result.model.converged is False


def test_search_candidates_runs_bi_acdc_with_site_data_and_ranks(
    tmp_path, monkeypatch,
):
    monkeypatch.chdir(tmp_path)
    frame, site_attributes, distances = _bi_acdc_frame(n_groups=60)
    shared = dict(
        model_family="bi_acdc_cl",
        choice_id_column="choice_id",
        optimizer="bfgs",
        validation_method="grouped_holdout",
        validation_fraction=0.2, test_fraction=0.2,
        random_seed=7, output_dir="results",
        selection_objective="validation_loglikelihood",
    )
    missing = ExperimentConfig(
        name="bad_column", landuse_variables=("retail",),
        interactions=(("missing_income", "retail"),), **shared,
    )
    full = ExperimentConfig(
        name="full", landuse_variables=("retail", "recreation"),
        acdc_variables=("retail",), interactions=(("income", "retail"),),
        **shared,
    )
    reduced = ExperimentConfig(
        name="reduced", landuse_variables=("recreation",),
        include_distance=False, **shared,
    )
    assert "AC_retail" not in frame.columns
    search = Experiment(
        full, frame, site_attributes=site_attributes,
        site_distances=distances,
    ).search_candidates([missing, reduced, full])
    assert search.status == "success"
    assert search.selection_direction == "maximize"
    by_name = {candidate.name: candidate for candidate in search.candidates}
    assert by_name["bad_column"].status == "failed"
    assert by_name["bad_column"].selection_score is None
    assert "missing_income" in by_name["bad_column"].error
    assert by_name["bad_column"].result is None
    for name in ("reduced", "full"):
        outcome = by_name[name]
        assert outcome.status == "success"
        result = outcome.result
        assert result is not None and result.status == "success"
        assert outcome.selection_score == pytest.approx(
            result.validation_loglik
        )
        assert outcome.selection_direction == "maximize"
    assert set(by_name["full"].result.model.coeff_names) == {
        "ln_dist", "retail", "recreation", "AC_retail", "AS_retail",
        "incomexretail",
    }
    assert by_name["full"].selection_score > by_name["reduced"].selection_score
    scores = [
        candidate.selection_score
        for candidate in search.candidates
        if candidate.status == "success"
    ]
    assert search.best is not None
    assert search.best.name == "full"
    assert search.best.selection_score == pytest.approx(max(scores))
    assert search.history_path == "results/full_search_history.json"
    history = json.loads(
        (tmp_path / "results" / "full_search_history.json").read_text(
            encoding="utf-8"
        )
    )
    assert history["kind"] == "candidate_search"
    assert history["status"] == "success"
    assert history["best"]["name"] == "full"
    entries = {entry["name"]: entry for entry in history["candidates"]}
    assert entries["bad_column"]["status"] == "failed"
    assert entries["bad_column"]["trace"] == []
    assert entries["full"]["status"] == "success"
    assert entries["full"]["selection_score"] == pytest.approx(
        by_name["full"].selection_score
    )
    trace = entries["full"]["trace"]
    assert trace
    assert [entry["iteration"] for entry in trace] == list(range(len(trace)))
    assert all(np.isfinite(entry["loglike"]) for entry in trace)


def test_bi_acdc_cl_fit_records_convergence_trace(synthetic):
    data, spec, beta, y = synthetic
    model = BIACDCConditionalLogit(spec).fit(
        data, y, method="bfgs", options={"maxiter": 5},
    )
    trace = model.result_["trace"]
    assert trace[0]["iteration"] == 0
    assert trace[0]["loglike"] == pytest.approx(
        model.loglike(np.zeros(len(beta))), abs=1e-9,
    )
    assert [entry["iteration"] for entry in trace] == list(range(len(trace)))
    assert all(np.isfinite(entry["loglike"]) for entry in trace)


def test_warm_start_vector_maps_shared_parameters():
    cl_spec = BIACDCSpec(landuse=("retail", "recreation"))
    previous = BIACDCConditionalLogit(cl_spec)
    previous.result_ = {
        "model": "BI-ACDC-CL",
        "coef": {"ln_dist": -1.2, "retail": 0.8, "recreation": 0.5},
        "loglike": -10.0, "success": True, "n_params": 3, "bic": 20.0,
    }
    target = BIACDCSpec(
        landuse=("retail", "recreation", "leisure"),
        random={"retail": "nln", "recreation": "tn"},
    )
    start = warm_start_vector(previous, target)
    assert start is not None
    k = len(target.coef_names)
    np.testing.assert_allclose(start[:k], [-1.2, 0.8, 0.5, 0.0])
    np.testing.assert_allclose(
        start[k:], [np.log(0.5), np.log(0.5)],
    )

    previous_mxl = BIACDCMixedLogit(
        BIACDCSpec(
            landuse=("retail", "recreation"),
            random={"ln_dist": "n", "retail": "n"},
        ),
        correlated=True,
    )
    previous_mxl.result_ = {
        "model": "BI-ACDC-MXL",
        "coef": {
            "ln_dist": -1.2, "retail": 0.8, "recreation": 0.5,
            "sd_ln_dist": 0.3, "sd_retail": 0.2,
            "chol_retail_ln_dist": 0.1,
        },
        "loglike": -9.0, "success": True, "n_params": 6, "bic": 18.0,
        "correlated": True, "panel": False, "n_panels": 10,
    }
    target_mxl = BIACDCSpec(
        landuse=("retail", "recreation"),
        random={"ln_dist": "nln", "retail": "tn"},
    )
    start_mxl = warm_start_vector(
        previous_mxl, target_mxl, correlated=True,
    )
    assert start_mxl is not None
    k = len(target_mxl.coef_names)
    np.testing.assert_allclose(start_mxl[:k], [-1.2, 0.8, 0.5])
    np.testing.assert_allclose(
        start_mxl[k:k + 2], [np.log(0.3), np.log(0.2)],
    )
    assert start_mxl[k + 2] == pytest.approx(0.1)

    unrelated = BIACDCSpec(landuse=("leisure",), include_distance=False)
    assert warm_start_vector(previous, unrelated) is None


def test_search_candidates_warm_starts_bi_acdc_from_nearest_fit(
    tmp_path, monkeypatch,
):
    import SearchLibrium.bi_acdc as bi_acdc_module

    monkeypatch.chdir(tmp_path)
    frame, site_attributes, distances = _bi_acdc_frame(n_groups=36)
    starts = []
    real_minimize = bi_acdc_module.minimize

    def recording_minimize(fun, x0, *args, **kwargs):
        starts.append(np.asarray(x0, float).copy())
        return real_minimize(fun, x0, *args, **kwargs)

    monkeypatch.setattr(bi_acdc_module, "minimize", recording_minimize)
    shared = dict(
        model_family="bi_acdc_cl",
        choice_id_column="choice_id",
        optimizer="bfgs",
        validation_method="grouped_holdout",
        validation_fraction=0.2, test_fraction=0.2,
        random_seed=7, output_dir="results",
    )
    retail_only = ExperimentConfig(
        name="retail_only", landuse_variables=("retail",), **shared,
    )
    recreation_only = ExperimentConfig(
        name="recreation_only", landuse_variables=("recreation",),
        include_distance=False, **shared,
    )
    combined = ExperimentConfig(
        name="combined", landuse_variables=("retail", "recreation"),
        **shared,
    )
    search = Experiment(
        combined, frame, site_attributes=site_attributes,
        site_distances=distances,
    ).search_candidates([retail_only, recreation_only, combined])
    assert search.status == "success"
    assert len(starts) == 3
    np.testing.assert_allclose(starts[0], np.zeros(2))
    np.testing.assert_allclose(starts[1], np.zeros(1))
    first_model = search.candidates[0].result.model
    coefficients = first_model.result_["coef"]
    np.testing.assert_allclose(
        starts[2], [coefficients["ln_dist"], coefficients["retail"], 0.0],
    )


def test_bi_acdc_pbs_candidate_jobs_write_scripts_and_run_jobs(
    tmp_path, monkeypatch, capsys,
):
    from SearchLibrium.experiment_jobs import (
        main as job_main, write_pbs_candidate_jobs,
    )

    monkeypatch.chdir(tmp_path)
    frame, site_attributes, distances = _bi_acdc_frame(n_groups=36)
    data_path = tmp_path / "choices.csv"
    frame.to_csv(data_path, index=False)
    sites_path = tmp_path / "sites.csv"
    site_attributes.to_csv(sites_path)
    distances_path = tmp_path / "distances.csv"
    distances.to_csv(distances_path)
    shared = dict(
        choice_id_column="choice_id",
        site_id_column="site_id",
        validation_method="grouped_holdout",
        validation_fraction=0.2, test_fraction=0.2,
        random_seed=7, save_model=True,
    )
    cl_config = ExperimentConfig(
        name="candidate_cl", model_family="bi_acdc_cl",
        landuse_variables=("retail",), acdc_variables=("retail",),
        output_dir=str(tmp_path / "results_cl"), **shared,
    )
    mxl_config = ExperimentConfig(
        name="candidate_mxl", model_family="bi_acdc_mxl",
        landuse_variables=("retail",),
        random_coefficients={"ln_dist": "n"},
        random_draws=10, optimizer="bfgs",
        output_dir=str(tmp_path / "results_mxl"), **shared,
    )
    jobs = write_pbs_candidate_jobs(
        [cl_config, mxl_config], data_path, tmp_path / "pbs",
        site_attributes_path=sites_path,
        site_distances_path=distances_path,
        python_executable="/opt/python/bin/python",
    )
    assert [job.name for job in jobs] == ["candidate_cl", "candidate_mxl"]
    for job in jobs:
        assert job.script_path.name == f"job_{job.name}.pbs"
        assert job.config_path.is_file()
        script = job.script_path.read_text(encoding="utf-8")
        assert script.startswith("#!/bin/bash -l\n")
        assert f"#PBS -N sl_{job.name}" in script
        assert "#PBS -l select=1:ncpus=1:mem=16gb" in script
        assert "/opt/python/bin/python" in script
        assert "-m SearchLibrium.experiment_jobs" in script
        assert str(job.config_path) in script
        assert str(data_path.resolve()) in script
        assert str(sites_path.resolve()) in script
        assert str(distances_path.resolve()) in script
        assert str(job.manifest_path) in script
    families = ["bi_acdc_cl", "bi_acdc_mxl"]
    for job, family in zip(jobs, families):
        exit_code = job_main([
            "--config", str(job.config_path),
            "--data", str(data_path),
            "--site-attributes", str(sites_path),
            "--site-distances", str(distances_path),
            "--manifest", str(job.manifest_path),
        ])
        assert exit_code == 0
        output = capsys.readouterr().out.strip().splitlines()[-1]
        summary = json.loads(output)
        assert summary["name"] == job.name
        assert summary["status"] == "success"
        assert job.manifest_path.is_file()
        manifest = json.loads(
            job.manifest_path.read_text(encoding="utf-8")
        )
        assert manifest["config"]["name"] == job.name
        assert manifest["config"]["model_family"] == family
        artifact_path = (
            job.manifest_path.parent / manifest["artifacts"]["run"]
        )
        assert artifact_path.is_file()
        artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
        assert artifact["status"] == "success"
        assert artifact["validation_method"] == "grouped_holdout"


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


def test_mxl_correlated_requires_two_random_coefficients(synthetic):
    data, spec, _beta, _y = synthetic
    one_random = BIACDCSpec(
        landuse=spec.landuse, acdc=spec.acdc,
        interactions=spec.interactions, random={"ln_dist": "n"},
    )
    with pytest.raises(ValueError, match="at least two random"):
        BIACDCMixedLogit(one_random, correlated=True)


def test_mxl_correlated_zero_offdiagonal_matches_independent(synthetic):
    data, spec, beta, y = synthetic
    mspec = BIACDCSpec(
        landuse=spec.landuse, acdc=spec.acdc,
        interactions=spec.interactions,
        random={"ln_dist": "n", "retail": "n"},
    )
    independent = BIACDCMixedLogit(mspec, n_draws=15)
    correlated = BIACDCMixedLogit(mspec, n_draws=15, correlated=True)
    independent._setup(data, y, None, "distance")
    correlated._setup(data, y, None, "distance")
    independent.eps = independent._draws(len(y))
    correlated.eps = correlated._draws(len(y))
    theta_independent = np.r_[beta, np.log(0.1), np.log(0.2)]
    theta_correlated = np.r_[beta, np.log(0.1), np.log(0.2), 0.0]
    assert correlated.n_params == independent.n_params + 1
    assert correlated.loglike(theta_correlated) == pytest.approx(
        independent.loglike(theta_independent), rel=1e-12, abs=1e-12,
    )


def test_mxl_panel_loglike_shares_draws_within_panel(synthetic):
    from scipy.special import logsumexp

    data, spec, beta, y = synthetic
    mspec = BIACDCSpec(
        landuse=spec.landuse, acdc=spec.acdc,
        interactions=spec.interactions,
        random={"ln_dist": "n", "retail": "n"},
    )
    model = BIACDCMixedLogit(mspec, n_draws=12, correlated=True)
    n = len(y)
    panels = np.repeat(np.arange(n // 3), 3)
    model._setup(data, y, None, "distance")
    _unique, inverse = np.unique(panels, return_inverse=True)
    model.panel_index = inverse
    model.n_panels = int(inverse.max()) + 1
    model.eps_index = inverse
    model.eps = model._draws(model.n_panels)
    theta = np.r_[beta, np.log(0.3), np.log(0.2), 0.15]
    panel_loglik = model.loglike(theta)
    betas = model._betas(theta)
    utility = np.einsum("njk,nrk->nrj", model.X, betas)
    utility = np.where(model.av[:, None, :], utility, -np.inf)
    logp = utility - logsumexp(utility, axis=2, keepdims=True)
    chosen = logp[np.arange(n), :, y]
    expected = 0.0
    for panel in range(model.n_panels):
        rows = np.flatnonzero(inverse == panel)
        expected += (
            logsumexp(chosen[rows].sum(axis=0))
            - np.log(model.n_draws)
        )
    assert panel_loglik == pytest.approx(expected, rel=1e-12, abs=1e-12)
    model.panel_index = None
    model.eps_index = None
    model.eps = model._draws(n)
    cross_sectional = model.loglike(theta)
    assert panel_loglik != pytest.approx(cross_sectional)


def test_mxl_correlated_panel_recovers_covariance():
    rng = np.random.default_rng(7)
    n_panels, cases_per_panel, alternatives = 300, 3, 4
    n_cases = n_panels * cases_per_panel
    data = {
        "distance": rng.uniform(0.3, 5.0, (n_cases, alternatives)),
        "retail": rng.uniform(-2.0, 2.0, (n_cases, alternatives)),
    }
    spec = BIACDCSpec(
        landuse=("retail",), random={"ln_dist": "n", "retail": "n"},
    )
    design = build_design(data, spec)
    mu = np.array([-1.0, 0.8])
    sd = np.array([0.6, 0.5])
    correlation = 0.5
    factor = np.array([
        [sd[0], 0.0],
        [correlation * sd[1], np.sqrt(1 - correlation**2) * sd[1]],
    ])
    panel_betas = mu + rng.standard_normal((n_panels, 2)) @ factor.T
    betas = np.repeat(panel_betas, cases_per_panel, axis=0)
    utility = (
        np.einsum("njk,nk->nj", design, betas)
        + rng.gumbel(size=(n_cases, alternatives))
    )
    y = utility.argmax(axis=1)
    panels = np.repeat(np.arange(n_panels), cases_per_panel)
    model = BIACDCMixedLogit(
        spec, n_draws=80, seed=11, correlated=True,
    )
    model.fit(
        data, y, panels=panels, method="bfgs",
        options={"maxiter": 300, "gtol": 1e-4},
    )
    assert model.result_["panel"] is True
    assert model.result_["correlated"] is True
    assert model.result_["n_panels"] == n_panels
    assert "chol_retail_ln_dist" in model.coeff_names
    covariance = model.random_covariance()
    recovered_sd = np.sqrt(np.diag(covariance))
    recovered_correlation = model.random_correlation()[1, 0]
    np.testing.assert_allclose(recovered_sd, sd, atol=0.2)
    assert recovered_correlation == pytest.approx(correlation, abs=0.2)
    covariance_diag = model.variance_diagnostics()["covariance"]
    assert covariance_diag["singular"] is False
    assert covariance_diag["high_correlation"] is False
    assert covariance_diag["max_abs_correlation"] == pytest.approx(
        abs(recovered_correlation),
    )
    assert covariance_diag["pairs"][0]["coefficient_a"] == "ln_dist"
    assert covariance_diag["pairs"][0]["coefficient_b"] == "retail"


def test_mxl_panel_bic_uses_n_panels_and_can_change_ranking():
    rng = np.random.default_rng(7)
    n_panels, cases_per_panel, alternatives = 120, 10, 4
    n_cases = n_panels * cases_per_panel
    data = {
        "distance": rng.uniform(0.3, 5.0, (n_cases, alternatives)),
        "retail": rng.uniform(-2.0, 2.0, (n_cases, alternatives)),
    }
    spec_one = BIACDCSpec(
        landuse=("retail",), random={"ln_dist": "n"},
    )
    spec_two = BIACDCSpec(
        landuse=("retail",), random={"ln_dist": "n", "retail": "n"},
    )
    design = build_design(data, spec_one)
    panel_betas = np.column_stack([
        -1.0 + 0.5 * rng.standard_normal(n_panels),
        0.8 + 0.22 * rng.standard_normal(n_panels),
    ])
    betas = np.repeat(panel_betas, cases_per_panel, axis=0)
    utility = (
        np.einsum("njk,nk->nj", design, betas)
        + rng.gumbel(size=(n_cases, alternatives))
    )
    y = utility.argmax(axis=1)
    panels = np.repeat(np.arange(n_panels), cases_per_panel)
    models = {}
    for label, spec in (("one", spec_one), ("two", spec_two)):
        model = BIACDCMixedLogit(spec, n_draws=40, seed=11)
        model.fit(
            data, y, panels=panels, method="bfgs",
            options={"maxiter": 250, "gtol": 1e-4},
        )
        assert model.result_["panel"] is True
        assert model.result_["n_panels"] == n_panels
        assert model.converged
        assert model.bic == pytest.approx(
            -2.0 * model.loglik + model.n_params * np.log(n_panels)
        )
        models[label] = model
    old_bic = {
        label: -2.0 * model.loglik
        + model.n_params * np.log(n_cases)
        for label, model in models.items()
    }
    assert old_bic["one"] < old_bic["two"]
    assert models["two"].bic < models["one"].bic
    cross_sectional = BIACDCMixedLogit(spec_one, n_draws=40, seed=11)
    cross_sectional.fit(
        data, y, method="bfgs",
        options={"maxiter": 250, "gtol": 1e-4},
    )
    assert cross_sectional.result_["panel"] is False
    assert cross_sectional.result_["n_panels"] == n_cases
    assert cross_sectional.bic == pytest.approx(
        -2.0 * cross_sectional.loglik
        + cross_sectional.n_params * np.log(n_cases)
    )


@pytest.mark.parametrize(
    ("distribution", "mu", "sigma"),
    [
        ("n", 1.0, 0.6),
        ("ln", 0.0, 0.45),
        ("nln", 0.0, 0.45),
        ("tn", 1.5, 0.6),
    ],
)
def test_mxl_synthetic_sd_recovery_for_random_distributions(
    distribution, mu, sigma,
):
    rng = np.random.default_rng(7)
    n_panels, cases_per_panel, alternatives = 600, 3, 4
    n_cases = n_panels * cases_per_panel
    data = {
        "distance": rng.uniform(0.3, 5.0, (n_cases, alternatives)),
        "retail": rng.uniform(-2.0, 2.0, (n_cases, alternatives)),
    }
    spec = BIACDCSpec(
        landuse=("retail",), random={"retail": distribution},
    )
    design = build_design(data, spec)
    latent = mu + sigma * rng.standard_normal(n_panels)
    if distribution == "ln":
        coefficient = np.exp(latent)
    elif distribution == "nln":
        coefficient = -np.exp(latent)
    elif distribution == "tn":
        coefficient = np.abs(latent)
    else:
        coefficient = latent
    retail = spec.coef_names.index("retail")
    distance = spec.coef_names.index("ln_dist")
    utility = (
        design[:, :, retail] * np.repeat(
            coefficient, cases_per_panel,
        )[:, None]
        + design[:, :, distance] * -1.0
        + rng.gumbel(size=(n_cases, alternatives))
    )
    y = utility.argmax(axis=1)
    panels = np.repeat(np.arange(n_panels), cases_per_panel)
    model = BIACDCMixedLogit(spec, n_draws=120, seed=11)
    model.fit(
        data, y, panels=panels, method="l-bfgs-b",
        options={"maxiter": 500, "ftol": 1e-12, "gtol": 1e-3},
    )
    assert model.result_["success"] is True
    latent_sd = model.result_["coef"]["sd_retail"]
    assert latent_sd == pytest.approx(sigma, abs=0.12)
    diagnostics = model.variance_diagnostics()
    assert diagnostics["at_boundary"] is False
    entry = diagnostics["coefficients"]["retail"]
    assert entry["distribution"] == distribution
    assert entry["latent_sd"] == pytest.approx(latent_sd)
    assert entry["latent_variance"] == pytest.approx(latent_sd**2)
    fitted_mean = model.result_["coef"]["retail"]
    if distribution == "n":
        expected_coefficient_sd = latent_sd
    elif distribution in ("ln", "nln"):
        expected_coefficient_sd = (
            np.sqrt(np.expm1(latent_sd**2))
            * np.exp(fitted_mean + latent_sd**2 / 2.0)
        )
    else:
        ratio = fitted_mean / latent_sd
        folded_mean = (
            latent_sd * np.sqrt(2.0 / np.pi) * np.exp(-0.5 * ratio**2)
            + fitted_mean * (2.0 * ndtr(ratio) - 1.0)
        )
        expected_coefficient_sd = np.sqrt(
            max(
                fitted_mean**2 + latent_sd**2 - folded_mean**2,
                0.0,
            )
        )
    assert entry["coefficient_sd"] == pytest.approx(
        expected_coefficient_sd,
    )
    assert entry["coefficient_variance"] == pytest.approx(
        expected_coefficient_sd**2,
    )
    if distribution in ("ln", "nln"):
        assert entry["coefficient_sd"] > entry["latent_sd"]
    assert entry["at_zero"] is False
    assert entry["at_large"] is False


@pytest.mark.slow
@pytest.mark.parametrize(
    ("distribution", "mu", "sigma"),
    [
        ("n", 1.0, 0.6),
        ("ln", 0.0, 0.45),
        ("nln", 0.0, 0.45),
        ("tn", 1.5, 0.6),
    ],
)
def test_mxl_multi_seed_sd_recovery(distribution, mu, sigma):
    for seed in (5, 19, 43):
        rng = np.random.default_rng(seed)
        n_panels, cases_per_panel, alternatives = 600, 3, 4
        n_cases = n_panels * cases_per_panel
        data = {
            "distance": rng.uniform(0.3, 5.0, (n_cases, alternatives)),
            "retail": rng.uniform(-2.0, 2.0, (n_cases, alternatives)),
        }
        spec = BIACDCSpec(
            landuse=("retail",), random={"retail": distribution},
        )
        design = build_design(data, spec)
        latent = mu + sigma * rng.standard_normal(n_panels)
        if distribution == "ln":
            coefficient = np.exp(latent)
        elif distribution == "nln":
            coefficient = -np.exp(latent)
        elif distribution == "tn":
            coefficient = np.abs(latent)
        else:
            coefficient = latent
        retail = spec.coef_names.index("retail")
        distance = spec.coef_names.index("ln_dist")
        utility = (
            design[:, :, retail] * np.repeat(
                coefficient, cases_per_panel,
            )[:, None]
            + design[:, :, distance] * -1.0
            + rng.gumbel(size=(n_cases, alternatives))
        )
        y = utility.argmax(axis=1)
        panels = np.repeat(np.arange(n_panels), cases_per_panel)
        model = BIACDCMixedLogit(spec, n_draws=100, seed=11 + seed)
        model.fit(
            data, y, panels=panels, method="l-bfgs-b",
            options={"maxiter": 500, "ftol": 1e-12, "gtol": 1e-3},
        )
        label = f"{distribution} seed {seed}"
        assert model.result_["success"] is True, label
        recovered = model.result_["coef"]["sd_retail"]
        assert recovered == pytest.approx(sigma, abs=0.2), label
        diagnostics = model.result_["variance_boundaries"]
        assert diagnostics is not None, label
        assert diagnostics["at_boundary"] is False, label


def test_mxl_folded_normal_negative_start_recovers_positive_mean():
    rng = np.random.default_rng(7)
    n_panels, cases_per_panel, alternatives = 600, 3, 4
    n_cases = n_panels * cases_per_panel
    data = {
        "distance": rng.uniform(0.3, 5.0, (n_cases, alternatives)),
        "retail": rng.uniform(-2.0, 2.0, (n_cases, alternatives)),
    }
    spec = BIACDCSpec(
        landuse=("retail",), random={"retail": "tn"},
    )
    design = build_design(data, spec)
    latent = 1.5 + 0.6 * rng.standard_normal(n_panels)
    retail = spec.coef_names.index("retail")
    distance = spec.coef_names.index("ln_dist")
    utility = (
        design[:, :, retail] * np.repeat(
            np.abs(latent), cases_per_panel,
        )[:, None]
        + design[:, :, distance] * -1.0
        + rng.gumbel(size=(n_cases, alternatives))
    )
    y = utility.argmax(axis=1)
    panels = np.repeat(np.arange(n_panels), cases_per_panel)
    model = BIACDCMixedLogit(spec, n_draws=100, seed=11)
    model.fit(
        data, y, panels=panels, method="l-bfgs-b",
        start=np.array([-1.0, -1.5, np.log(0.8)]),
        options={"maxiter": 500, "ftol": 1e-12, "gtol": 1e-3},
    )
    assert model.result_["success"] is True
    recovered_mean = model.result_["coef"]["retail"]
    assert recovered_mean == pytest.approx(1.5, abs=0.2)
    assert recovered_mean > 0
    assert model.result_["coef"]["sd_retail"] == pytest.approx(
        0.6, abs=0.12,
    )
    assert model.result_["tn_refit"] is True
    assert model.result_["tn_sign_canonicalized"] is True
    final_theta = model._theta_fit
    assert model.result_["loglike"] == pytest.approx(
        model.loglike(final_theta), abs=1e-8,
    )
    assert np.max(np.abs(model.gradient(final_theta))) < 1e-2
    held_out = fitted_loglik(model, data, y, panels=panels)
    assert held_out == pytest.approx(
        model.loglike(final_theta), abs=1e-8,
    )


def test_mxl_canonicalizes_folded_normal_sign_in_correlated_cholesky():
    from SearchLibrium.bi_acdc import _canonicalize_random_means

    for rand_dist, rand_idx in (
        (("tn", "n"), (1, 0)),
        (("n", "tn"), (0, 1)),
    ):
        est = np.array([0.25, -1.5, 0.4, 0.3, 0.2])
        canonical = _canonicalize_random_means(
            est, rand_idx, rand_dist, ((1, 0),), 2, 2,
        )
        assert canonical[1] == pytest.approx(1.5)
        assert canonical[0] == pytest.approx(0.25)
        assert canonical[4] == pytest.approx(-0.2)
        assert canonical[2] == pytest.approx(0.4)
        assert canonical[3] == pytest.approx(0.3)


def test_mxl_variance_diagnostics_flags_boundaries(synthetic):
    data, spec, _beta, y = synthetic
    mspec = BIACDCSpec(
        landuse=("retail",), random={"ln_dist": "n", "retail": "tn"},
    )
    model = BIACDCMixedLogit(mspec)
    model._setup(data, y, None, "distance")
    model.result_ = {"coef": {
        **{name: 0.0 for name in mspec.coef_names},
        "sd_ln_dist": 1e-5,
        "sd_retail": 100.0,
    }}
    diagnostics = model.variance_diagnostics()
    assert diagnostics["at_boundary"] is True
    assert diagnostics["tolerance_basis"] == (
        "coefficient_sd * attribute_within_sd"
    )
    zero = diagnostics["coefficients"]["ln_dist"]
    assert zero["distribution"] == "n"
    assert zero["at_zero"] is True
    assert zero["at_large"] is False
    assert zero["at_boundary"] is True
    assert zero["latent_sd"] == pytest.approx(1e-5)
    assert zero["latent_variance"] == pytest.approx(1e-10)
    assert zero["coefficient_sd"] == pytest.approx(1e-5)
    assert zero["coefficient_variance"] == pytest.approx(1e-10)
    assert zero["attribute_within_sd"] > 0.0
    assert zero["utility_sd"] == pytest.approx(
        1e-5 * zero["attribute_within_sd"],
    )
    large = diagnostics["coefficients"]["retail"]
    assert large["distribution"] == "tn"
    assert large["at_zero"] is False
    assert large["at_large"] is True
    assert large["at_boundary"] is True
    assert large["latent_sd"] == pytest.approx(100.0)
    assert large["latent_variance"] == pytest.approx(10000.0)
    folded_sd = 100.0 * np.sqrt(1.0 - 2.0 / np.pi)
    assert large["coefficient_sd"] == pytest.approx(folded_sd)
    assert large["coefficient_variance"] == pytest.approx(folded_sd**2)
    assert large["attribute_within_sd"] > 0.0
    assert large["utility_sd"] == pytest.approx(
        folded_sd * large["attribute_within_sd"],
    )
    assert large["utility_sd"] >= diagnostics["large_tolerance"]
    custom = model.variance_diagnostics(
        zero_tolerance=1e-6, large_tolerance=200.0,
    )
    assert custom["at_boundary"] is False
    with pytest.raises(ValueError, match="zero_tolerance"):
        model.variance_diagnostics(zero_tolerance=0)
    with pytest.raises(ValueError, match="large_tolerance"):
        model.variance_diagnostics(zero_tolerance=1.0, large_tolerance=1.0)
    with pytest.raises(RuntimeError, match="not been fitted"):
        BIACDCMixedLogit(mspec).variance_diagnostics()


def test_mxl_variance_tolerances_are_scale_relative(synthetic):
    data, spec, _beta, y = synthetic
    mspec = BIACDCSpec(landuse=("retail",), random={"retail": "n"})
    design = build_design(data, mspec)
    retail_index = mspec.coef_names.index("retail")
    retail = design[:, :, retail_index]
    centered = retail - retail.mean(axis=1, keepdims=True)
    expected_attr_sd = np.sqrt(np.mean(centered**2))

    def diagnostics_for(scale, coefficient_sd):
        scaled = dict(data)
        scaled["retail"] = data["retail"] * scale
        model = BIACDCMixedLogit(mspec)
        model._setup(scaled, y, None, "distance")
        model.result_ = {"coef": {
            **{name: 0.0 for name in mspec.coef_names},
            "sd_retail": coefficient_sd,
        }}
        return model.variance_diagnostics()["coefficients"]["retail"]

    base_zero = diagnostics_for(1.0, 0.5e-3 / expected_attr_sd)
    scaled_zero = diagnostics_for(1000.0, 0.5e-6 / expected_attr_sd)
    assert base_zero["attribute_within_sd"] == pytest.approx(
        expected_attr_sd,
    )
    assert scaled_zero["attribute_within_sd"] == pytest.approx(
        expected_attr_sd * 1000.0,
    )
    assert base_zero["utility_sd"] == pytest.approx(0.5e-3)
    assert scaled_zero["utility_sd"] == pytest.approx(base_zero["utility_sd"])
    assert base_zero["at_zero"] is True
    assert scaled_zero["at_zero"] is True
    assert base_zero["at_large"] is False
    assert scaled_zero["at_large"] is False

    base_large = diagnostics_for(1.0, 12.0 / expected_attr_sd)
    scaled_large = diagnostics_for(1000.0, 12.0e-3 / expected_attr_sd)
    assert base_large["utility_sd"] == pytest.approx(12.0)
    assert scaled_large["utility_sd"] == pytest.approx(12.0)
    assert base_large["at_large"] is True
    assert scaled_large["at_large"] is True
    assert base_large["at_zero"] is False
    assert scaled_large["at_zero"] is False


@pytest.mark.parametrize("distribution", ["n", "ln", "nln", "tn"])
def test_mxl_variance_utility_sd_for_transformed_distributions(
    synthetic, distribution,
):
    data, _spec, _beta, y = synthetic
    mspec = BIACDCSpec(
        landuse=("retail",), random={"retail": distribution},
    )
    model = BIACDCMixedLogit(mspec)
    model._setup(data, y, None, "distance")
    if distribution in ("ln", "nln"):
        mean, latent_sd = 0.3, 1.2
        expected_coefficient_sd = (
            np.sqrt(np.expm1(latent_sd**2))
            * np.exp(mean + latent_sd**2 / 2.0)
        )
    elif distribution == "tn":
        mean, latent_sd = 0.2, 0.8
        ratio = mean / latent_sd
        folded_mean = (
            latent_sd * np.sqrt(2.0 / np.pi) * np.exp(-0.5 * ratio**2)
            + mean * (2.0 * ndtr(ratio) - 1.0)
        )
        expected_coefficient_sd = np.sqrt(
            mean**2 + latent_sd**2 - folded_mean**2,
        )
    else:
        mean, latent_sd = 0.4, 0.9
        expected_coefficient_sd = latent_sd
    model.result_ = {"coef": {
        **{name: 0.0 for name in mspec.coef_names},
        "retail": mean,
        "sd_retail": latent_sd,
    }}
    diagnostics = model.variance_diagnostics(large_tolerance=50.0)
    entry = diagnostics["coefficients"]["retail"]
    assert entry["distribution"] == distribution
    assert entry["coefficient_sd"] == pytest.approx(expected_coefficient_sd)
    expected_utility_sd = (
        expected_coefficient_sd * entry["attribute_within_sd"]
    )
    assert entry["utility_sd"] == pytest.approx(expected_utility_sd)
    assert entry["at_zero"] is False
    assert entry["at_large"] == (expected_utility_sd >= 50.0)
    assert entry["at_boundary"] == entry["at_large"]


def _correlated_diagnostics(
    synthetic, random, values, *, landuse=("retail",), **kwargs,
):
    data, _spec, _beta, y = synthetic
    spec = BIACDCSpec(landuse=landuse, random=random)
    model = BIACDCMixedLogit(spec, correlated=True)
    model._setup(data, y, None, "distance")
    model.result_ = {"coef": {
        **{name: 0.0 for name in spec.coef_names},
        **values,
    }}
    return model.variance_diagnostics(**kwargs)


def _two_random_values(rho):
    return {
        "sd_ln_dist": 0.8,
        "sd_retail": np.sqrt(1.0 - rho**2),
        "chol_retail_ln_dist": rho,
    }


def test_mxl_variance_diagnostics_flags_high_correlation(synthetic):
    random = {"ln_dist": "n", "retail": "n"}
    flagged = _correlated_diagnostics(
        synthetic, random, _two_random_values(0.995),
    )
    covariance = flagged["covariance"]
    assert covariance["max_abs_correlation"] == pytest.approx(0.995)
    assert covariance["high_correlation"] is True
    assert covariance["singular"] is False
    assert covariance["at_boundary"] is True
    assert flagged["at_boundary"] is True
    pair = covariance["pairs"][0]
    assert pair["coefficient_a"] == "ln_dist"
    assert pair["coefficient_b"] == "retail"
    assert pair["correlation"] == pytest.approx(0.995)
    assert pair["at_boundary"] is True
    assert all(
        entry["at_boundary"] is False
        for entry in flagged["coefficients"].values()
    )

    healthy = _correlated_diagnostics(
        synthetic, random, _two_random_values(0.5),
    )
    assert healthy["at_boundary"] is False
    assert healthy["covariance"]["singular"] is False
    assert healthy["covariance"]["high_correlation"] is False
    assert healthy["covariance"]["max_abs_correlation"] == pytest.approx(0.5)
    assert healthy["covariance"]["pairs"][0]["at_boundary"] is False

    negative = _correlated_diagnostics(
        synthetic, random, _two_random_values(-0.995),
    )
    assert negative["covariance"]["high_correlation"] is True
    assert negative["covariance"]["max_abs_correlation"] == pytest.approx(
        0.995,
    )
    assert negative["covariance"]["pairs"][0]["correlation"] == pytest.approx(
        -0.995,
    )
    assert negative["at_boundary"] is True

    relaxed = _correlated_diagnostics(
        synthetic, random, _two_random_values(0.5),
        correlation_tolerance=0.4,
    )
    assert relaxed["covariance"]["high_correlation"] is True
    assert relaxed["at_boundary"] is True

    near = _correlated_diagnostics(
        synthetic, random, _two_random_values(0.98),
        singular_tolerance=0.02,
    )
    assert near["covariance"]["high_correlation"] is False
    assert near["covariance"]["singular"] is True
    assert near["at_boundary"] is True
    strict = _correlated_diagnostics(
        synthetic, random, _two_random_values(0.98),
        singular_tolerance=0.001,
    )
    assert strict["covariance"]["singular"] is False
    assert strict["at_boundary"] is False

    with pytest.raises(ValueError, match="correlation_tolerance"):
        _correlated_diagnostics(
            synthetic, random, _two_random_values(0.5),
            correlation_tolerance=0,
        )
    with pytest.raises(ValueError, match="correlation_tolerance"):
        _correlated_diagnostics(
            synthetic, random, _two_random_values(0.5),
            correlation_tolerance=1.5,
        )
    with pytest.raises(ValueError, match="singular_tolerance"):
        _correlated_diagnostics(
            synthetic, random, _two_random_values(0.5),
            singular_tolerance=0,
        )


def test_mxl_variance_diagnostics_flags_singular_covariance(synthetic):
    pair = _correlated_diagnostics(
        synthetic,
        {"ln_dist": "n", "retail": "n"},
        {
            "sd_ln_dist": 0.8,
            "sd_retail": 0.0,
            "chol_retail_ln_dist": 1.0,
        },
    )
    covariance = pair["covariance"]
    assert covariance["singular"] is True
    assert covariance["high_correlation"] is True
    assert covariance["min_eigenvalue"] == pytest.approx(0.0, abs=1e-12)
    assert covariance["max_eigenvalue"] == pytest.approx(1.64)
    assert pair["at_boundary"] is True
    assert all(
        entry["at_boundary"] is False
        for entry in pair["coefficients"].values()
    )

    triple = _correlated_diagnostics(
        synthetic,
        {"ln_dist": "n", "retail": "n", "recreation": "n"},
        {
            "sd_ln_dist": 1.0,
            "sd_retail": 1.0,
            "sd_recreation": 0.0,
            "chol_retail_ln_dist": 0.0,
            "chol_recreation_ln_dist": 1.0,
            "chol_recreation_retail": 1.0,
        },
        landuse=("retail", "recreation"),
    )
    covariance = triple["covariance"]
    assert covariance["min_eigenvalue"] == pytest.approx(0.0, abs=1e-12)
    assert covariance["max_eigenvalue"] == pytest.approx(3.0)
    assert covariance["high_correlation"] is False
    assert covariance["max_abs_correlation"] == pytest.approx(
        1.0 / np.sqrt(2.0),
    )
    assert covariance["singular"] is True
    assert triple["at_boundary"] is True
    assert all(
        entry["at_boundary"] is False
        for entry in triple["coefficients"].values()
    )


def test_mxl_variance_diagnostics_are_json_safe_for_nonfinite_sd(synthetic):
    from SearchLibrium.experiment import _model_diagnostics

    data, _spec, _beta, y = synthetic
    mspec = BIACDCSpec(
        landuse=("retail",), random={"ln_dist": "n", "retail": "tn"},
    )
    model = BIACDCMixedLogit(mspec)
    model._setup(data, y, None, "distance")
    model.result_ = {
        "coef": {
            **{name: 0.0 for name in mspec.coef_names},
            "sd_ln_dist": np.inf,
            "sd_retail": np.nan,
        },
        "success": True, "loglike": -1.0,
        "n_params": len(mspec.coef_names) + 2, "bic": 10.0,
    }
    diagnostics = model.variance_diagnostics()
    assert diagnostics["at_boundary"] is False
    covariance = diagnostics["covariance"]
    assert covariance["min_eigenvalue"] is None
    assert covariance["max_eigenvalue"] is None
    assert covariance["singular"] is False
    assert covariance["high_correlation"] is False
    assert covariance["at_boundary"] is False
    assert covariance["pairs"][0]["correlation"] is None
    for name in ("ln_dist", "retail"):
        entry = diagnostics["coefficients"][name]
        assert entry["latent_sd"] is None
        assert entry["latent_variance"] is None
        assert entry["coefficient_sd"] is None
        assert entry["coefficient_variance"] is None
        assert entry["finite"] is False
        assert entry["at_zero"] is False
        assert entry["at_large"] is False
        assert entry["at_boundary"] is False
    artifact_diagnostics = _model_diagnostics(model)
    json.dumps(artifact_diagnostics, allow_nan=False)
    assert artifact_diagnostics["variance_boundaries"][
        "coefficients"
    ]["ln_dist"]["latent_sd"] is None
    assert artifact_diagnostics["variance_boundaries"][
        "covariance"
    ]["max_eigenvalue"] is None


def _mxl_panel_dataset(
    seed, n_panels, cases_per_panel, alternatives, heterogeneous,
):
    rng = np.random.default_rng(seed)
    n_cases = n_panels * cases_per_panel
    data = {
        "distance": rng.uniform(0.3, 5.0, (n_cases, alternatives)),
        "retail": rng.uniform(-2.0, 2.0, (n_cases, alternatives)),
    }
    spec = BIACDCSpec(landuse=("retail",))
    design = build_design(data, spec)
    retail = spec.coef_names.index("retail")
    distance = spec.coef_names.index("ln_dist")
    if heterogeneous:
        panel_coef = 1.0 + 0.7 * rng.standard_normal(n_panels)
    else:
        panel_coef = np.full(n_panels, 1.0)
    utility = (
        design[:, :, retail] * np.repeat(
            panel_coef, cases_per_panel,
        )[:, None]
        + design[:, :, distance] * -1.0
        + rng.gumbel(size=(n_cases, alternatives))
    )
    y = utility.argmax(axis=1)
    panels = np.repeat(np.arange(n_panels), cases_per_panel)
    return data, spec, y, panels


def test_mxl_panel_clustered_sandwich_matches_manual_panel_scores():
    n_panels = 80
    data, spec, y, panels = _mxl_panel_dataset(
        19, n_panels, 3, 4, heterogeneous=True,
    )
    mspec = BIACDCSpec(landuse=spec.landuse, random={"retail": "n"})
    model = BIACDCMixedLogit(mspec, n_draws=20, seed=11)
    model.fit(
        data, y, panels=panels, method="bfgs",
        options={"maxiter": 200, "gtol": 1e-4},
    )
    assert model.converged
    assert model.result_["inference_status"] == "ok"
    assert model.result_["bic_sample_basis"] == "panels"
    assert model.result_["bic_sample_size"] == n_panels
    theta = model._theta_fit
    p = theta.size
    assert model.Hinv.shape == (p, p)
    assert model.stderr.shape == (p,)
    assert model.robust_se.shape == (p,)
    assert np.all(np.isfinite(model.stderr)) and np.all(model.stderr > 0)
    assert np.all(np.isfinite(model.robust_se)) and np.all(model.robust_se > 0)

    def panel_logliks(params):
        betas = model._betas(params)
        utility = np.einsum("njk,nrk->nrj", model.X, betas)
        utility = np.where(model.av[:, None, :], utility, -np.inf)
        logp = utility - logsumexp(utility, axis=2, keepdims=True)
        chosen = logp[np.arange(len(y)), :, y]
        panel_logp = np.zeros((n_panels, model.n_draws))
        np.add.at(panel_logp, panels, chosen)
        return logsumexp(panel_logp, axis=1) - np.log(model.n_draws)

    step = 1e-5 * np.maximum(1.0, np.abs(theta))
    scores = np.empty((n_panels, p))
    for column in range(p):
        delta = np.zeros(p)
        delta[column] = step[column]
        scores[:, column] = (
            panel_logliks(theta + delta) - panel_logliks(theta - delta)
        ) / (2 * step[column])
    np.testing.assert_allclose(
        model._cluster_scores(theta), scores, rtol=1e-6, atol=1e-7,
    )
    expected = model.Hinv @ (scores.T @ scores) @ model.Hinv
    expected = 0.5 * (expected + expected.T)
    np.testing.assert_allclose(
        model.robust_varcov, expected, rtol=1e-8, atol=1e-12,
    )
    np.testing.assert_allclose(
        model.robust_se, np.sqrt(np.abs(np.diag(expected))), rtol=1e-8,
    )
    _, case_scores = model._evaluate_case_scores(theta)
    case_varcov = model.Hinv @ (case_scores.T @ case_scores) @ model.Hinv
    assert not np.allclose(model.robust_varcov, case_varcov)


def test_cl_panel_clustered_sandwich_matches_manual_panel_scores():
    n_panels = 80
    data, spec, y, panels = _mxl_panel_dataset(
        19, n_panels, 3, 4, heterogeneous=True,
    )
    model = BIACDCConditionalLogit(spec).fit(
        data, y, cluster_panels=panels + 100, method="bfgs",
        options={"maxiter": 200},
    )
    assert model.converged
    assert model.result_["inference_status"] == "ok"
    assert model.result_["bic_sample_basis"] == "cases"
    assert model.result_["bic_sample_size"] == len(y)
    assert model.cluster_index is not None
    assert model.n_clusters == n_panels
    theta = model._theta_fit
    p = theta.size
    assert model.Hinv.shape == (p, p)
    assert model.stderr.shape == (p,)
    assert model.robust_se.shape == (p,)
    assert np.all(np.isfinite(model.stderr)) and np.all(model.stderr > 0)
    assert np.all(np.isfinite(model.robust_se)) and np.all(model.robust_se > 0)

    def panel_logliks(params):
        logp = model._logp(np.asarray(params, float))
        chosen = logp[np.arange(len(y)), y]
        out = np.zeros(n_panels)
        np.add.at(out, panels, chosen)
        return out

    step = 1e-5 * np.maximum(1.0, np.abs(theta))
    scores = np.empty((n_panels, p))
    for column in range(p):
        delta = np.zeros(p)
        delta[column] = step[column]
        scores[:, column] = (
            panel_logliks(theta + delta) - panel_logliks(theta - delta)
        ) / (2 * step[column])
    np.testing.assert_allclose(
        model._cluster_scores(theta), scores, rtol=1e-6, atol=1e-7,
    )
    expected = model.Hinv @ (scores.T @ scores) @ model.Hinv
    expected = 0.5 * (expected + expected.T)
    np.testing.assert_allclose(
        model.robust_varcov, expected, rtol=1e-8, atol=1e-12,
    )
    np.testing.assert_allclose(
        model.robust_se, np.sqrt(np.abs(np.diag(expected))), rtol=1e-8,
    )
    case_scores = model._case_scores(theta)
    case_varcov = model.Hinv @ (case_scores.T @ case_scores) @ model.Hinv
    assert not np.allclose(model.robust_varcov, case_varcov)


def test_mxl_non_panel_clustered_sandwich_matches_manual_panel_scores():
    n_panels = 80
    data, spec, y, panels = _mxl_panel_dataset(
        19, n_panels, 3, 4, heterogeneous=True,
    )
    mspec = BIACDCSpec(landuse=spec.landuse, random={"retail": "n"})
    model = BIACDCMixedLogit(mspec, n_draws=20, seed=11)
    model.fit(
        data, y, cluster_panels=panels + 100, method="bfgs",
        options={"maxiter": 200, "gtol": 1e-4},
    )
    assert model.converged
    assert model.result_["panel"] is False
    assert model.result_["inference_status"] == "ok"
    assert model.result_["bic_sample_basis"] == "cases"
    assert model.result_["bic_sample_size"] == len(y)
    assert model.panel_index is None
    assert model.cluster_index is not None
    assert model.n_clusters == n_panels
    theta = model._theta_fit
    p = theta.size
    assert model.robust_se.shape == (p,)
    assert np.all(np.isfinite(model.stderr)) and np.all(model.stderr > 0)
    assert np.all(np.isfinite(model.robust_se)) and np.all(model.robust_se > 0)
    _, case_scores = model._evaluate_case_scores(theta)
    scores = np.zeros((n_panels, p))
    np.add.at(scores, panels, case_scores)
    np.testing.assert_allclose(
        model._cluster_scores(theta), scores, rtol=1e-12, atol=1e-12,
    )
    expected = model.Hinv @ (scores.T @ scores) @ model.Hinv
    expected = 0.5 * (expected + expected.T)
    np.testing.assert_allclose(
        model.robust_varcov, expected, rtol=1e-8, atol=1e-12,
    )
    np.testing.assert_allclose(
        model.robust_se, np.sqrt(np.abs(np.diag(expected))), rtol=1e-8,
    )
    case_varcov = model.Hinv @ (case_scores.T @ case_scores) @ model.Hinv
    assert not np.allclose(model.robust_varcov, case_varcov)
    with pytest.raises(ValueError, match="not both"):
        BIACDCMixedLogit(mspec, n_draws=20, seed=11).fit(
            data, y, panels=panels, cluster_panels=panels,
        )


@pytest.mark.parametrize("model_family", ["bi_acdc_cl", "bi_acdc_mxl"])
def test_bi_acdc_experiment_clusters_robust_se_by_panel(
    tmp_path, monkeypatch, model_family,
):
    monkeypatch.chdir(tmp_path)
    frame, site_attributes, distances = _bi_acdc_frame(n_groups=36)
    extra = {}
    if model_family == "bi_acdc_mxl":
        extra = {
            "random_coefficients": {"ln_dist": "n"},
            "random_draws": 15,
        }
    config = ExperimentConfig(
        name=f"cluster_{model_family}", model_family=model_family,
        choice_id_column="choice_id",
        landuse_variables=("retail",), acdc_variables=("retail",),
        validation_method="grouped_holdout",
        validation_fraction=0.2, test_fraction=0.2,
        random_seed=7, output_dir="results",
        **extra,
    )
    result = Experiment(
        config, frame, site_attributes=site_attributes,
        site_distances=distances,
    ).run()
    assert result.status == "success"
    model = result.model
    assert model is not None and model.converged
    assert result.split is not None
    assert model.cluster_index is not None
    assert model.n_clusters == len(result.split.train_groups)
    if model_family == "bi_acdc_mxl":
        assert model.result_["panel"] is False
    theta = model._theta_fit
    if isinstance(model, BIACDCMixedLogit):
        _, case_scores = model._evaluate_case_scores(theta)
    else:
        case_scores = model._case_scores(theta)
    clustered = np.zeros((model.n_clusters, case_scores.shape[1]))
    np.add.at(clustered, model.cluster_index, case_scores)
    expected = model.Hinv @ (clustered.T @ clustered) @ model.Hinv
    expected = 0.5 * (expected + expected.T)
    np.testing.assert_allclose(
        model.robust_varcov, expected, rtol=1e-8, atol=1e-12,
    )
    case_varcov = model.Hinv @ (case_scores.T @ case_scores) @ model.Hinv
    assert not np.allclose(model.robust_varcov, case_varcov)


def test_mxl_boundary_lr_does_not_reject_true_zero_sd():
    data, spec, y, panels = _mxl_panel_dataset(
        23, 100, 3, 4, heterogeneous=False,
    )
    cl = BIACDCConditionalLogit(spec).fit(
        data, y, method="bfgs", options={"maxiter": 200},
    )
    mspec = BIACDCSpec(landuse=spec.landuse, random={"retail": "n"})
    model = BIACDCMixedLogit(mspec, n_draws=30, seed=13)
    model.fit(
        data, y, panels=panels, method="bfgs",
        options={"maxiter": 300, "gtol": 1e-4},
    )
    assert model.converged
    diagnostics = model.result_["variance_boundaries"]
    assert diagnostics is not None
    assert diagnostics["at_boundary"] is True
    flagged = diagnostics["coefficients"]["retail"]
    assert flagged["at_zero"] is True
    assert flagged["at_large"] is False
    assert flagged["at_boundary"] is True
    assert flagged["utility_sd"] <= diagnostics["zero_tolerance"]
    assert model.variance_diagnostics()["at_boundary"] is True
    result = model.boundary_lr_tests()
    assert result["test"] == "boundary_likelihood_ratio"
    entry = result["coefficients"]["retail"]
    assert entry["restricted_model"] == "BI-ACDC-CL"
    assert entry["restricted_converged"] is True
    assert entry["restricted_n_params"] == len(spec.coef_names)
    assert entry["restricted_loglike"] == pytest.approx(
        cl.loglik, rel=1e-6, abs=1e-5,
    )
    expected_lr = max(0.0, 2.0 * (model.loglik - entry["restricted_loglike"]))
    assert entry["lr_statistic"] == pytest.approx(expected_lr)
    assert entry["df_removed"] == 1
    assert entry["skipped"] is False
    lr = entry["lr_statistic"]
    expected_p = 0.5 * (1.0 if lr <= 0 else 0.0) + 0.5 * chi2.sf(lr, 1)
    assert entry["p_value"] == pytest.approx(expected_p)
    assert entry["p_value"] > 0.05
    with pytest.raises(RuntimeError, match="not been fitted"):
        BIACDCMixedLogit(mspec).boundary_lr_tests()


def test_mxl_boundary_lr_tests_each_random_coefficient():
    data, spec, y, panels = _mxl_panel_dataset(
        31, 120, 3, 4, heterogeneous=True,
    )
    mspec = BIACDCSpec(
        landuse=spec.landuse,
        random={"ln_dist": "n", "retail": "n"},
    )
    model = BIACDCMixedLogit(mspec, n_draws=25, seed=17)
    model.fit(
        data, y, panels=panels, method="bfgs",
        options={"maxiter": 300, "gtol": 1e-4},
    )
    assert model.converged
    result = model.boundary_lr_tests()
    assert set(result["coefficients"]) == {"ln_dist", "retail"}
    for entry in result["coefficients"].values():
        assert entry["restricted_model"] == "BI-ACDC-MXL"
        assert entry["restricted_converged"] is True
        assert entry["restricted_n_params"] == model.result_["n_params"] - 1
        assert entry["df_removed"] == 1
        assert entry["skipped"] is False
        assert entry["lr_statistic"] >= 0.0
        lr = entry["lr_statistic"]
        expected_p = (
            0.5 * (1.0 if lr <= 0 else 0.0) + 0.5 * chi2.sf(lr, 1)
        )
        assert entry["p_value"] == pytest.approx(expected_p)
        assert 0.0 < entry["p_value"] <= 1.0
    retail = result["coefficients"]["retail"]
    assert retail["p_value"] < 0.05
    restricted_spec = BIACDCSpec(
        landuse=spec.landuse, random={"ln_dist": "n"},
    )
    manual = BIACDCMixedLogit(restricted_spec, n_draws=25, seed=17)
    manual._setup_design(model.X, model.y, model.av)
    manual.panel_index = model.panel_index
    manual.n_panels = model.n_panels
    manual.eps_index = model.eps_index
    manual.eps = model.eps[:, :, [0]]
    manual._fit_prepared(
        start=warm_start_vector(model, restricted_spec),
        method="bfgs",
        options={"maxiter": 300, "gtol": 1e-4},
        compute_inference=False,
    )
    assert retail["restricted_loglike"] == pytest.approx(
        manual.loglik, abs=1e-9,
    )


def test_mxl_boundary_lr_correlated_uses_two_df_mixture():
    data, spec, y, panels = _mxl_panel_dataset(
        31, 120, 3, 4, heterogeneous=True,
    )
    mspec = BIACDCSpec(
        landuse=spec.landuse,
        random={"ln_dist": "n", "retail": "n"},
        correlated=True,
    )
    model = BIACDCMixedLogit(mspec, n_draws=20, seed=17, correlated=True)
    model.fit(
        data, y, panels=panels, method="bfgs",
        options={"maxiter": 300, "gtol": 1e-4},
    )
    assert model.converged
    result = model.boundary_lr_tests()
    assert set(result["coefficients"]) == {"ln_dist", "retail"}
    for entry in result["coefficients"].values():
        assert entry["skipped"] is False
        assert entry["df_removed"] == 2
        assert entry["restricted_n_params"] == model.result_["n_params"] - 2
        assert entry["mixture"] == "0.5*chi2_1 + 0.5*chi2_2"
        lr = entry["lr_statistic"]
        expected = 0.5 * chi2.sf(lr, 1) + 0.5 * chi2.sf(lr, 2)
        assert entry["p_value"] == pytest.approx(expected)
        assert 0.0 < entry["p_value"] <= 1.0


def test_mxl_boundary_lr_skips_non_normal_distributions():
    mspec = BIACDCSpec(
        landuse=("retail",),
        random={"retail": "ln", "ln_dist": "tn"},
    )
    model = BIACDCMixedLogit(mspec, n_draws=10, seed=3)
    model.result_ = {"loglike": -10.0, "n_params": 5}
    result = model.boundary_lr_tests()
    for name, distribution in (("retail", "ln"), ("ln_dist", "tn")):
        entry = result["coefficients"][name]
        assert entry["distribution"] == distribution
        assert entry["skipped"] is True
        assert entry["reason"] == (
            f"not nested at zero variance for {distribution}"
        )
        assert "p_value" not in entry
        assert "lr_statistic" not in entry


def test_cl_singular_information_sets_none_se_and_status(monkeypatch):
    import SearchLibrium.bi_acdc as bi_acdc_module
    from SearchLibrium.experiment import _model_diagnostics

    rng = np.random.default_rng(3)
    n, j = 40, 3
    x = rng.normal(size=(n, j))
    X = np.stack([x, x], axis=-1)
    y = rng.integers(0, j, size=n)
    av = np.ones((n, j), bool)
    spec = BIACDCSpec(landuse=("a", "b"), include_distance=False)
    model = BIACDCConditionalLogit(spec)
    monkeypatch.setattr(
        bi_acdc_module, "identification_report",
        lambda *args, **kwargs: {"identified": True},
    )
    model._setup_design(X, y, av)
    model._theta_fit = np.array([0.4, 0.4])
    model.result_ = {
        "model": spec.model_name,
        "coef": {"a": 0.4, "b": 0.4},
        "loglike": -10.0, "success": False,
        "n_params": 2, "bic": 30.0,
    }
    model._compute_inference()
    assert model.Hinv is None
    assert model.stderr is None
    assert model.robust_varcov is None
    assert model.robust_se is None
    assert model.result_["inference_status"] == "singular_information"
    assert _model_diagnostics(model)[
        "inference_status"
    ] == "singular_information"


def test_mxl_sign_constrained_spec_validation():
    for distribution in ("nln", "tn"):
        spec = BIACDCSpec(
            landuse=("retail",), random={"retail": distribution},
        )
        assert spec.model_name == "BI-ACDC-MXL"
    with pytest.raises(ValueError, match="unsupported distributions"):
        BIACDCSpec(landuse=("retail",), random={"retail": "half"})


@pytest.mark.parametrize("distribution", ["nln", "tn"])
def test_mxl_sign_constrained_draws_follow_distribution(synthetic, distribution):
    data, spec, beta, y = synthetic
    mspec = BIACDCSpec(
        landuse=spec.landuse, acdc=spec.acdc,
        interactions=spec.interactions,
        random={"ln_dist": "n", "retail": distribution},
    )
    model = BIACDCMixedLogit(mspec, n_draws=8, seed=3)
    model._setup(data, y, None, "distance")
    model.eps = model._draws(len(y))
    theta = np.r_[beta, np.log(0.3), np.log(0.2)]
    betas = model._betas(theta)
    retail_index = mspec.coef_names.index("retail")
    latent = beta[retail_index] + model.eps[:, :, 1] * 0.2
    expected = (
        -np.exp(latent) if distribution == "nln" else np.abs(latent)
    )
    np.testing.assert_allclose(
        betas[:, :, retail_index], expected, rtol=1e-12, atol=1e-12,
    )
    if distribution == "nln":
        assert np.all(betas[:, :, retail_index] < 0.0)
    else:
        assert np.all(betas[:, :, retail_index] >= 0.0)


@pytest.mark.parametrize(
    "random",
    [
        {"ln_dist": "n", "retail": "ln"},
        {"ln_dist": "nln", "retail": "tn"},
    ],
    ids=["normal-lognormal", "sign-constrained"],
)
def test_mxl_correlated_panel_gradient_matches_finite_difference(
    synthetic, random,
):
    data, spec, beta, y = synthetic
    mspec = BIACDCSpec(
        landuse=spec.landuse, acdc=spec.acdc,
        interactions=spec.interactions,
        random=random,
    )
    model = BIACDCMixedLogit(mspec, n_draws=6, correlated=True)
    model._setup(data, y, None, "distance")
    panels = np.repeat(np.arange(len(y) // 3), 3)
    model.panel_index = panels
    model.n_panels = int(panels.max()) + 1
    model.eps_index = panels
    model.eps = model._draws(model.n_panels)
    means = beta.copy()
    means[mspec.coef_names.index("retail")] = 2.0
    theta = np.r_[means, np.log(0.3), np.log(0.2), 0.1]
    step = 1e-6
    analytic = model.gradient(theta)
    finite = np.array([
        (model.loglike(theta + step * e) - model.loglike(theta - step * e))
        / (2 * step)
        for e in np.eye(len(theta))
    ])
    np.testing.assert_allclose(analytic, finite, rtol=1e-5, atol=1e-4)


def test_bi_acdc_mxl_extension_config_validation():
    with pytest.raises(ValueError, match="requires model_family bi_acdc_mxl"):
        ExperimentConfig(
            name="bad", model_family="bi_acdc_cl",
            landuse_variables=("retail",), panel_integration=True,
        )
    with pytest.raises(ValueError, match="requires model_family bi_acdc_mxl"):
        ExperimentConfig(
            name="bad", model_family="mnl", utility_variables=("x",),
            correlated_random_coefficients=True,
        )
    with pytest.raises(ValueError, match="at least two random coefficients"):
        ExperimentConfig(
            name="bad", model_family="bi_acdc_mxl",
            landuse_variables=("retail",),
            random_coefficients={"ln_dist": "n"},
            correlated_random_coefficients=True,
        )
    with pytest.raises(ValueError, match="must be boolean"):
        ExperimentConfig(
            name="bad", model_family="bi_acdc_mxl",
            landuse_variables=("retail",),
            random_coefficients={"ln_dist": "n"},
            panel_integration="yes",
        )
    with pytest.raises(ValueError, match="must be boolean"):
        ExperimentConfig(
            name="bad", model_family="bi_acdc_mxl",
            landuse_variables=("retail",),
            random_coefficients={"ln_dist": "n"},
            correlated_random_coefficients=1,
        )


def _bi_acdc_sign_frame(n_groups=60, cases_per_group=3, seed=23):
    rng = np.random.default_rng(seed)
    site_ids = np.array([10, 20, 30, 40])
    retail_values = np.array([0.0, 0.5, 1.0, 1.5])
    rows = []
    for group in range(n_groups):
        z1, z2 = rng.standard_normal(2)
        beta_dist = -np.exp(-1.0 + 0.5 * z1)
        beta_retail = abs(0.8 + 0.4 * z2)
        for case in range(cases_per_group):
            choice_id = group * cases_per_group + case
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


def test_bi_acdc_mxl_sign_constrained_runs_through_experiment(
    tmp_path, monkeypatch,
):
    monkeypatch.chdir(tmp_path)
    frame = _bi_acdc_sign_frame()
    config = ExperimentConfig(
        name="bi_mxl_sign", model_family="bi_acdc_mxl",
        choice_id_column="choice_id",
        landuse_variables=("retail",),
        random_coefficients={"ln_dist": "nln", "retail": "tn"},
        random_draws=20,
        optimizer="l-bfgs-b", optimizer_options={"maxiter": 500},
        validation_method="grouped_holdout",
        validation_fraction=0.2, test_fraction=0.2,
        random_seed=7, output_dir="results", save_model=True,
    )
    result = Experiment(config, frame).run(manifest_path="manifest.json")
    assert result.status == "success"
    assert result.model is not None
    assert set(result.model.coeff_names) == {
        "ln_dist", "retail", "sd_ln_dist", "sd_retail",
    }
    assert result.model.result_["coef"]["sd_ln_dist"] > 0.0
    assert result.model.result_["coef"]["sd_retail"] > 0.0
    assert np.isfinite(result.validation_loglik)
    assert np.isfinite(result.validation_log_loss)
    artifact = json.loads(
        (tmp_path / "results" / "bi_mxl_sign_run_artifact.json").read_text(
            encoding="utf-8",
        )
    )
    assert artifact["status"] == "success"
    assert set(artifact["holdout"]["coefficients"]) == set(
        result.model.coeff_names
    )


def test_bi_acdc_mxl_panel_correlated_runs_through_experiment(
    tmp_path, monkeypatch,
):
    monkeypatch.chdir(tmp_path)
    frame, _sites, _distances = _bi_acdc_frame(n_groups=36)
    config = ExperimentConfig(
        name="bi_mxl_panel", model_family="bi_acdc_mxl",
        choice_id_column="choice_id",
        landuse_variables=("retail",),
        random_coefficients={"ln_dist": "n", "retail": "n"},
        correlated_random_coefficients=True,
        panel_integration=True,
        random_draws=20,
        optimizer="bfgs", optimizer_options={"maxiter": 200},
        validation_method="grouped_holdout",
        validation_fraction=0.2, test_fraction=0.2,
        random_seed=7, output_dir="results", save_model=True,
    )
    payload = config.to_dict()
    assert payload["correlated_random_coefficients"] is True
    assert payload["panel_integration"] is True
    path = tmp_path / "config.json"
    config.to_json(path)
    assert ExperimentConfig.from_json(path) == config
    result = Experiment(config, frame).run(manifest_path="manifest.json")
    assert result.status == "success"
    assert result.model is not None
    assert result.model.result_["panel"] is True
    assert result.model.result_["correlated"] is True
    assert "chol_retail_ln_dist" in result.model.coeff_names
    assert np.isfinite(result.validation_loglik)
    assert np.isfinite(result.validation_log_loss)
    manifest = json.loads(
        (tmp_path / "manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["config"]["correlated_random_coefficients"] is True
    assert manifest["config"]["panel_integration"] is True
    artifact_path = tmp_path / manifest["artifacts"]["run"]
    artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
    assert artifact["status"] == "success"
    assert set(artifact["holdout"]["coefficients"]) == set(
        result.model.coeff_names
    )
    assert "chol_retail_ln_dist" in artifact["holdout"]["coefficients"]


def test_mxl_non_converged_fit_skips_variance_diagnostics(monkeypatch, synthetic):
    import SearchLibrium.bi_acdc as bi_acdc_module
    from SearchLibrium.experiment import _model_diagnostics

    data, _spec, _beta, y = synthetic
    subset = {name: values[:300] for name, values in data.items()}
    spec = BIACDCSpec(landuse=("retail",), random={"ln_dist": "n"})
    real_minimize = bi_acdc_module.minimize

    def nonconverging_minimize(*args, **kwargs):
        result = real_minimize(*args, **kwargs)
        result.success = False
        return result

    calls = []
    original = BIACDCMixedLogit.variance_diagnostics

    def spy(self, *args, **kwargs):
        calls.append(self)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(bi_acdc_module, "minimize", nonconverging_minimize)
    monkeypatch.setattr(BIACDCMixedLogit, "variance_diagnostics", spy)
    model = BIACDCMixedLogit(spec, n_draws=20, seed=11)
    model.fit(subset, y[:300], method="bfgs", options={"maxiter": 5})
    assert model.converged is False
    assert calls == []
    assert model.result_["variance_boundaries"] is None
    diagnostics = _model_diagnostics(model)
    assert diagnostics["converged"] is False
    assert diagnostics["variance_boundaries"] is None


def test_boundary_flag_helpers_skip_non_converged_models(synthetic):
    from SearchLibrium.experiment import (
        _model_boundary_flag, _models_boundary_flag,
    )

    data, _spec, _beta, y = synthetic
    mspec = BIACDCSpec(landuse=("retail",), random={"ln_dist": "n"})

    def fitted(sd, success=True):
        model = BIACDCMixedLogit(mspec, n_draws=10, seed=3)
        model._setup(data, y, None, "distance")
        model.result_ = {
            "coef": {
                **{name: 0.0 for name in mspec.coef_names},
                "sd_ln_dist": sd,
            },
            "success": success,
            "loglike": -100.0,
            "n_params": len(mspec.coef_names) + 1,
            "bic": 250.0,
        }
        return model

    boundary = fitted(1e-6)
    healthy = fitted(0.5)
    failed = fitted(1e-6, success=False)
    assert boundary.variance_diagnostics()["at_boundary"] is True
    assert healthy.variance_diagnostics()["at_boundary"] is False
    assert _model_boundary_flag(boundary) is True
    assert _model_boundary_flag(healthy) is False
    assert _model_boundary_flag(failed) is None
    assert _models_boundary_flag([healthy, boundary]) is True
    assert _models_boundary_flag([healthy, healthy]) is False
    assert _models_boundary_flag([healthy, failed]) is None


def test_search_marks_boundary_mxl_not_best_and_records_history(
    tmp_path, monkeypatch,
):
    monkeypatch.chdir(tmp_path)
    frame, site_attributes, distances = _bi_acdc_frame(n_groups=36)

    def boundary_diagnostics(self, *args, **kwargs):
        return {"at_boundary": True, "coefficients": {}, "covariance": {}}

    monkeypatch.setattr(
        BIACDCMixedLogit, "variance_diagnostics", boundary_diagnostics,
    )
    shared = dict(
        choice_id_column="choice_id",
        landuse_variables=("retail",),
        acdc_variables=("retail",),
        optimizer="bfgs",
        validation_method="grouped_holdout",
        validation_fraction=0.2, test_fraction=0.2,
        random_seed=7, output_dir="results",
        selection_objective="validation_loglikelihood",
    )
    mxl = ExperimentConfig(
        name="mxl", model_family="bi_acdc_mxl",
        random_coefficients={"ln_dist": "n"}, random_draws=20,
        **shared,
    )
    cl = ExperimentConfig(name="cl", model_family="bi_acdc_cl", **shared)
    search = Experiment(
        cl, frame, site_attributes=site_attributes,
        site_distances=distances,
    ).search_candidates([mxl, cl])
    by_name = {candidate.name: candidate for candidate in search.candidates}
    boundary = by_name["mxl"]
    assert boundary.status == "boundary"
    assert boundary.selection_score is None
    assert boundary.result is not None
    assert boundary.result.status == "success"
    assert boundary.result.selection_score is not None
    assert boundary.result.model.result_["variance_boundaries"][
        "at_boundary"
    ] is True
    assert "variance boundary" in boundary.error
    assert search.status == "success"
    assert search.best is not None and search.best.name == "cl"
    assert by_name["cl"].status == "success"
    history = json.loads(
        (tmp_path / "results" / "cl_search_history.json").read_text(
            encoding="utf-8",
        )
    )
    assert history["best"]["name"] == "cl"
    entries = {entry["name"]: entry for entry in history["candidates"]}
    assert entries["mxl"]["status"] == "boundary"
    assert entries["mxl"]["selection_score"] is None
    assert entries["mxl"]["converged"] is True
    assert entries["mxl"]["variance_boundary"] is True
    assert entries["cl"]["status"] == "success"
    assert entries["cl"]["variance_boundary"] is None


def test_search_bic_rejects_mixed_panel_integration_before_fit(monkeypatch):
    frame, site_attributes, distances = _bi_acdc_frame(n_groups=24)
    shared = dict(
        model_family="bi_acdc_mxl",
        choice_id_column="choice_id",
        landuse_variables=("retail",),
        acdc_variables=("retail",),
        random_coefficients={"ln_dist": "n"},
        random_draws=10,
        optimizer="bfgs",
        validation_method="grouped_holdout",
        validation_fraction=0.2, test_fraction=0.2,
        random_seed=7, output_dir="results",
        selection_objective="bic",
    )
    panel = ExperimentConfig(
        name="panel", panel_integration=True, **shared,
    )
    cross = ExperimentConfig(
        name="cross", panel_integration=False, **shared,
    )
    calls = []

    def fail_fit(self, *args, **kwargs):
        calls.append(self)

    monkeypatch.setattr(BIACDCMixedLogit, "fit", fail_fit)
    with pytest.raises(ValueError, match="panel_integration"):
        Experiment(
            panel, frame, site_attributes=site_attributes,
            site_distances=distances,
        ).search_candidates([panel, cross])
    assert calls == []


def test_search_validation_loglikelihood_allows_mixed_panel_integration(
    tmp_path, monkeypatch,
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        BIACDCMixedLogit, "variance_diagnostics",
        lambda self, *args, **kwargs: {
            "at_boundary": False, "coefficients": {}, "covariance": {},
        },
    )
    frame, site_attributes, distances = _bi_acdc_frame(n_groups=36)
    shared = dict(
        model_family="bi_acdc_mxl",
        choice_id_column="choice_id",
        landuse_variables=("retail",),
        acdc_variables=("retail",),
        random_coefficients={"ln_dist": "n"},
        random_draws=10,
        optimizer="bfgs",
        optimizer_options={"maxiter": 200},
        validation_method="grouped_holdout",
        validation_fraction=0.2, test_fraction=0.2,
        random_seed=7, output_dir="results",
        selection_objective="validation_loglikelihood",
    )
    panel = ExperimentConfig(name="panel", panel_integration=True, **shared)
    cross = ExperimentConfig(name="cross", panel_integration=False, **shared)
    search = Experiment(
        panel, frame, site_attributes=site_attributes,
        site_distances=distances,
    ).search_candidates([panel, cross])
    assert search.status == "success"
    by_name = {candidate.name: candidate for candidate in search.candidates}
    assert by_name["panel"].status == "success"
    assert by_name["cross"].status == "success"
    assert by_name["panel"].result.model.result_["panel"] is True
    assert by_name["cross"].result.model.result_["panel"] is False


def test_search_history_records_bic_sample_basis(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        BIACDCMixedLogit, "variance_diagnostics",
        lambda self, *args, **kwargs: {
            "at_boundary": False, "coefficients": {}, "covariance": {},
        },
    )
    frame, site_attributes, distances = _bi_acdc_frame(n_groups=36)
    cl_config = ExperimentConfig(
        name="cl_bic", model_family="bi_acdc_cl",
        choice_id_column="choice_id",
        landuse_variables=("retail",), acdc_variables=("retail",),
        optimizer="bfgs",
        validation_method="grouped_holdout",
        validation_fraction=0.2, test_fraction=0.2,
        random_seed=7, output_dir="results",
        selection_objective="bic",
    )
    cl_search = Experiment(
        cl_config, frame, site_attributes=site_attributes,
        site_distances=distances,
    ).search_candidates([cl_config])
    assert cl_search.status == "success"
    cl_model = cl_search.best.result.model
    assert cl_model.result_["bic_sample_basis"] == "cases"
    assert cl_model.result_["bic_sample_size"] > 0
    cl_history = json.loads(
        (tmp_path / "results" / "cl_bic_search_history.json").read_text(
            encoding="utf-8",
        )
    )
    cl_entry = cl_history["candidates"][0]
    assert cl_entry["bic_sample_basis"] == "cases"
    assert cl_entry["bic_sample_size"] == cl_model.result_["bic_sample_size"]

    mxl_config = ExperimentConfig(
        name="panel_bic", model_family="bi_acdc_mxl",
        choice_id_column="choice_id",
        landuse_variables=("retail",),
        random_coefficients={"ln_dist": "n"},
        random_draws=10,
        panel_integration=True,
        optimizer="bfgs", optimizer_options={"maxiter": 200},
        validation_method="grouped_holdout",
        validation_fraction=0.2, test_fraction=0.2,
        random_seed=7, output_dir="results",
        selection_objective="bic",
    )
    mxl_search = Experiment(
        mxl_config, frame, site_attributes=site_attributes,
        site_distances=distances,
    ).search_candidates([mxl_config])
    assert mxl_search.status == "success"
    mxl_model = mxl_search.best.result.model
    assert mxl_model.result_["bic_sample_basis"] == "panels"
    assert mxl_model.result_["bic_sample_size"] == mxl_model.result_["n_panels"]
    mxl_history = json.loads(
        (tmp_path / "results" / "panel_bic_search_history.json").read_text(
            encoding="utf-8",
        )
    )
    mxl_entry = mxl_history["candidates"][0]
    assert mxl_entry["bic_sample_basis"] == "panels"
    assert mxl_entry["bic_sample_size"] == mxl_model.result_[
        "bic_sample_size"
    ]
