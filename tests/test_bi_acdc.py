import numpy as np
import pytest

from SearchLibrium.bi_acdc import (
    BIACDCConditionalLogit, BIACDCMixedLogit, BIACDCSearchSpace, BIACDCSpec,
    build_design, identification_report,
)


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
