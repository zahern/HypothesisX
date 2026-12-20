import numpy as np
from scipy.stats import norm

from SearchLibrium import ZeroInflatedOrderedProbit


def test_structural_zero_mixture_matches_the_hand_formula():
    """Observed probabilities equal (1-p) on zero plus p times the ordered probit vector.

    Computed directly with ``scipy.stats.norm`` from the documented parameter
    layout, independently of ``_probabilities_from_params``. The 1e-12
    tolerance leaves room for the model's clipping only.
    """
    X = np.array([[-1.0], [0.0], [1.0]])
    y = np.array([0, 1, 2])
    model = ZeroInflatedOrderedProbit(_jax=False)
    model.setup(X, y, n_categories=3)
    params = np.array([0.4, 0.6, -0.3, 0.2, 0.8, -0.1])
    model.params = params
    model.coeff_est = params.copy()

    design = np.column_stack([np.ones(len(X)), X[:, 0]])
    participation = norm.cdf(design @ params[:2])
    activity = design @ params[2:4]
    thresholds = np.cumsum([params[4], np.exp(params[5])])
    ordered = np.column_stack([
        norm.cdf(thresholds[0] - activity),
        norm.cdf(thresholds[1] - activity) - norm.cdf(thresholds[0] - activity),
        1.0 - norm.cdf(thresholds[1] - activity),
    ])
    expected = ordered * participation[:, None]
    expected[:, 0] += 1.0 - participation
    expected /= expected.sum(axis=1, keepdims=True)

    probabilities = model.predict_proba()
    assert np.all(np.isfinite(probabilities))
    assert np.all(probabilities >= 0.0)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-12)
    np.testing.assert_allclose(probabilities, expected, rtol=0, atol=1e-12)


def test_fit_recovers_finite_ordered_model():
    rng = np.random.default_rng(21)
    X = rng.normal(size=(300, 2))
    seed_model = ZeroInflatedOrderedProbit(_jax=False)
    seed_model.setup(X, np.zeros(len(X), dtype=int), n_categories=4)
    true_params = np.array([
        0.25, 0.7, -0.35,
        -0.15, 0.4, 0.2,
        0.5, -0.25, -0.1,
    ])
    probabilities, _, _, _ = seed_model._probabilities_from_params(
        true_params,
        seed_model._participation_design,
        seed_model._activity_design,
    )
    y = np.array([rng.choice(4, p=row) for row in probabilities])

    model = ZeroInflatedOrderedProbit(_jax=False)
    model.setup(X, y, n_categories=4)
    result = model.fit(maxiter=250)
    predicted = model.predict_proba()

    assert result.success
    assert np.isfinite(model.loglik)
    assert np.all(np.diff(model.thresholds_) > 0.0)
    assert np.all(np.isfinite(predicted))
    assert np.all(predicted >= 0.0)
    np.testing.assert_allclose(predicted.sum(axis=1), 1.0, atol=1e-12)
    assert model.predict_expected_frequency().shape == (len(X),)