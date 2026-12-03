"""Box-Cox lambda=0 branch must be the limit of the lambda!=0 branch."""
import numpy as np

from SearchLibrium.boxcox_functions import transform, transform_derivative


def test_lambda_zero_is_log_not_log1p():
    x = np.array([0.1, 1.0, 5.0])
    assert np.allclose(transform(x, 0.0), np.log(x))
    assert np.allclose(transform_derivative(x, 0.0), 0.5 * np.log(x) ** 2)


def test_transform_is_continuous_through_lambda_zero():
    x = np.array([0.1, 1.0, 5.0])
    near_zero = transform(x, 1e-7)
    assert np.allclose(near_zero, np.log(x), rtol=1e-5, atol=1e-5)
