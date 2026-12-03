"""Antithetic draw banks must have exactly ``n_draws`` columns, odd or even.

The antithetic path generates ``ceil(n_draws / 2)`` draws and appends their
mirrors ``1 - u``.  It used to append the mirror of the *full* bank and then
rely on truncation, which for an odd ``n_draws`` returned ``2 * (n_draws // 2)``
columns -- one short.  Nothing failed at generation time: the estimator only
noticed when the per-person draws were written back in
``MixedLogit.compute_fitted_params``, as

    could not broadcast input array from shape (40,) into shape (41,)

These tests pin the shape and the mirroring at the raw uniform stage, before
any distribution transform, for both the Sobol and the traditional Halton
generator, so that off-by-one cannot come back.
"""
import numpy as np
import pytest

from SearchLibrium.Halton import Halton


@pytest.mark.parametrize("use_sobol", [True, False], ids=["sobol", "halton"])
@pytest.mark.parametrize("n_draws", [1, 3, 41])
def test_antithetic_odd_draws_keep_exact_column_count(use_sobol, n_draws):
    sample_size, n_vars = 7, 3
    bank = Halton(use_sobol=use_sobol, antithetic=True, seed=1234).generate_draws(
        sample_size, n_draws, n_vars
    )

    assert bank.shape == (sample_size, n_vars, n_draws), (
        f"expected {n_draws} draw columns, got {bank.shape[2]}"
    )
    assert np.all(bank > 0.0) and np.all(bank < 1.0), "raw stage must be uniform"


@pytest.mark.parametrize("use_sobol", [True, False], ids=["sobol", "halton"])
@pytest.mark.parametrize("n_draws", [1, 3, 41])
def test_antithetic_pairs_are_mirrored(use_sobol, n_draws):
    sample_size, n_vars = 7, 3
    bank = Halton(use_sobol=use_sobol, antithetic=True, seed=1234).generate_draws(
        sample_size, n_draws, n_vars
    )

    half = (n_draws + 1) // 2
    # Column j is mirrored in column j + half; the middle column of an odd bank
    # has no partner because its mirror is the one truncated away.
    for j in range(n_draws // 2):
        np.testing.assert_allclose(
            bank[:, :, j] + bank[:, :, j + half], 1.0, rtol=0.0, atol=1e-12
        )
    if n_draws % 2:
        assert half == n_draws // 2 + 1
        assert n_draws - half == n_draws // 2, "the odd middle column is unpaired"


@pytest.mark.parametrize("use_sobol", [True, False], ids=["sobol", "halton"])
def test_antithetic_even_draws_are_unchanged(use_sobol):
    sample_size, n_vars, n_draws = 5, 2, 8
    bank = Halton(use_sobol=use_sobol, antithetic=True, seed=1234).generate_draws(
        sample_size, n_draws, n_vars
    )

    assert bank.shape == (sample_size, n_vars, n_draws), (
        f"expected {n_draws} draw columns, got {bank.shape[2]}"
    )
    half = n_draws // 2
    np.testing.assert_allclose(
        bank[:, :, :half] + bank[:, :, half:], 1.0, rtol=0.0, atol=1e-12
    )
