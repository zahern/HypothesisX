"""Test adapters from canonical arrays and ACDC2 features to SearchLibrium."""
from __future__ import annotations

import numpy as np

from SearchLibrium.multinomial_logit import MultinomialLogit
from SearchLibrium.spatial.acdc import expanded_acdc2, map_acdc2_to_alternatives, select_acdc2_attributes


class MNLAdapter:
    """Thin, unpenalised MNL adapter used by numerical validation tests."""

    def __init__(self, backend="numpy"):
        if backend not in {"numpy", "jax"}:
            raise ValueError("backend must be 'numpy' or 'jax'")
        self.backend = backend
        self.model = None
        self.varnames = None
        self.acdc2_features = None

    @staticmethod
    def _canonical_to_long(X, choice, availability=None):
        X = np.asarray(X, dtype=np.float64)
        choice = np.asarray(choice, dtype=np.int64)
        if X.ndim != 3:
            raise ValueError("X must have shape (N, J, K)")
        n, j, k = X.shape
        if choice.shape != (n,) or np.any(choice < 0) or np.any(choice >= j):
            raise ValueError("choice must contain one valid alternative index per case")
        y = np.zeros((n, j), dtype=np.float64)
        y[np.arange(n), choice] = 1.0
        avail = None
        if availability is not None:
            availability = np.asarray(availability, dtype=bool)
            if availability.shape != (n, j):
                raise ValueError("availability must have shape (N, J)")
            no_available = ~availability.any(axis=1)
            if np.any(no_available):
                rows = np.flatnonzero(no_available).tolist()
                raise ValueError(
                    "each observation must have at least one available "
                    f"alternative; invalid observations: {rows}"
                )
            unavailable_choice = ~availability[np.arange(n), choice]
            if np.any(unavailable_choice):
                rows = np.flatnonzero(unavailable_choice).tolist()
                raise ValueError(
                    "chosen alternative is unavailable for observations "
                    f"{rows}"
                )
            avail = availability.astype(float).reshape(-1)
        return (
            X.reshape(n * j, k),
            y.reshape(-1),
            np.tile(np.arange(j), n),
            np.repeat(np.arange(n), j),
            avail,
        )

    def setup(self, X, choice, availability=None, varnames=None, return_hess=True):
        X_long, y, alts, ids, avail = self._canonical_to_long(X, choice, availability)
        names = list(varnames) if varnames is not None else [f"x{i + 1}" for i in range(X.shape[2])]
        if len(names) != X.shape[2]:
            raise ValueError("varnames must match the final dimension of X")
        model = MultinomialLogit(_jax=self.backend == "jax")
        model.setup(
            X=X_long, y=y, varnames=names, alts=alts, isvars=[], transvars=[],
            ids=ids, avail=avail, fit_intercept=False, return_grad=True,
            return_hess=return_hess, method="bfgs", scipy_optimisation=True,
            l1_penalty=0.0, l2_penalty=0.0, ftol=1e-10, gtol=1e-8,
            maxiter=2000,
        )
        self.model = model
        self.varnames = tuple(names)
        self.acdc2_features = None
        return model

    def setup_with_acdc2(self, X, choice, alternative_ids, site_attributes,
                         distances, *, site_ids=None, attribute_names=None,
                         exclude_attributes=(), availability=None,
                         base_varnames=None, substitute_threshold=0.0,
                         distance_power=1.0, return_hess=True):
        """Append paper-consistent ACDC2 columns and configure the MNL model."""
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 3:
            raise ValueError("X must have shape (N, J, K_base)")
        n, j, k_base = X.shape
        alt_ids = np.asarray(alternative_ids)
        if alt_ids.shape == (n, j):
            alt_long = alt_ids.reshape(-1)
        elif alt_ids.shape == (n * j,):
            alt_long = alt_ids
        else:
            raise ValueError("alternative_ids must have shape (N, J) or (N*J,)")
        attrs = np.asarray(site_attributes, dtype=np.float64)
        if attribute_names is None:
            attribute_names = tuple(f"g{i + 1}" for i in range(attrs.shape[1]))
        selected, selected_names = select_acdc2_attributes(
            attrs, attribute_names, exclude=exclude_attributes
        )
        features = expanded_acdc2(
            selected, distances, attribute_names=selected_names, site_ids=site_ids,
            substitute_threshold=substitute_threshold, distance_power=distance_power,
        )
        acdc_long, acdc_names = map_acdc2_to_alternatives(features, alt_long)
        acdc = acdc_long.reshape(n, j, len(acdc_names))
        X_augmented = np.concatenate((X, acdc), axis=2)
        if base_varnames is None:
            base_varnames = [f"x{i + 1}" for i in range(k_base)]
        if len(base_varnames) != k_base:
            raise ValueError("base_varnames must match the base feature dimension")
        model = self.setup(
            X_augmented, choice, availability=availability,
            varnames=list(base_varnames) + list(acdc_names),
            return_hess=return_hess,
        )
        self.acdc2_features = features
        return model, X_augmented, self.varnames

    def _require_model(self):
        if self.model is None:
            raise RuntimeError("setup() or setup_with_acdc2() must be called first")
        return self.model

    def probabilities(self, beta):
        m = self._require_model()
        return np.asarray(m.compute_probabilities(np.asarray(beta, dtype=float), m.X, m.avail))

    def objective(self, beta):
        m = self._require_model()
        return float(m.get_loglik_and_gradient(np.asarray(beta, dtype=float), m.X, m.y, m.weights, m.avail)[0])

    def loglike(self, beta):
        return -self.objective(beta)

    def gradient(self, beta):
        m = self._require_model()
        return np.asarray(m.get_loglik_and_gradient(np.asarray(beta, dtype=float), m.X, m.y, m.weights, m.avail)[1])

    def fit(self, beta0=None):
        m = self._require_model()
        if beta0 is not None:
            m.betas = np.asarray(beta0, dtype=float)
        m.fit()
        return m
