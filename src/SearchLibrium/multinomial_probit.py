import os
from collections import OrderedDict
from math import sqrt

from scipy.special import ndtr as scipy_ndtr

try:
    from jax.scipy.special import ndtr as jax_ndtr
except ImportError:
    jax_ndtr = None

try:
    from multinomial_logit import *
except ImportError:
    from .multinomial_logit import *


SQRT_2 = sqrt(2.0)
INV_SQRT_2PI = 1.0 / sqrt(2.0 * np.pi)

# Per-shape JIT cache for the probit likelihood, separate from the parent's so
# probit fits do not evict the MNL kernels (and vice versa).  Compiled
# callables capture no model instance: every array the kernel needs is passed
# as an argument.
_JAX_PROBIT_CACHE_MAXSIZE = max(
    0, int(os.environ.get("SEARCHLIBRIUM_PROBIT_JIT_CACHE_MAXSIZE", "4")))
_jax_probit_cache = OrderedDict()


def _cached_jit(key, factory):
    """Return a compiled callable for *key*, compiling at most once per key."""
    if _JAX_PROBIT_CACHE_MAXSIZE <= 0:
        return None
    compiled = _jax_probit_cache.get(key)
    if compiled is not None:
        _jax_probit_cache.move_to_end(key)
        return compiled
    compiled = factory()
    _jax_probit_cache[key] = compiled
    _jax_probit_cache.move_to_end(key)
    while len(_jax_probit_cache) > _JAX_PROBIT_CACHE_MAXSIZE:
        _jax_probit_cache.popitem(last=False)
    return compiled


class MultinomialProbit(MultinomialLogit):
    """
    Fast multinomial probit approximation using pairwise normal differences.

    This keeps the parent model's coefficient structure but replaces the MNL
    softmax with a probit-style probability construction based on normal CDFs.
    """

    # Recovery and derivative tests live in tests/test_numerical_validation.py.
    __status__ = "STABLE"

    def __init__(self, _jax=None):
        super(MultinomialProbit, self).__init__(_jax)
        self.descr = "Multinomial Probit (pairwise normal approximation)"
        # Set before any fit so a caller that reads the report early sees
        # "asked for nothing yet" instead of an AttributeError.
        self.covariance_status = 'not_requested'
        self.covariance_message = ''

    def _ndtr(self, x):
        if self._jax and jax_ndtr is not None:
            return jax_ndtr(x)
        return scipy_ndtr(np.asarray(x))

    def _build_utilities(self, betas, X):
        xp = self.backend
        utilities = xp.zeros((X.shape[0], X.shape[1]), dtype=X.dtype)

        if self.Kf > 0:
            Xf = X[:, :, self.fxidx]
            utilities = utilities + xp.dot(Xf, betas[:self.Kf])

        Xtrans_lmda = None
        der_Xtrans_lmda = None
        if self.Kftrans > 0:
            X_trans = X[:, :, self.fxtransidx]
            kmax = self.Kf + self.Kftrans
            B_transvars = betas[self.Kf:kmax]
            lambdas = betas[kmax:]
            Xtrans_lmda = self.trans_func(X_trans, lambdas)
            utilities = utilities + xp.dot(Xtrans_lmda, B_transvars)
            if self.return_grad:
                der_Xtrans_lmda = self.transform_deriv(X_trans, lambdas)

        return utilities, Xtrans_lmda, der_Xtrans_lmda

    def _pairwise_terms(self, utilities, avail):
        xp = self.backend
        utilities = xp.asarray(utilities)
        diffs = (utilities[:, :, None] - utilities[:, None, :]) / SQRT_2

        cdf = xp.asarray(self._ndtr(diffs))
        cdf = xp.maximum(cdf, xp.asarray(min_val, dtype=utilities.dtype))

        eye_mask = ~xp.eye(self.J, dtype=bool)[None, :, :]
        if avail is not None:
            avail_mask = xp.asarray(avail) > 0
            competitor_mask = eye_mask & avail_mask[:, None, :]
        else:
            avail_mask = None
            competitor_mask = eye_mask

        log_cdf = xp.where(competitor_mask, xp.log(cdf), 0.0)
        log_raw = xp.sum(log_cdf, axis=2)
        raw = xp.exp(log_raw)

        if avail_mask is not None:
            raw = xp.where(avail_mask, raw, 0.0)

        row_sums = xp.sum(raw, axis=1, keepdims=True)
        row_sums = xp.maximum(row_sums, xp.asarray(min_val, dtype=utilities.dtype))
        probabilities = raw / row_sums

        return probabilities, diffs, cdf, competitor_mask, row_sums

    def compute_probabilities(self, betas, X, avail, return_logsum=False):
        utilities, _, _ = self._build_utilities(betas, X)
        probabilities, _, _, _, row_sums = self._pairwise_terms(utilities, avail)

        if return_logsum:
            logsums = np.log(np.maximum(np.asarray(row_sums).reshape(-1), min_val))
            return probabilities, logsums
        return probabilities

    @staticmethod
    def _jax_probit_negloglik(betas, X, y, avail, weights, fidx, tidx,
                              Kf, Kftrans):
        """Negative pairwise-probit log-likelihood in ``jax.numpy``.

        Mirrors ``_build_utilities``/``_pairwise_terms`` and the likelihood
        term of ``get_loglik_and_gradient`` operation for operation, so
        ``jax.value_and_grad`` differentiates the same objective the NumPy
        path evaluates.  Penalties stay with the caller because they depend
        only on the coefficients, not on the data.
        """
        import jax.numpy as jnp
        from jax.scipy.special import ndtr as jax_ndtr_

        N, J, _ = X.shape
        utilities = jnp.zeros((N, J), dtype=X.dtype)

        if Kf > 0:
            utilities = utilities + jnp.take(X, fidx, axis=2) @ betas[:Kf]

        if Kftrans > 0:
            X_trans = jnp.maximum(jnp.take(X, tidx, axis=2), min_val)
            B_trans = betas[Kf:Kf + Kftrans]
            lambdas = jnp.clip(betas[Kf + Kftrans:], -5.0, 5.0)
            log_x = jnp.log(X_trans)
            safe = jnp.where(lambdas == 0, 1.0, lambdas)
            x_bc = jnp.where(lambdas == 0, log_x,
                             jnp.expm1(safe * log_x) / safe)
            utilities = utilities + x_bc @ B_trans

        diffs = (utilities[:, :, None] - utilities[:, None, :]) / SQRT_2
        cdf = jnp.maximum(jax_ndtr_(diffs), min_val)

        eye_mask = ~jnp.eye(J, dtype=bool)
        if avail is not None:
            mask = eye_mask[None, :, :] & (avail > 0)[:, None, :]
        else:
            mask = jnp.broadcast_to(eye_mask, (N, J, J))

        raw = jnp.exp(jnp.sum(jnp.where(mask, jnp.log(cdf), 0.0), axis=2))
        if avail is not None:
            raw = jnp.where(avail > 0, raw, 0.0)

        row_sums = jnp.maximum(jnp.sum(raw, axis=1, keepdims=True), min_val)
        p = raw / row_sums

        lik = jnp.maximum(jnp.sum(y * p, axis=1), min_val)
        loglik = jnp.log(lik)
        if weights is not None:
            loglik = loglik * weights[:, 0]
        return -jnp.sum(loglik)

    def _make_scipy_objective(self, X, y, weights, avail):
        """Penalised ``(value, gradient)`` callable over the coefficients.

        Uses the jitted JAX kernel when ``self._jax`` is set and JAX imports,
        because the NumPy path is ~5x slower once a problem is large enough
        for the per-fit compile to be amortised.  The NumPy likelihood remains
        the reference implementation and the fallback, and it is what
        ``optimize`` calls at the optimum to build the BHHH covariance.
        """
        if self._jax:
            try:
                import jax
                import jax.numpy as jnp

                jax.config.update("jax_enable_x64", True)
                X_jax = jnp.asarray(np.asarray(X, dtype=np.float64))
                y_jax = jnp.asarray(np.asarray(y, dtype=np.float64))
                avail_jax = (jnp.asarray(np.asarray(avail, dtype=np.float64))
                             if avail is not None else None)
                weights_jax = (
                    jnp.asarray(np.asarray(weights, dtype=np.float64))
                    if weights is not None else None)

                fidx = np.flatnonzero(self.fxidx)
                tidx = np.flatnonzero(self.fxtransidx)
                fidx_jax = jnp.asarray(fidx, dtype=jnp.int32)
                tidx_jax = jnp.asarray(tidx, dtype=jnp.int32)
                Kf, Kftrans = int(self.Kf), int(self.Kftrans)

                key = (X_jax.shape, tuple(fidx), tuple(tidx), Kf, Kftrans,
                       avail is not None, weights is not None)

                def _kernel(beta, X_ar, y_ar, avail_ar, weights_ar, fidx_ar,
                            tidx_ar):
                    # Kf/Kftrans are Python ints closed over here, so JAX sees
                    # them as static and the kernel can branch on them.
                    return MultinomialProbit._jax_probit_negloglik(
                        beta, X_ar, y_ar, avail_ar, weights_ar, fidx_ar,
                        tidx_ar, Kf, Kftrans)

                compiled = _cached_jit(
                    key,
                    lambda: jax.jit(jax.value_and_grad(_kernel, argnums=0)))

                def _jax_objective(beta):
                    beta = np.asarray(beta, dtype=np.float64)
                    value, grad = compiled(
                        jnp.asarray(beta), X_jax, y_jax, avail_jax,
                        weights_jax, fidx_jax, tidx_jax)
                    # Same penalty terms the NumPy likelihood applies, so both
                    # objectives are identical (and give identical estimates).
                    l1 = self.l1_penalty * np.sum(np.abs(beta))
                    l1_grad = self.l1_penalty * np.sign(beta)
                    l2 = 0.5 * self.l2_penalty * np.dot(beta, beta)
                    return (float(value) + l1 + l2,
                            np.asarray(grad, dtype=float) + l1_grad
                            + self.l2_penalty * beta)

                return _jax_objective
            except Exception as exc:  # pragma: no cover - environment dependent
                print(f"[probit] JAX objective unavailable, using NumPy: {exc}")

        def _numpy_objective(beta):
            value, grad = self.get_loglik_and_gradient(
                np.asarray(beta, dtype=float), X, y, weights, avail)[:2]
            return float(value), np.asarray(grad, dtype=float)

        return _numpy_objective

    def optimize(self, betas, X, y, weights=None, avail=None):
        """Minimise the pairwise-probit likelihood, not the MNL softmax.

        ``MultinomialLogit.optimize`` hardcodes ``_jax_mnl_negloglik``, so the
        inherited fit path estimated a logit on probit-generated data and the
        coefficients came out scaled by pi/sqrt(3).  This override gives the
        optimiser this model's own penalised log-likelihood and gradient while
        keeping the parent's post-fit contract (``x``, ``fun``, ``hess_inv``,
        ``covariance_status``) that ``post_process`` reads.

        The information matrix is the score outer product (BHHH) evaluated at
        the optimum, which ``get_loglik_and_gradient`` builds from the
        per-observation scores before the penalty terms, so covariance
        estimation excludes L1/L2 penalties exactly as the parent model does.

        The objective handed to SciPy is the jitted JAX kernel when JAX is
        available (``_make_scipy_objective``); it differentiates the same
        likelihood the NumPy path evaluates, so the estimates are unchanged.
        """
        from scipy.optimize import minimize as sp_min

        _objective = self._make_scipy_objective(X, y, weights, avail)

        options = {'maxiter': self.maxiter, 'disp': False}
        if str(self.method).lower() in ('bfgs', 'l-bfgs-b'):
            options['gtol'] = self.gtol
        result = sp_min(_objective, np.asarray(betas, dtype=float), jac=True,
                        method=self.method, tol=self.ftol, options=options)

        # One evaluation at the returned point, so ``Hinv``/``gtol_res``
        # describe the estimate and not the optimiser's last trial step.
        return self._record_scipy_covariance(result, X, y, weights, avail)

    def _record_scipy_covariance(self, result, X, y, weights, avail):
        """Report the BHHH covariance on any SciPy optimiser result.

        ``fit``'s contract is that the model, not just the optimiser result,
        reports how the covariance was obtained.  The parent leaves this to
        ``MultinomialLogit.fit``, which only copies it for ``type(self) is
        MultinomialLogit``, so the probit sets it itself.  This one method
        serves the JAX path (``optimize``) and the NumPy/numba path
        (``scipy_bfgs_optimization``), so the engine cannot change whether a
        covariance is reported.
        """
        if not self.return_hess:
            self.Hinv = None
            self.covariance_status = 'not_requested'
            self.covariance_message = ''
        else:
            self.get_loglik_and_gradient(result['x'], X, y, weights, avail)
            self.covariance_status = 'opg' if self.Hinv is not None else 'failed'
            self.covariance_message = (
                '' if self.Hinv is not None
                else 'Score outer product is singular or non-finite')
        result['hess_inv'] = self.Hinv
        result['covariance_status'] = self.covariance_status
        result['covariance_message'] = self.covariance_message
        return result

    def get_loglik_and_gradient(self, betas, X, y, weights, avail):
        xp = self.backend
        self.total_fun_eval += 1

        utilities, Xtrans_lmda, der_Xtrans_lmda = self._build_utilities(betas, X)
        p, diffs, cdf, competitor_mask, _ = self._pairwise_terms(utilities, avail)

        lik = xp.sum(y * p, axis=1)
        lik = xp.maximum(lik, xp.asarray(min_val, dtype=utilities.dtype))
        loglik = xp.log(lik)

        if weights is not None:
            weight_vec = xp.asarray(weights[:, 0])
            loglik = loglik * weight_vec
        else:
            weight_vec = None

        loglik = xp.sum(loglik)
        if not self.return_grad:
            return (-loglik,)

        pdf = xp.exp(-0.5 * diffs * diffs) * INV_SQRT_2PI
        score_pair = xp.where(
            competitor_mask,
            pdf / (cdf * SQRT_2),
            0.0,
        )
        ymp = y - p

        grad_parts = []
        if self.Kf > 0:
            Xf = xp.asarray(X[:, :, self.fxidx])
            fixed_pairwise = Xf[:, :, None, :] - Xf[:, None, :, :]
            dlograw_fixed = xp.sum(score_pair[:, :, :, None] * fixed_pairwise, axis=2)
            g_fixed = xp.einsum("nj,njk->nk", ymp, dlograw_fixed)
            grad_parts.append(g_fixed)

        if self.Kftrans > 0:
            Xtrans_lmda = xp.asarray(Xtrans_lmda)
            trans_pairwise = Xtrans_lmda[:, :, None, :] - Xtrans_lmda[:, None, :, :]
            dlograw_trans = xp.sum(score_pair[:, :, :, None] * trans_pairwise, axis=2)
            g_trans = xp.einsum("nj,njk->nk", ymp, dlograw_trans)
            grad_parts.append(g_trans)

            B_trans = xp.asarray(betas[self.Kf:self.Kf + self.Kftrans])
            der_Xtrans_lmda = xp.asarray(der_Xtrans_lmda)
            lambda_effect = der_Xtrans_lmda * B_trans[None, None, :]
            lambda_pairwise = lambda_effect[:, :, None, :] - lambda_effect[:, None, :, :]
            dlograw_lambda = xp.sum(score_pair[:, :, :, None] * lambda_pairwise, axis=2)
            g_lambda = xp.einsum("nj,njk->nk", ymp, dlograw_lambda)
            grad_parts.append(g_lambda)

        grad = xp.concatenate(grad_parts, axis=1) if grad_parts else xp.zeros((ymp.shape[0], 0))

        if weight_vec is not None:
            grad = grad * weight_vec.reshape(-1, 1)

        if self.return_hess:
            self.Hinv = self.function_hessian(np.asarray(grad))

        grad = xp.sum(grad, axis=0)

        # Both penalties are applied to the log-likelihood (the L2 helper
        # already carries its 0.5 factor), matching the parent model's
        # penalised objective.
        penalty = self.regularize_loglik(betas) + self.regularize_l1_loglik(betas)
        loglik = loglik - penalty
        # The penalty is part of the objective the optimiser minimises, so its
        # derivative belongs in the gradient; omitting it made the score
        # inconsistent by exactly l1_penalty*sign(b) + l2_penalty*b.  ``Hinv``
        # was built from the per-observation scores above, before this term, so
        # covariance estimation still excludes the penalties.
        grad = grad - (self.l1_penalty * xp.sign(betas) + self.l2_penalty * betas)
        self.gtol_res = np.linalg.norm(np.asarray(grad), ord=np.inf)

        result = (-loglik, -grad, self.Hinv) if self.return_grad and self.return_hess \
            else (-loglik, -grad)
        return result
