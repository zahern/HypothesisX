"""Mixed nested logit with random coefficients.

The nested-logit probability is evaluated inside the random-coefficient
simulation: for each draw the inclusive values and the within-nest choice
probabilities are recomputed, then the panel probabilities are averaged over
draws.  The nest specification may be the usual one-level mapping
``{nest: [alternatives]}`` or a nested ``{'alternatives': [...],
'sub_nests': {...}}`` tree.  Fixed and random Box-Cox terms are handled by
the same parameter layout as :class:`MixedLogit`.
"""
from __future__ import annotations

from types import SimpleNamespace
from time import time

import numpy as np
from scipy.optimize import minimize

try:  # pragma: no cover - package import
    from .Halton import Draws
    from .MixedLogit import MixedLogit, _panel_weighted_shares
except ImportError:  # pragma: no cover - flat import
    from Halton import Draws
    from MixedLogit import MixedLogit, _panel_weighted_shares


class MixedNested(MixedLogit):
    """One-level mixed nested logit with random coefficients."""

    __status__ = "EXPERIMENTAL"

    def __init__(self, _jax=None):
        super().__init__(_jax=_jax)
        self.descr = "Mixed Nested Logit"
        self.nests = {}
        self.nest_names = []
        self.lambdas = {}
        self.num_nests = 0
        self.lambda_names = []

    # ------------------------------------------------------------------
    # setup
    # ------------------------------------------------------------------
    def setup(self, X=None, y=None, varnames=None, alts=None, ids=None,
              nests=None, lambdas=None, randvars=None, panels=None,
              isvars=None, transvars=None, fit_intercept=False,
              n_draws=200, maxiter=500, ftol=1e-8, gtol=1e-6,
              **kwargs):
        if not nests or not isinstance(nests, dict):
            raise ValueError("`nests` must be a non-empty mapping")
        if not randvars:
            raise ValueError("MixedNested needs at least one random parameter")
        super().setup(
            X=X, y=y, varnames=varnames, alts=alts, ids=ids,
            isvars=isvars, transvars=transvars, randvars=randvars,
            panels=panels, fit_intercept=fit_intercept, n_draws=n_draws,
            maxiter=maxiter, ftol=ftol, gtol=gtol, **kwargs)
        alt_labels = [str(a) for a in np.asarray(self.alts).ravel()]
        seen = []

        def _alt_index(child):
            if str(child) in alt_labels:
                return alt_labels.index(str(child))
            try:
                idx = int(child)
            except (TypeError, ValueError):
                raise ValueError(
                    f"unknown alternative {child!r}") from None
            if idx < 0 or idx >= len(alt_labels):
                raise ValueError(f"alternative index {idx} out of range")
            return idx

        def _parse(name, value):
            if isinstance(value, dict) and (
                    "alternatives" in value or "sub_nests" in value):
                alternatives = list(value.get("alternatives", []) or [])
                sub = value.get("sub_nests", {}) or {}
                children = [{"alt": _alt_index(a)} for a in alternatives]
                children += [_parse(k, v) for k, v in sub.items()]
                return {"name": str(name), "children": children}
            if isinstance(value, dict):
                return {"name": str(name),
                        "children": [_parse(k, v) for k, v in value.items()]}
            if isinstance(value, (list, tuple, set, np.ndarray)):
                return {"name": str(name),
                        "children": [{"alt": _alt_index(a)}
                                     for a in list(value)]}
            raise ValueError(f"invalid nest definition for {name!r}")

        top = [_parse(k, v) for k, v in nests.items()]
        self._tree = {"name": None, "children": top}
        self.nests = nests
        self.nest_names = []
        self.lambdas = {}
        lambdas_vector = None
        if lambdas is None:
            lambdas_in = {}
        elif isinstance(lambdas, dict):
            lambdas_in = dict(lambdas)
        else:
            lambdas_vector = np.asarray(lambdas, dtype=float).ravel()
            lambdas_in = {}
        lambda_order = []

        def _collect(node, is_root=False):
            if "alt" in node:
                seen.append(node["alt"])
                return
            children = node.get("children", [])
            if not children:
                raise ValueError(f"nest {node.get('name')!r} is empty")
            if not is_root and node.get("name") is not None:
                self.nest_names.append(node["name"])
                lambda_order.append(node["name"])
                node["lambda"] = float(lambdas_in.get(
                    node["name"], 0.8))
            else:
                node["lambda"] = 1.0
            for child in children:
                _collect(child)
        _collect(self._tree, is_root=True)
        if len(set(seen)) != len(seen):
            raise ValueError("an alternative appears in more than one nest")
        if set(seen) != set(range(len(alt_labels))):
            missing = sorted(set(range(len(alt_labels))) - set(seen))
            raise ValueError(
                f"every alternative must belong to exactly one nest; "
                f"missing {missing}")
        self.num_nests = len(self.nest_names)
        self.lambda_names = [f"lambda_{n}" for n in self.nest_names]
        if lambdas_vector is not None:
            if lambdas_vector.size != self.num_nests:
                raise ValueError(
                    f"lambdas has {lambdas_vector.size} values but the nest "
                    f"tree has {self.num_nests} nests")
            lambdas_in = dict(zip(self.nest_names, lambdas_vector))
        if lambdas is None:
            self.lambdas = {n: 0.8 for n in self.nest_names}
        else:
            missing = set(self.nest_names) - set(lambdas_in)
            if missing:
                raise ValueError(f"lambdas missing nests: {sorted(missing)}")
            self.lambdas = {n: float(lambdas_in[n]) for n in self.nest_names}
        self.n_draws = int(n_draws)
        self.maxiter = int(maxiter)
        self.ftol, self.gtol = float(ftol), float(gtol)
        self._draws = None
        self._drawstrans = None
        self._theta_names = None
        self._nested_theta = None

    # ------------------------------------------------------------------
    # parameter vector and likelihood
    # ------------------------------------------------------------------
    def _parameter_layout(self):
        return (self.Kf + self.Kr + self.Kchol + self.Kbw
                + 2 * self.Kftrans + 3 * self.Krtrans
                + self.num_nests)

    def _theta_names(self):
        names = [str(v) for v in np.asarray(self.Xnames).ravel()]
        # `Xnames` already contains the random-mean and sd/chol names in the
        # same order as the MixedLogit beta layout for the supported case.
        return names + list(self.lambda_names)

    def _initial_theta(self):
        k = self._parameter_layout()
        if self.init_coeff is not None:
            theta = np.asarray(self.init_coeff, dtype=float).ravel()
            if theta.size == k:
                return theta.copy()
        theta = np.zeros(k, dtype=float)
        # Random-coefficient SDs are bounded positive; start away from zero.
        off = self.Kf + self.Kr + self.Kchol
        if self.Kbw:
            theta[off:off + self.Kbw] = 0.1
        off += self.Kbw
        # Fixed-transformed means/lambda and random-transformed means/sds.
        off += 2 * self.Kftrans
        if self.Krtrans:
            theta[off:off + self.Krtrans] = 0.1
            theta[off + self.Krtrans:off + 2 * self.Krtrans] = 0.1
        for j, name in enumerate(self.nest_names):
            lam = np.clip(self.lambdas.get(name, 0.8), 1e-3, 1 - 1e-3)
            theta[-self.num_nests + j] = np.log(lam / (1.0 - lam))
        return theta

    def _chol_matrix(self, theta):
        chol = np.zeros((self.Kr, self.Kr), dtype=float)
        offset = self.Kf + self.Kr
        idx = 0
        for r in range(self.correlationLength):
            for c in range(r + 1):
                chol[r, c] = theta[offset + idx]
                idx += 1
        offset += self.Kchol
        for k in range(self.Kbw):
            pos = self.correlationLength + k
            chol[pos, pos] = abs(theta[offset + k])
        return chol

    def _draw_bank(self):
        if self._draws is None:
            draws, drawstrans = self.generate_draws(
                self.N, self.n_draws, getattr(self, "halton", True))
            self._draws = np.asarray(draws, dtype=float)
            self._drawstrans = (np.asarray(drawstrans, dtype=float)
                                if isinstance(drawstrans, np.ndarray)
                                else np.asarray([], dtype=float))
        return self._draws

    def _utilities(self, theta):
        """Utilities (N, P, J, R) at one parameter vector."""
        o = 0
        Bf = np.asarray(theta[o:o + self.Kf], dtype=float); o += self.Kf
        Br_b = np.asarray(theta[o:o + self.Kr], dtype=float); o += self.Kr
        chol = self._chol_matrix(theta)
        o += self.Kchol
        Br_w = np.asarray(theta[o:o + self.Kbw], dtype=float); o += self.Kbw
        Bftrans = np.asarray(theta[o:o + self.Kftrans], dtype=float)
        o += self.Kftrans
        flmbda = np.asarray(theta[o:o + self.Kftrans], dtype=float)
        o += self.Kftrans
        Brtrans_b = np.asarray(theta[o:o + self.Krtrans], dtype=float)
        o += self.Krtrans
        Brtrans_w = np.asarray(theta[o:o + self.Krtrans], dtype=float)
        o += self.Krtrans
        rlmda = np.asarray(theta[o:o + self.Krtrans], dtype=float)

        draws = self._draw_bank()
        X = np.asarray(self.X, dtype=float)
        R = draws.shape[2] if draws.ndim == 3 and draws.size else 1
        V = np.zeros(X.shape[:3] + (R,), dtype=float)
        if self.Kf:
            Xf = X[:, :, :, self.fxidx]
            V += np.einsum("npjk,k->npj", Xf, Bf)[:, :, :, None]
        if self.Kr:
            tmp = np.einsum("kl,nlr->nkr", chol, draws[:, :self.Kr, :])
            Br = Br_b[None, :, None] + tmp
            dists = [d for d in self.rvdist if d is not False]
            if dists:
                Br = self.draws_generator.apply_distribution(Br, dists)
            Xr = X[:, :, :, self.rvidx]
            V += np.einsum("npjk,nkr->npjr", Xr, Br)
        if self.Kftrans:
            Xft = X[:, :, :, self.fxtransidx]
            Xft = self.trans_func(Xft, flmbda)
            Xft = np.clip(Xft, -1e20, 1e20)
            V += np.einsum("npjk,k->npj", Xft,
                           Bftrans)[:, :, :, None]
        if self.Krtrans:
            drawstrans = self._drawstrans
            if drawstrans.ndim == 3:
                Brtrans = (Brtrans_b[None, :, None]
                           + drawstrans[:, :self.Krtrans, :]
                           * Brtrans_w[None, :, None])
                dists = [d for d in self.rvtransdist if d is not False]
                if dists:
                    Brtrans = self.draws_generator.apply_distribution(
                        Brtrans, dists)
                Xrt = X[:, :, :, self.rvtransidx]
                Xrt = self.trans_func(Xrt, rlmda)
                Xrt = np.clip(Xrt, -1e20, 1e20)
                V += np.einsum("npjk,nkr->npjr", Xrt, Brtrans)
        return V

    def _nested_probabilities(self, V, theta):
        """Nested-logit probabilities for every draw: (N,P,J,R)."""
        lam_values = 1.0 / (1.0 + np.exp(-np.asarray(
            theta[-self.num_nests:], dtype=float)))
        lam = dict(zip(self.nest_names, lam_values))
        S, J, R = V.shape[0] * V.shape[1], V.shape[2], V.shape[3]
        flat = V.reshape(S, J, R)
        avail = None if self.avail is None else np.asarray(self.avail)
        if avail is not None:
            if avail.ndim == 4:
                avail = avail[..., 0]
            avail = avail.reshape(S, J)
        out = np.zeros((S, J, R), dtype=float)

        def _eval(node, vr):
            if "alt" in node:
                p = np.zeros((S, J), dtype=float)
                idx = node["alt"]
                p[:, idx] = 1.0
                return p, vr[:, idx]
            children = node.get("children", [])
            ps, ivs = [], []
            for child in children:
                p, iv = _eval(child, vr)
                ps.append(p)
                ivs.append(iv)
            ivs = np.column_stack(ivs)
            lam_node = float(lam.get(node.get("name"), 1.0)) \
                if node.get("name") is not None else 1.0
            scaled = ivs / lam_node
            mx = np.max(scaled, axis=1, keepdims=True)
            mx = np.where(np.isfinite(mx), mx, 0.0)
            ex = np.exp(scaled - mx)
            denom = np.clip(np.sum(ex, axis=1, keepdims=True), 1e-300, None)
            upper = ex / denom
            p = np.zeros((S, J), dtype=float)
            for g, child_p in enumerate(ps):
                p += upper[:, g:g + 1] * child_p
            log_s = mx[:, 0] + np.log(denom[:, 0])
            return p, lam_node * log_s

        for r in range(R):
            vr = flat[:, :, r]
            if avail is not None:
                vr = np.where(avail > 0, vr, -np.inf)
            p, _ = _eval(self._tree, vr)
            out[:, :, r] = p
        return out.reshape(V.shape)

    def _simulated_probabilities(self, theta):
        return self._nested_probabilities(self._utilities(theta), theta)

    def _neg_loglik(self, theta):
        p = self._simulated_probabilities(theta)
        y = np.asarray(self.y, dtype=float)[..., 0]
        chosen = np.sum(y[..., None] * p, axis=2)  # (N,P,R)
        info = np.asarray(self.panel_info, dtype=float)
        chosen = np.where(info[:, :, None] > 0, chosen, 1.0)
        panel_p = np.prod(np.clip(chosen, 1e-300, None), axis=1)
        sim = np.mean(panel_p, axis=1)
        sim = np.clip(sim, 1e-300, None)
        return -float(np.sum(np.log(sim)))

    # ------------------------------------------------------------------
    # fit
    # ------------------------------------------------------------------
    def fit(self, **kwargs):
        self.fit_start_time = time()
        theta0 = self._initial_theta()
        bounds = []
        bounds += [(-np.inf, np.inf)] * self.Kf
        bounds += [(-np.inf, np.inf)] * self.Kr
        bounds += [(-np.inf, np.inf)] * self.Kchol
        bounds += [(1e-6, np.inf)] * self.Kbw
        bounds += [(-np.inf, np.inf)] * self.Kftrans
        bounds += [(-5.0, 1.0)] * self.Kftrans
        bounds += [(-np.inf, np.inf)] * self.Krtrans
        bounds += [(1e-6, np.inf)] * self.Krtrans
        bounds += [(-5.0, 1.0)] * self.Krtrans
        bounds += [(-10.0, 10.0)] * self.num_nests
        result = minimize(
            self._neg_loglik, theta0, method="L-BFGS-B", bounds=bounds,
            options={"maxiter": self.maxiter, "ftol": self.ftol,
                     "gtol": self.gtol})
        self.result = result
        self._nested_theta = np.asarray(result.x, dtype=float)
        self.coeff_est = self._nested_theta.copy()
        self.loglik = -float(result.fun)
        self.aic = None
        self.bic = None
        hess_inv = getattr(result, "hess_inv", None)
        post = SimpleNamespace(
            success=bool(result.success), x=self.coeff_est,
            fun=float(result.fun), nit=int(getattr(result, "nit", 0)),
            hess_inv=hess_inv, stderr=None, shrinkage=0.0)
        # The flat parameter names include lambda names; MixedLogit's
        # Xnames otherwise match the [Bf | Br_b | chol | Br_w] block.
        names = [str(v) for v in np.asarray(self.Xnames).ravel()]
        self.post_process(post, names + self.lambda_names, self.N)
        self.converged = bool(result.success)
        p = self._simulated_probabilities(self.coeff_est)
        self.choice_pred_prob = np.mean(p, axis=3)
        self.ind_pred_prob, self.pred_prob = _panel_weighted_shares(
            self.choice_pred_prob, self.panel_info)
        self.estim_time_sec = time() - self.fit_start_time
        return self

    def predict_proba(self, X=None, avail=None):
        """Choice probabilities at the fitted theta.

        ``X`` may be a new ``(N, J, K)`` design array in the same column order
        as ``self.Xnames``; draws are generated for the new choice situations.
        """
        if X is None:
            return self.ind_pred_prob
        X = np.asarray(X, dtype=float)
        if X.ndim != 3 or X.shape[1] != self.J or X.shape[2] != self.X.shape[3]:
            raise ValueError(
                f"X must have shape (N, {self.J}, {self.X.shape[3]})")
        import copy as _copy
        tmp = _copy.copy(self)
        tmp.X = X[:, None, :, :]
        tmp.N, tmp.P, tmp.J = X.shape[0], 1, X.shape[1]
        tmp.y = np.zeros((tmp.N, 1, tmp.J, 1))
        tmp.panel_info = np.ones((tmp.N, 1))
        if avail is None:
            tmp.avail = None
        else:
            a = np.asarray(avail, dtype=float)
            tmp.avail = a[:, None, :] if a.ndim == 2 else a
        tmp.rvdist = list(self.rvdist)
        tmp.rvtransdist = list(getattr(self, "rvtransdist", []))
        tmp._draws = None
        tmp._drawstrans = None
        p = tmp._simulated_probabilities(tmp.coeff_est)
        return p.mean(axis=3)[:, 0, :]

    def report(self):
        print("=" * 80)
        print("Mixed Nested Logit")
        print(f"Log-Likelihood: {self.loglik:.6f}")
        print(f"AIC: {self.aic:.6f}  BIC: {self.bic:.6f}")
        print(f"Converged: {self.converged}")
        print("=" * 80)
