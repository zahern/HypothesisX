"""MixedLogitGSE — Gradient Score Enhanced Mixed Logit.

Extends MixedLogit with gradient-latent loadings.

  beta_nk = mu_k + (gamma_k + tau_k * z_nk) * g_nk + sigma_k * eta_nk

Parameter layout (no transforms, no correlation):
  [Bf(Kf) | Br_b(Kr) | gamma(Kgrad) | gamma_w(Kgrad_w) | chol(Kchol) | Br_w(Kbw)]

Usage:
  mxl = MixedLogitGSE()
  mxl.setup(..., gradient_scores=g_avg, random_gamma=False)
  mxl.fit()

Larch equivalence (kept in sync with test_runs_tours stage-5 mode model):
  The model β_nk = μ_k + γ_k·g_nk + σ_k·η_nk decomposes term-by-term into a
  plain Larch mixed logit, since β_nk multiplies x_k in the utility:
      μ_k·x_k          → ordinary fixed utility term         P('c_k')  * X('x_k')
      γ_k·(g_nk·x_k)   → systematic gradient interaction     P('g_k')  * X('x_k * g')
      σ_k·(η_nk·x_k)   → Normal random coefficient           mixtures.append(Normal('c_k','s_k'))
  random_gamma=True adds τ_k·z_nk·g_nk, i.e. promoting the γ_k loadings to
  random coefficients too (Normal mixtures on the g_k params in the Larch build).
  See stage5_destination_choice._estimate_mixed_logit for the mirrored build.
"""

import numpy as np
import jax.numpy as jnp
import jax

from scipy.optimize import minimize

from SearchLibrium.MixedLogit import MixedLogit, _panel_weighted_shares

try:
    from ._device import device as dev
except ImportError:
    from _device import device as dev


class MixedLogitGSE(MixedLogit):
    # A different estimator from MixedLogit; declare its status here.
    __status__ = "STABLE"
    """Mixed Logit with Gradient Score Enhanced latent loadings."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.Kgrad = 0
        self.Kgrad_w = 0
        self.gamma_draws = None
        self.gradient_scores = None
        self.random_gamma = False

    def setup(self, *args, gradient_scores=None, random_gamma=False, **kwargs):
        self.random_gamma = bool(random_gamma)
        if gradient_scores is not None:
            # Standardise each gradient column to mean 0 / std 1 (O(1)) so the
            # γ loadings are on a common scale and can't numerically overflow.
            # Centering matters: an uncentred score folds a spurious γ·mean/std
            # shift into μ; centring keeps μ interpretable as the population mean.
            # A constant (zero-variance) column would divide by ~0 and blow up to
            # ~1e8 — guard it by leaving such columns at 0 (they carry no gradient
            # information anyway).
            g = np.asarray(gradient_scores, dtype=float)
            if g.ndim == 1:
                g = g.reshape(-1, 1)
            gmu = g.mean(axis=0, keepdims=True)
            gsd = g.std(axis=0, keepdims=True)
            gsd_safe = np.where(gsd < 1e-8, 1.0, gsd)
            self.gradient_scores = (g - gmu) / gsd_safe
            n_const = int(np.sum(gsd < 1e-8))
        else:
            self.gradient_scores = None
            n_const = 0

        super().setup(*args, **kwargs)

        # Kgrad / Kgrad_w depend on the expanded random-coefficient count (Kr),
        # which is only known after MixedLogit.setup builds the design matrix.
        if self.gradient_scores is not None:
            if self.Kr <= 0:
                raise ValueError(
                    "MixedLogitGSE requires at least one random coefficient "
                    "when gradient_scores is supplied.")
            if (self.gradient_scores.shape[0] == self.N * self.P
                    and self.P > 1):
                # Accept per-choice-situation scores and average over periods
                # to the person-level score g_nk used by the model.
                self.gradient_scores = self.gradient_scores.reshape(
                    self.N, self.P, -1).mean(axis=1)
            if self.gradient_scores.shape[0] != self.N:
                raise ValueError(
                    "gradient_scores must have one row per case/person "
                    f"(expected {self.N}, got {self.gradient_scores.shape[0]}).")
            if self.gradient_scores.shape[1] != self.Kr:
                raise ValueError(
                    "gradient_scores must have one column per random "
                    f"coefficient (expected {self.Kr}, got "
                    f"{self.gradient_scores.shape[1]}).")
            self.Kgrad = self.Kr
            self.Kgrad_w = self.Kr if self.random_gamma else 0
            if not getattr(self, "quiet", False) and not __import__("os").environ.get("SL_QUIET"):
                print(f"[MixedLogitGSE] Gradient loadings enabled "
                      f"(Kgrad={self.Kgrad}, random_gamma={self.random_gamma}, "
                      + (f"{n_const} constant column(s) zeroed, " if n_const else "")
                      + "centred+standardised)")
        else:
            self.Kgrad = 0
            self.Kgrad_w = 0
            self.gamma_draws = None

    # ── Hook overrides ─────────────────────────────────────────────

    def _make_gamma_draws(self):
        seed = getattr(self, "seed", None)
        if seed is None:
            seed = getattr(self, "draw_seed", 0)
        rng = np.random.default_rng(
            None if seed is None else int(seed) + 10007 * max(1, self.Kgrad))
        return rng.standard_normal((self.N, self.Kgrad))

    def _n_coeff_extra(self) -> int:
        return self.Kgrad + self.Kgrad_w

    def _bound_extra(self) -> dict:
        inf = float("inf")
        return {"grad": ((-inf, inf), self.Kgrad),
                "grad_w": ((0, inf), self.Kgrad_w)}

    def _beta_segment_extra(self):
        return (["grad", "grad_w"], [self.Kgrad, self.Kgrad_w])

    def _jax_cache_key_extra(self):
        return (self.Kgrad, self.Kgrad_w)

    def _init_pad_arrays(self):
        pads = []
        if self.Kgrad > 0:
            pads.append(np.repeat(0.1, self.Kgrad))
        if self.Kgrad_w > 0:
            pads.append(np.repeat(0.1, self.Kgrad_w))
        return pads

    def _assemble_init_coeff(self, bf_init, br_b_init, variance_init,
                             bftrans_b, bftrans_l):
        # GSE beta layout: [Bf | Br_b | grad | grad_w | chol | Br_w]
        parts = ([bf_init, br_b_init] + list(self._init_pad_arrays())
                 + [variance_init])
        parts = [np.asarray(p, dtype=float).ravel() for p in parts
                 if p is not None and len(p)]
        return np.concatenate(parts) if parts else None

    def _jax_negloglik_extra_kwargs(self):
        gd = (np.asarray(self.gamma_draws, dtype=float)
              if self.Kgrad_w > 0 and self.gamma_draws is not None else None)
        gs = (np.asarray(self.gradient_scores, dtype=float)
              if self.gradient_scores is not None else None)
        return dict(Kgrad=self.Kgrad, Kgrad_w=self.Kgrad_w,
                    gradient_scores=gs, gamma_draws=gd,
                    reg_penalty=float(getattr(self, "reg_penalty", 0.0) or 0.0),
                    sd_penalty=float(getattr(self, "sd_penalty", 0.0) or 0.0),
                    corr_local=list(getattr(self, "rv_corr_local", []) or []),
                    indep_local=list(getattr(self, "rv_indep_local", []) or []),
                    avail=(None if getattr(self, "avail", None) is None
                           else np.asarray(self.avail, dtype=float)),
                    weights=(None if getattr(self, "weights", None) is None
                             else np.asarray(self.weights, dtype=float)))

    # ── Beta layout helpers ────────────────────────────────────────

    def _n_coeff_total(self):
        return (int(self.Kf) + int(self.Kr) + int(self.Kgrad)
                + int(self.Kgrad_w) + int(self.Kchol) + int(self.Kbw))

    def _split_gse_betas(self, betas):
        betas = np.asarray(betas, dtype=float).ravel()
        idx = 0
        out = {}

        def take(name, n):
            nonlocal idx
            n = int(n)
            out[name] = betas[idx:idx + n]
            idx += n

        take("Bf", self.Kf)
        take("Br_b", self.Kr)
        take("grad", self.Kgrad)
        take("grad_w", self.Kgrad_w)
        take("chol", self.Kchol)
        take("Br_w", self.Kbw)
        return out

    def _unpack_var_list(self, var_list):
        if var_list is None:
            raise ValueError("var_list is required")
        if "grad" in var_list or "grad_w" in var_list:
            return {
                "Bf": np.asarray(var_list.get("Bf", []), dtype=float).ravel(),
                "Br_b": np.asarray(var_list.get("Br_b", []), dtype=float).ravel(),
                "grad": np.asarray(var_list.get("grad", []), dtype=float).ravel(),
                "grad_w": np.asarray(var_list.get("grad_w", []), dtype=float).ravel(),
                "chol": np.asarray(var_list.get("chol", []), dtype=float).ravel(),
                "Br_w": np.asarray(var_list.get("Br_w", []), dtype=float).ravel(),
            }
        # Backward-compatible base-MXL layout:
        # [Bf | Br_b | chol | Br_w | ...]
        vals = list(var_list.values())
        return {
            "Bf": np.asarray(vals[0], dtype=float).ravel() if len(vals) > 0 else np.array([]),
            "Br_b": np.asarray(vals[1], dtype=float).ravel() if len(vals) > 1 else np.array([]),
            "grad": np.array([]),
            "grad_w": np.array([]),
            "chol": np.asarray(vals[2], dtype=float).ravel() if len(vals) > 2 else np.array([]),
            "Br_w": np.asarray(vals[3], dtype=float).ravel() if len(vals) > 3 else np.array([]),
        }

    def _rvdist_names(self):
        dists = [d for d in getattr(self, "rvdist", []) if d is not False]
        if len(dists) < self.Kr:
            dists = (dists + ["n"] * self.Kr)[:self.Kr]
        return list(dists[:self.Kr])

    def _avail_mask(self, avail):
        if avail is None:
            return None
        av = np.asarray(avail, dtype=float)
        N, P, J = self.N, self.P, self.J
        if av.ndim == 2:
            if av.shape == (N, J):
                av = av[:, None, :]
            elif av.shape == (N, P):
                av = av[:, :, None]
            elif av.size == N * P * J:
                av = av.reshape(N, P, J)
        elif av.ndim == 1:
            if av.size == N * P * J:
                av = av.reshape(N, P, J)
            elif av.size == N * J:
                av = av.reshape(N, J)[:, None, :]
        elif av.ndim == 4 and av.shape[-1] == 1:
            av = av[..., 0]
        return np.broadcast_to(av > 0.0, (N, P, J))

    def _build_br(self, seg, draws):
        """Return (Br_latent, Br, derivative) for each person/draw."""
        draws = np.asarray(draws, dtype=float)
        if draws.ndim != 3:
            draws = draws.reshape(self.N, self.Kr, -1)
        R = draws.shape[2]
        Kr = self.Kr
        Br_b = seg["Br_b"]
        chol = seg["chol"]
        Br_w = seg["Br_w"]
        if Kr <= 0:
            return (np.zeros((self.N, 0, R)),
                    np.zeros((self.N, 0, R)),
                    np.zeros((self.N, 0, R)))
        if chol.shape[0] == self.Kchol and Br_w.shape[0] == self.Kbw:
            chol_mat = self.construct_chol_mat(chol, Br_w, np.array([]))
        else:
            chol_mat = np.zeros((Kr, Kr))
        L = chol_mat[:Kr, :Kr]
        Br_latent = Br_b[None, :, None] + np.einsum(
            "kl,nlr->nkr", L, draws[:, :Kr, :])
        Kgrad = int(self.Kgrad)
        if Kgrad > 0 and self.gradient_scores is not None and seg["grad"].size:
            gs = np.asarray(self.gradient_scores, dtype=float)
            gamma = seg["grad"]
            if (self.Kgrad_w > 0 and self.gamma_draws is not None
                    and seg["grad_w"].size):
                g_rnd = gamma[None, :] + seg["grad_w"][None, :] * self.gamma_draws
            else:
                g_rnd = np.broadcast_to(gamma[None, :], gs.shape)
            Br_latent = Br_latent.copy()
            Br_latent[:, :Kgrad, :] += (
                g_rnd[:, :Kgrad, None] * gs[:, :Kgrad, None])
        Br = Br_latent.copy()
        deriv = np.ones_like(Br)
        dists = self._rvdist_names()
        for k, dist in enumerate(dists):
            if dist == "ln":
                ex = np.exp(np.clip(Br[:, k, :], -50.0, 50.0))
                Br[:, k, :] = ex
                deriv[:, k, :] = ex
            elif dist == "nln":
                ex = np.exp(np.clip(Br[:, k, :], -50.0, 50.0))
                Br[:, k, :] = -ex
                deriv[:, k, :] = -ex
            elif dist == "tn":
                z = Br[:, k, :]
                Br[:, k, :] = np.abs(z)
                deriv[:, k, :] = np.sign(z)
        return Br_latent, Br, deriv

    # ── NumPy objective / analytic gradient ────────────────────────

    def get_loglik_gradient(self, betas, X, y, panel_info, draws,
                            drawstrans, weights, avail, batch_size):
        """Simulated negative log-likelihood and analytic gradient (GSE layout)."""
        betas = np.asarray(betas, dtype=float).ravel()
        self.betas = betas
        seg = self._split_gse_betas(betas)
        X = np.asarray(X, dtype=float)
        draws = np.asarray(draws, dtype=float)
        if draws.ndim != 3:
            draws = draws.reshape(self.N, max(1, self.Kr), -1)
        R = draws.shape[2]
        N, P, J = self.N, self.P, self.J

        Br_latent, Br, deriv = self._build_br(seg, draws)
        self.Br = Br

        Xf = X[:, :, :, self.fxidx].astype(float) if self.Kf else None
        Xr = X[:, :, :, self.rvidx].astype(float) if self.Kr else None
        if self.Kr:
            V = np.einsum("npjk,nkr->npjr", Xr, Br)
        else:
            V = np.zeros((N, P, J, R), dtype=float)
        if self.Kf:
            V = V + np.einsum("npjk,k->npj", Xf, seg["Bf"])[:, :, :, None]

        mask = self._avail_mask(avail)
        if mask is not None:
            V = np.where(mask[:, :, :, None], V, -np.inf)
        vmax = np.max(V, axis=2, keepdims=True)
        finite_max = np.isfinite(vmax)
        safe_max = np.where(finite_max, vmax, 0.0)
        eV = np.where(np.isfinite(V), np.exp(np.clip(V - safe_max, -700.0, 700.0)), 0.0)
        denom = eV.sum(axis=2, keepdims=True)
        p = np.divide(eV, denom, out=np.zeros_like(eV),
                      where=denom > 0.0)

        y_arr = np.asarray(y, dtype=float)
        if y_arr.ndim == 4 and y_arr.shape[-1] == 1:
            y_arr = y_arr[..., 0]
        if y_arr.ndim == 3 and y_arr.shape[0] == N * P:
            # Defensive fallback for callers passing flattened choice rows.
            y_arr = y_arr.reshape(N, P, J)
        y_arr = y_arr.reshape(N, P, J)

        pch = np.sum(y_arr[:, :, :, None] * p, axis=2)       # (N, P, R)
        if panel_info is not None:
            pi = np.asarray(panel_info, dtype=float)
        else:
            pi = np.ones((N, P), dtype=float)
        pch = np.where(pi[:, :, None] > 0.0, pch, 1.0)
        pch = np.clip(pch, 1e-300, None)
        P_nr = np.clip(np.prod(pch, axis=1), 1e-300, None)   # (N, R)
        sim_p = np.clip(np.mean(P_nr, axis=1), 1e-300, None) # (N,)

        if weights is None:
            w_obs = np.ones(N, dtype=float)
        else:
            w = np.asarray(weights, dtype=float)
            if w.ndim == 1:
                w_obs = w[:N] if w.size >= N else np.ones(N)
            elif w.ndim == 2:
                w_obs = w[:, 0]
            elif w.ndim == 3:
                w_obs = w[:, 0, 0]
            else:
                w_obs = w.reshape(N, -1)[:, 0]

        loglik = float(np.sum(w_obs * np.log(sim_p))) if N > 0 else 0.0

        alpha = (w_obs[:, None] * P_nr
                 / (float(R) * sim_p[:, None]))              # (N, R)
        ymp = y_arr[:, :, :, None] - p                        # (N, P, J, R)

        grad_bf = np.zeros(self.Kf, dtype=float)
        grad_br = np.zeros(self.Kr, dtype=float)
        grad_gamma = np.zeros(self.Kgrad, dtype=float)
        grad_gamma_w = np.zeros(self.Kgrad_w, dtype=float)
        grad_chol = np.zeros(self.Kchol, dtype=float)
        grad_brw = np.zeros(self.Kbw, dtype=float)

        if self.Kf:
            Sf = np.einsum("npjr,npjk->nkr", ymp, Xf)         # (N, Kf, R)
            grad_bf = np.einsum("nr,nkr->k", alpha, Sf)

        if self.Kr:
            Sbr = np.einsum("npjr,npjk->nkr", ymp, Xr)        # (N, Kr, R)
            Slat = Sbr * deriv                                # (N, Kr, R)
            grad_br = np.einsum("nr,nkr->k", alpha, Slat)

            Kgrad = int(self.Kgrad)
            if Kgrad > 0 and self.gradient_scores is not None and seg["grad"].size:
                gs = np.asarray(self.gradient_scores, dtype=float)
                Sg = Slat[:, :Kgrad, :]
                grad_gamma = np.einsum("nr,nkr,nk->k", alpha, Sg,
                                       gs[:, :Kgrad])
                if self.Kgrad_w > 0 and self.gamma_draws is not None and seg["grad_w"].size:
                    grad_gamma_w = np.einsum(
                        "nr,nkr,nk->k", alpha, Sg,
                        gs[:, :Kgrad] * self.gamma_draws[:, :Kgrad])

            # Derivative wrt Cholesky / independent SD entries.
            G = np.einsum("nr,nkr,nlr->kl", alpha, Slat,
                          draws[:, :self.Kr, :])
            corr_local = [int(i) for i in
                          (getattr(self, "rv_corr_local", None) or [])]
            indep_local = [int(i) for i in
                           (getattr(self, "rv_indep_local", None) or [])]
            if sorted(corr_local + indep_local) != list(range(self.Kr)):
                L = int(getattr(self, "correlationLength", 0) or 0)
                corr_local = list(range(min(L, self.Kr)))
                indep_local = list(range(min(L, self.Kr), self.Kr))
            pos = 0
            for i, rv in enumerate(corr_local):
                for c in range(i + 1):
                    if pos < self.Kchol:
                        grad_chol[pos] = G[rv, corr_local[c]]
                    pos += 1
            for k, rv in enumerate(indep_local):
                if k < self.Kbw:
                    grad_brw[k] = G[rv, rv]

        # Match the base objective's regularization terms (loglik minus
        # penalties; returned gradient is of the negative log-likelihood).
        reg = float(getattr(self, "reg_penalty", 0.0) or 0.0)
        l1 = float(getattr(self, "l1_penalty", 0.0) or 0.0)
        sd_pen = float(getattr(self, "sd_penalty", 0.0) or 0.0)
        pen = 0.0
        if reg > 0:
            pen += reg * float(np.sum(betas ** 2))
        if l1 > 0:
            pen += l1 * float(np.sum(np.abs(betas)))
        if sd_pen > 0 and self.Kbw > 0:
            pen += sd_pen * float(np.sum(seg["Br_w"] ** 2))
        loglik -= pen

        grad_loglik = np.concatenate([
            grad_bf, grad_br, grad_gamma, grad_gamma_w,
            grad_chol, grad_brw])
        if l1 > 0:
            grad_loglik -= l1 * np.sign(betas)
        if reg > 0:
            grad_loglik -= 2.0 * reg * betas
        if sd_pen > 0 and self.Kbw > 0:
            start = self.Kf + self.Kr + self.Kgrad + self.Kgrad_w + self.Kchol
            grad_loglik[start:start + self.Kbw] -= 2.0 * sd_pen * seg["Br_w"]

        self.total_fun_eval += 1
        nll = -loglik
        grad_nll = -grad_loglik
        if (not np.isfinite(nll)) or (not np.all(np.isfinite(grad_nll))):
            nll = 1e300
            grad_nll = np.nan_to_num(grad_nll, nan=0.0,
                                     posinf=1e300, neginf=-1e300)
        if not self.return_grad:
            return (nll,)
        return (nll, grad_nll)

    def _get_loglik_gradient(self, betas):
        return self.get_loglik_gradient(
            betas, self.X, self.y, self.panel_info, self.draws,
            self.drawstrans, self.weights, self.avail, self.batch_size)

    # ── Fit ────────────────────────────────────────────────────────

    def _coefficient_names(self):
        base = [str(x) for x in getattr(self, "Xnames", [])]
        Kf, Kr = int(self.Kf), int(self.Kr)
        fixed = base[:Kf]
        rnd = base[Kf:Kf + Kr]
        tail = base[Kf + Kr:]
        gamma_names = [f"gamma_{nm}" for nm in rnd[:self.Kgrad]]
        gamma_w_names = [f"tau_{nm}" for nm in rnd[:self.Kgrad_w]]
        names = fixed + rnd + gamma_names + gamma_w_names + tail
        if len(names) < self._n_coeff_total():
            names += [f"param_{i}" for i in range(len(names),
                                                  self._n_coeff_total())]
        return names[:self._n_coeff_total()]

    def _initial_betas(self):
        n = self._n_coeff_total()
        if self.init_coeff is not None:
            init = np.asarray(self.init_coeff, dtype=float).ravel()
            if init.size == n:
                return init.copy()
        bf_init = np.full(self.Kf, 0.1, dtype=float)
        br_init = np.full(self.Kr, 0.1, dtype=float)
        if self.mnl_init and (self.Kf + self.Kr) > 0:
            try:
                from SearchLibrium.multinomial_logit import MultinomialLogit
                mnl = MultinomialLogit(_jax=False)
                mnl.setup(self.X_original, np.asarray(self.y_original).ravel(),
                          self.varnames, self.alts, self.isvars,
                          transvars=self.transvars, ids=self.ids,
                          weights=self.weights, avail=self.avail,
                          base_alt=self.base_alt, fit_intercept=False)
                mnl.fit()
                mnl_map = {str(nm): float(v) for nm, v in
                           zip(mnl.coeff_names, mnl.coeff_est)}
                base = [str(x) for x in getattr(self, "Xnames", [])]
                fixed_names = base[:self.Kf]
                rand_names = base[self.Kf:self.Kf + self.Kr]
                bf_init = np.array([mnl_map.get(nm, 0.1)
                                    for nm in fixed_names], dtype=float)
                br_init = np.array([mnl_map.get(nm, 0.1)
                                    for nm in rand_names], dtype=float)
            except Exception:
                pass
        parts = [bf_init, br_init,
                 np.full(self.Kgrad, 0.1, dtype=float),
                 np.full(self.Kgrad_w, 0.1, dtype=float),
                 np.zeros(self.Kchol, dtype=float),
                 np.full(self.Kbw, 0.25, dtype=float)]
        return np.concatenate(parts)

    def _bounds(self):
        inf = float("inf")
        b = []
        b += [(-inf, inf)] * int(self.Kf)
        b += [(-inf, inf)] * int(self.Kr)
        b += [(-inf, inf)] * int(self.Kgrad)
        b += [(1e-6, inf)] * int(self.Kgrad_w)
        b += [(-inf, inf)] * int(self.Kchol)
        b += [(1e-6, inf)] * int(self.Kbw)
        return b

    def _observed_covariance(self, x, eps=1e-4):
        x = np.asarray(x, dtype=float)
        p = x.size
        H = np.zeros((p, p), dtype=float)

        def score(v):
            out = self.get_loglik_gradient(
                v, self.X, self.y, self.panel_info, self.draws,
                self.drawstrans, self.weights, self.avail, self.batch_size)
            return np.asarray(out[1] if len(out) > 1 else out[0],
                              dtype=float)

        for i in range(p):
            h = eps * max(1.0, abs(float(x[i])))
            xp = x.copy()
            xm = x.copy()
            xp[i] += h
            xm[i] -= h
            H[:, i] = (score(xp) - score(xm)) / (2.0 * h)
        H = 0.5 * (H + H.T)
        if not np.all(np.isfinite(H)):
            raise ValueError("non-finite observed Hessian")
        eig = np.linalg.eigvalsh(H)
        if np.min(eig) > 1e-10:
            inv = np.linalg.inv(H)
            return inv, "observed", ""
        # Rank-deficient / indefinite fallback: pseudo-inverse, with status.
        inv = np.linalg.pinv(H)
        return inv, "rank-deficient", (
            f"observed Hessian eigen range [{float(eig.min()):.3g}, "
            f"{float(eig.max()):.3g}]")

    def fit(self):
        if self.gradient_scores is not None:
            self.Kgrad = int(self.Kr)
            self.Kgrad_w = int(self.Kr) if self.random_gamma else 0
            if self.Kgrad_w > 0 and self.gamma_draws is None:
                self.gamma_draws = self._make_gamma_draws()
        else:
            self.Kgrad = 0
            self.Kgrad_w = 0
            self.gamma_draws = None

        draws, drawstrans = self.generate_draws(
            self.N, self.n_draws, self.halton)
        self.draws, self.drawstrans = draws, drawstrans

        betas0 = self._initial_betas()
        n = betas0.size
        if self.init_coeff is not None and np.asarray(self.init_coeff).size != n:
            self.init_coeff = None
        self.fit_start_time = __import__("time").time()
        self.total_fun_eval = 0
        self.batch_size = int(getattr(self, "batch_size", self.n_draws) or self.n_draws)

        args = (self.X, self.y, self.panel_info, draws, drawstrans,
                self.weights, self.avail, self.batch_size)
        result = minimize(
            self.get_loglik_gradient, betas0, jac=True,
            method="L-BFGS-B", args=args, bounds=self._bounds(),
            options={"maxiter": int(getattr(self, "maxiter", 1000)),
                     "ftol": float(getattr(self, "ftol", 1e-12)),
                     "gtol": float(getattr(self, "gtol", 1e-6))})
        x = np.asarray(result.x, dtype=float)
        grad_final = (np.asarray(self.get_loglik_gradient(x, *args)[1],
                                 dtype=float)
                      if self.return_grad else np.array([]))
        if not bool(result.success) and grad_final.size and np.all(
                np.isfinite(grad_final)) and np.max(np.abs(grad_final)) < 1e-4:
            result.success = True
        result["x"] = x
        result["nit"] = int(getattr(result, "nit", 0) or 0)

        # Observed covariance from the analytic score of this exact objective.
        try:
            Hinv, status, message = self._observed_covariance(x)
        except Exception as exc:
            Hinv, status, message = None, "failed", str(exc)
        self.Hinv = Hinv
        self.covariance_status = status
        self.covariance_message = message
        result["hess_inv"] = Hinv

        self.var_list = self._split_gse_betas(x)
        self.chol_mat = self.construct_chol_mat(
            self.var_list["chol"], self.var_list["Br_w"], np.array([]))

        p = self.compute_probabilities(
            x, self.X, self.panel_info, draws, drawstrans,
            self.avail, self.var_list, self.chol_mat)
        self.p = p
        self.choice_pred_prob = np.mean(p, axis=3)
        self.ind_pred_prob, self.pred_prob = _panel_weighted_shares(
            self.choice_pred_prob, self.panel_info)
        if self.save_prob_full:
            self.prob_full = p

        names = self._coefficient_names()
        self.result = result
        self.post_process(result, names, self.N)
        self.num_params = int(len(x))
        self.coefficient_names = names
        return result

    # ── JAX loglik with GSE terms ──────────────────────────────────

    @staticmethod
    def _jax_mxl_negloglik(betas, X_jax, y_jax, panel_info_jax, draws_jax,
                            fxidx, rvidx, Kf, Kr, Kchol, Kbw, rvdist_names,
                            correlationLength,
                            Kgrad=0, Kgrad_w=0,
                            gradient_scores=None, gamma_draws=None,
                            **kwargs):
        """GSE loglik: β_nk = μ_k + γ_k·g_nk + σ_k·η_nk."""
        Bf       = betas[:Kf]
        Br_b     = betas[Kf:Kf + Kr]
        gamma_mu = betas[Kf + Kr:Kf + Kr + Kgrad] if Kgrad > 0 else jnp.array([])
        gamma_w  = (betas[Kf + Kr + Kgrad:Kf + Kr + Kgrad + Kgrad_w]
                    if Kgrad_w > 0 else jnp.array([]))
        offset   = Kf + Kr + Kgrad + Kgrad_w
        chol_v   = betas[offset:offset + Kchol]
        Br_w     = betas[offset + Kchol:offset + Kchol + Kbw]

        # Cholesky (position-based, matching MixedLogit.construct_chol_mat).
        corr_local = kwargs.get("corr_local")
        indep_local = kwargs.get("indep_local")
        if (not corr_local or not indep_local
                or sorted(list(corr_local) + list(indep_local)) != list(range(Kr))):
            corr_local = list(range(min(int(correlationLength), Kr)))
            indep_local = list(range(min(int(correlationLength), Kr), Kr))
        chol_mat = jnp.zeros((Kr, Kr))
        idx = 0
        for i, rv in enumerate(corr_local):
            for c in range(i + 1):
                chol_mat = chol_mat.at[int(rv), int(corr_local[c])].set(chol_v[idx])
                idx += 1
        for k, rv in enumerate(indep_local):
            chol_mat = chol_mat.at[int(rv), int(rv)].set(Br_w[k])

        N = X_jax.shape[0]
        Br = Br_b[:, None] + jnp.einsum(
            "kl,nlr->nkr", chol_mat, draws_jax[:, :Kr, :])

        # GSE gradient-latent term (standardised scores, O(1)).
        if Kgrad > 0 and gradient_scores is not None:
            gs = jnp.asarray(gradient_scores)
            if Kgrad_w > 0 and gamma_draws is not None:
                gamma_rnd = gamma_mu[None, :] + gamma_w[None, :] * jnp.asarray(gamma_draws)
            else:
                gamma_rnd = gamma_mu[None, :]
            Br = Br.at[:, :Kgrad, :].add(
                gamma_rnd[:, :Kgrad, None] * gs[:, :Kgrad, None])

        # Distribution transforms.
        for k, dist in enumerate(rvdist_names):
            if dist == "ln":
                Br = Br.at[:, k, :].set(
                    jnp.exp(jnp.clip(Br[:, k, :], -50.0, 50.0)))
            elif dist == "nln":
                Br = Br.at[:, k, :].set(
                    -jnp.exp(jnp.clip(Br[:, k, :], -50.0, 50.0)))
            elif dist == "tn":
                Br = Br.at[:, k, :].set(jnp.abs(Br[:, k, :]))

        Xr = X_jax[:, :, :, rvidx]
        if Kf > 0:
            Xf = X_jax[:, :, :, fxidx]
            V = (jnp.einsum("npjk,k->npj", Xf, Bf)[:, :, :, None]
                 + jnp.einsum("npjk,nkr->npjr", Xr, Br))
        else:
            V = jnp.einsum("npjk,nkr->npjr", Xr, Br)

        avail = kwargs.get("avail")
        if avail is not None:
            av = jnp.asarray(avail)
            if av.ndim == 2:
                av = av[:, None, :]
            elif av.ndim == 4 and av.shape[-1] == 1:
                av = av[..., 0]
            V = jnp.where(av[:, :, :, None] > 0, V, -jnp.inf)
        V = V - jnp.max(V, axis=2, keepdims=True)
        eV = jnp.exp(V)
        denom = jnp.sum(eV, axis=2, keepdims=True)
        p = jnp.where(denom > 0, eV / jnp.where(denom > 0, denom, 1.0), 0.0)

        y_arr = y_jax
        if y_arr.ndim > 3:
            y_arr = y_arr[..., 0]
        pch = jnp.sum(y_arr[:, :, :, None] * p, axis=2)
        pi = panel_info_jax[:, :, None]
        pch = jnp.where(pi > 0, pch, 1.0)
        pch = jnp.prod(pch, axis=1)
        pch = jnp.clip(pch, 1e-300, None)
        sim_p = jnp.mean(pch, axis=1)
        sim_p = jnp.clip(sim_p, 1e-300, None)
        ll = -jnp.sum(jnp.log(sim_p))
        weights = kwargs.get("weights")
        if weights is not None:
            w = jnp.asarray(weights)
            if w.ndim >= 3:
                w = w[:, 0, 0]
            elif w.ndim == 2:
                w = w[:, 0]
            ll = -jnp.sum(w[:N] * jnp.log(sim_p))
        reg = kwargs.get("reg_penalty", 0.0)
        if reg > 0:
            ll = ll + reg * jnp.sum(jnp.square(betas))
        sd_pen = kwargs.get("sd_penalty", 0.0)
        if sd_pen > 0 and Kbw > 0:
            start = int(Kf) + int(Kr) + int(Kgrad) + int(Kgrad_w) + int(Kchol)
            ll = ll + sd_pen * jnp.sum(jnp.square(betas[start:start + int(Kbw)]))
        return ll

    # ── Probability computation ─────────────────────────────────────

    def compute_probabilities(self, betas, X, panel_info=None, draws=None,
                              drawstrans=None, avail=None, var_list=None,
                              chol_mat=None):
        """GSE probabilities per person, period, alternative and draw.

        Accepts the GSE var_list layout [Bf, Br_b, grad, grad_w, chol, Br_w]
        and also the legacy base-MXL layout when no gradient segments exist.
        """
        if draws is None:
            draws = getattr(self, "draws", None)
        if var_list is None:
            var_list = self._split_gse_betas(betas)
        seg = self._unpack_var_list(var_list)
        X = np.asarray(X, dtype=float)
        draws = np.asarray(draws, dtype=float)
        if draws.ndim != 3:
            draws = draws.reshape(self.N, max(1, self.Kr), -1)
        R = draws.shape[2]
        N, P, J = self.N, self.P, self.J

        _latent, Br, _deriv = self._build_br(seg, draws)
        self.Br = Br

        if self.Kr:
            Xr = X[:, :, :, self.rvidx].astype(float)
            V = np.einsum("npjk,nkr->npjr", Xr, Br)
        else:
            V = np.zeros((N, P, J, R), dtype=float)
        if self.Kf:
            Xf = X[:, :, :, self.fxidx].astype(float)
            V = V + np.einsum("npjk,k->npj", Xf, seg["Bf"])[:, :, :, None]

        mask = self._avail_mask(avail)
        if mask is not None:
            V = np.where(mask[:, :, :, None], V, -np.inf)
        vmax = np.max(V, axis=2, keepdims=True)
        finite_max = np.isfinite(vmax)
        safe_max = np.where(finite_max, vmax, 0.0)
        eV = np.where(np.isfinite(V), np.exp(np.clip(V - safe_max, -700.0, 700.0)), 0.0)
        denom = eV.sum(axis=2, keepdims=True)
        probs = np.divide(eV, denom, out=np.zeros_like(eV),
                          where=denom > 0.0)
        if self.save_fitted_params:
            self.p = probs
        return probs
