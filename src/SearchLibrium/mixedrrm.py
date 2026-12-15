"""Mixed Random Regret Minimisation (Mixed RRM).

Random-regret choice probabilities with normally (or log-normally,
truncated-normally, uniformly) distributed random coefficients, estimated by
maximum simulated likelihood over Halton draws.

Parameter layout
----------------
theta = [beta_fixed (Mf) | mu (Kr) | log-sd (Kr)]

where ``Mf`` is the number of fixed attributes and ``Kr`` the number of
random attributes.  Standard deviations are parametrised in logs so the
optimiser never proposes negative scales.

Simulated choice probability for person ``n`` and alternative ``i``::

    P_ni = (1/R) * sum_r exp(-R_ni(beta_nr)) / sum_j exp(-R_nj(beta_nr))

with ``R_ni`` the classic regret function and ``beta_nr`` draw ``r`` of the
individual-specific coefficients.

Notes
-----
* Only the ``setup(X=..., y=..., varnames=..., alts=..., ids=...,
  randvars=..., ...)`` keyword interface is supported (the interface used by
  ``Search.evaluate_mixed_rrm``).  Long/short dataframe interfaces are
  inherited from :class:`RandomRegret` for fixed-coefficient use.
* ``randvars`` maps attribute name -> distribution code.  Supported codes:
  ``'n'`` (normal), ``'ln'`` (log-normal), ``'tn'`` (truncated normal,
  folded at zero), ``'u'`` (uniform), ``'t'`` (triangular).  Anything else is
  mapped to ``'n'`` with a warning.
* Shared panel ids are rejected because there is no panel integration; each
  choice situation is fitted independently, consistent with the fixed-
  coefficient RRM estimator in this package.
* Unavailable alternatives are removed from the choice set and from every
  pairwise regret sum, matching the fixed-coefficient RRM kernel.
* Box-Cox ``transvars`` overlapping random attributes are not supported and
  raise an informative error.
"""
try:
    from rrm import RandomRegret
    from MixedLogit import MixedLogit
    from Halton import _halton_seq_traditional as _halton_seq
except ImportError:
    from .rrm import RandomRegret
    from .MixedLogit import MixedLogit
    from .Halton import _halton_seq_traditional as _halton_seq
import numpy as np
from scipy import stats as _ss
from scipy.optimize import minimize
from time import time

_PRIMES = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47,
           53, 59, 61, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109,
           113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173]

# distribution code -> transform id used by the JAX likelihood
_DIST_IDS = {'n': 0, 'ln': 1, 'tn': 2, 'u': 3, 't': 4}


class MixedRandomRegret(RandomRegret, MixedLogit):
    # Validated by frozen references, recovery, probability invariants,
    # gradient/finite-difference agreement and covariance/inference checks.
    __status__ = "STABLE"

    def __init__(self, halton_opts=None, distributions=['n', 'ln', 't', 'tn', 'u'], **kwargs):
        RandomRegret.__init__(self, **kwargs)
        MixedLogit.__init__(self, halton_opts=halton_opts, distributions=distributions)
        # Store penalty parameters for use in fit
        self.reg_penalty = getattr(self, 'reg_penalty', 0.5)
        self.l1_penalty = getattr(self, 'l1_penalty', 0.1)
        self.sd_penalty = getattr(self, 'sd_penalty', 0.001)
        # Random-coefficient bookkeeping (populated by setup()).
        self.randvars_dict = {}
        self.rvidx = np.array([], dtype=bool)
        self.rvdist = []
        self.fixed_idx = np.array([], dtype=int)
        self.rand_idx = np.array([], dtype=int)
        self.dist_ids = []
        self.Kr = 0
        self.Kf = 0
        self.n_draws = 100

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    def _n(self):
        return getattr(self, 'N', getattr(self, 'nb_samples', 0))

    def _j(self):
        return getattr(self, 'J', getattr(self, 'nb_alt', 0))

    # ------------------------------------------------------------------
    # setup
    # ------------------------------------------------------------------
    def setup(self, X=None, y=None, varnames=None, alts=None, isvars=None,
              transvars=None, ids=None, weights=None, panels=None, avail=None,
              base_alt=None, transformation='boxcox', maxiter=2000,
              randvars=None, ftol=1e-6, gtol=1e-6, reg_penalty=0.0,
              sd_penalty=0.0, engine=None, **kwargs):
        """Build the 3D regret design via :class:`RandomRegret`, then index the
        random coefficients given by ``randvars`` (name -> dist code).

        NOTE: ``RandomRegret.setup`` derives the situation count ``N`` from the
        *panel* variable while leaving ``X`` in choice-situation order, and its
        flat-binary-to-chosen-index conversion assumes a layout that panel
        data violates.  Both silently corrupt ``y`` (all-zeros) and ``N``.
        We therefore snapshot the long-format inputs and rebuild ``N`` / ``J``
        / ``y`` deterministically from them after the parent call.  Upstream
        never reorders rows (``arrange_long_format`` sorting is commented out;
        ``setup_design_matrix`` only reshapes), so consecutive groups of ``J``
        rows are one situation each.

        ``panels`` is accepted only as one id per choice situation.  This model
        integrates over draws, not over panels, so it raises when a panel holds
        more than one situation; dropping the ids would report a
        cross-sectional fit as if it were a panel fit.
        """
        randvars = dict(randvars or {})
        transvars = list(transvars or [])
        # Snapshots in input row order (shared by X and y end-to-end).
        y_flat = np.asarray(y).ravel().astype(int) if y is not None else None
        avail_flat = (np.asarray(avail).ravel().astype(float)
                      if avail is not None else None)
        # RandomRegret.setup does not know randvars; keep it out of its kwargs.
        RandomRegret.setup(self, X=X, y=y, varnames=varnames, alts=alts,
                           isvars=isvars, transvars=transvars, ids=ids,
                           weights=weights, panels=panels, avail=avail,
                           base_alt=base_alt, transformation=transformation,
                           maxiter=maxiter, **kwargs)
        self.maxiter = maxiter
        self.ftol, self.gtol = ftol, gtol
        # Shrinkage, mirroring MixedLogit: reg_penalty = L2 on all of theta,
        # sd_penalty = L2 on the *variances* exp(2 log-sd). Note this shrinks
        # values but never *selects*: weak SDs still occupy a parameter and
        # must be demoted by backward elimination (which skips protected
        # prespecified randoms).
        self.reg_penalty = float(reg_penalty)
        self.sd_penalty = float(sd_penalty)
        # Optional execution engine for fit(); 'numba' selects the njit
        # simulated likelihood (see numba_rrm / numba_engine). An explicit
        # kwarg wins over a pre-set attribute.
        self.engine = engine if engine is not None else getattr(self, 'engine', None)

        # --- deterministic repair of N / J / y from the snapshots ---
        X3 = np.asarray(self.X, dtype=float)
        if X3.ndim != 3:
            raise ValueError(
                f"MixedRandomRegret.setup expected 3D design, got {X3.shape}")
        N3, J3, M3 = X3.shape
        # Name a shared panel before the choice-vector checks below: the parent
        # derives N from the panel variable, so its error would blame the
        # choices instead of the panels.
        if panels is not None:
            self._reject_shared_panels(panels, N3, J3)
        if y_flat is None or y_flat.size != N3 * J3:
            raise ValueError(
                f"choice vector size {None if y_flat is None else y_flat.size} "
                f"incompatible with design {X3.shape}")
        y_idx = np.argmax(y_flat.reshape(N3, J3), axis=1).astype(int)
        if len(np.unique(y_idx)) < 2:
            raise ValueError(
                "choice vector yields a single chosen alternative; check that "
                "rows are grouped J-per-situation in X/y order.")
        self.N = self.nb_samples = int(N3)
        self.J = self.nb_alt = int(J3)
        self.nb_attr = int(M3)
        self.y = y_idx
        self.X = X3
        if avail_flat is not None:
            self.avail = avail_flat.reshape(N3, J3)
        if weights is not None:
            w = np.asarray(weights).ravel().astype(float)
            self.weights = (w.reshape(N3, J3) if w.size == N3 * J3 else w)

        _xn = getattr(self, 'Xnames', None)
        if _xn is not None:
            names = [str(v) for v in list(_xn)]
        else:
            names = [str(v) for v in (varnames or [])]
        if len(names) != self.X.shape[2]:
            names = [str(v) for v in (varnames or [])]
        self._attr_names = names

        overlap = [v for v in randvars if v in transvars]
        if overlap:
            raise ValueError(
                f"MixedRandomRegret does not support Box-Cox transformed random "
                f"attributes; offending: {overlap}")

        missing = [v for v in randvars if v not in names]
        if missing:
            raise ValueError(
                f"randvars {missing} not found in model attributes {names}")

        self.randvars_dict = {}
        dist_ids, ridx, fidx = [], [], []
        for m, name in enumerate(names):
            if name in randvars:
                code = str(randvars[name]).lower()
                if code not in _DIST_IDS:
                    print(f"[MixedRRM] distribution '{code}' for '{name}' not "
                          f"supported; using 'n'.")
                    code = 'n'
                self.randvars_dict[name] = code
                dist_ids.append(_DIST_IDS[code])
                ridx.append(m)
            else:
                fidx.append(m)
        self.fixed_idx = np.array(fidx, dtype=int)
        self.rand_idx = np.array(ridx, dtype=int)
        self.dist_ids = dist_ids
        self.Kr = len(ridx)
        self.Kf = len(fidx)
        # index masks aligned with the full attribute vector
        self.rvidx = np.zeros(len(names), dtype=bool)
        self.rvidx[self.rand_idx] = True
        self.rvdist = [self.randvars_dict[names[m]] for m in ridx]
        # estimation vector: [fixed | mu | log-sd]
        self.beta = np.zeros(self.Kf + 2 * self.Kr, dtype=float)

    # ------------------------------------------------------------------
    # Halton draws
    # ------------------------------------------------------------------
    def _halton_draws(self, n_draws):
        """Standard-normal Halton draws, shape (N, Kr, R), plus the underlying
        uniforms for the 'u' distribution."""
        n = self._n()
        eta = np.empty((n, self.Kr, n_draws), dtype=float)
        uni = np.empty((n, self.Kr, n_draws), dtype=float)
        for k in range(self.Kr):
            seq = _halton_seq(n * n_draws, prime=_PRIMES[k % len(_PRIMES)],
                              drop=100, shuffled=False)
            seq = np.clip(seq, 1e-10, 1.0 - 1e-10).reshape(n, n_draws)
            uni[:, k, :] = seq
            eta[:, k, :] = _ss.norm.ppf(seq)
        return eta, uni

    # ------------------------------------------------------------------
    # JAX simulated likelihood
    # ------------------------------------------------------------------
    @staticmethod
    def _jax_mrrm_negloglik(theta, D_jax, y_jax, eta_jax, uni_jax,
                            fixed_idx, rand_idx, dist_ids, avail_jax,
                            chunk=50, reg_pen=0.0, sd_pen=0.0):
        """Negative simulated log-likelihood.

        theta : (Mf + 2*Kr,) — [fixed | mu | log-sd]
        D_jax : (N, J, J, M) pairwise attribute diffs x[n,j,m]-x[n,i,m]
        y_jax : (N,) chosen alternative indices
        eta_jax / uni_jax : (N, Kr, R) normal / uniform draws
        """
        import jax.numpy as jnp
        from jax import lax
        import jax as _jax
        N, J, _, M = D_jax.shape
        R = eta_jax.shape[2]
        Mf = fixed_idx.shape[0]
        Kr = rand_idx.shape[0]

        b_fix = theta[:Mf]
        mu = theta[Mf:Mf + Kr]
        sd = jnp.exp(theta[Mf + Kr:Mf + 2 * Kr])

        # beta draws (N, M, R)
        B = jnp.zeros((N, M, R))
        if Mf > 0:
            B = B.at[:, fixed_idx, :].set(
                jnp.broadcast_to(b_fix[None, :, None], (N, Mf, R)))
        mus = mu[None, :, None]
        sds = sd[None, :, None]
        e = eta_jax
        u = uni_jax
        draws = jnp.zeros_like(e)
        for k in range(Kr):
            # NOTE: dist_ids[k] is a traced scalar inside jit — branch with
            # jnp.where, never a Python `if` (ambiguous truth value).
            d = dist_ids[k]
            b_n = mus[:, k, :] + sds[:, k, :] * e[:, k, :]
            b_ln = jnp.exp(b_n)
            b_tn = jnp.abs(b_n)
            b_u = mus[:, k, :] + sds[:, k, :] * (2.0 * u[:, k, :] - 1.0)
            tri = jnp.where(
                u[:, k, :] <= 0.5,
                jnp.sqrt(2.0 * u[:, k, :]) - 1.0,
                1.0 - jnp.sqrt(2.0 * (1.0 - u[:, k, :])),
            )
            b_t = mus[:, k, :] + sds[:, k, :] * tri
            bk = jnp.where(d == 0, b_n,
                   jnp.where(d == 1, b_ln,
                   jnp.where(d == 2, b_tn,
                   jnp.where(d == 3, b_u, b_t))))
            draws = draws.at[:, k, :].set(bk)
        B = B.at[:, rand_idx, :].set(draws)

        # pairwise regret per draw: softplus(beta * diff), summed over m.
        # Mask the diagonal (i == j) and, when availability is supplied, every
        # pair that contains an unavailable alternative. Masking only the row
        # probabilities would leave an unavailable alternative inside another
        # alternative's regret sum.
        mask2 = (1.0 - jnp.eye(J, dtype=B.dtype))
        if avail_jax is not None:
            available = (avail_jax > 0).astype(B.dtype)
            mask2 = mask2 * available[:, :, None] * available[:, None, :]
        n_chunks = R // chunk if (R >= chunk and R % chunk == 0) else 1
        cb = R // n_chunks

        def _chunk_probs(c):
            Bc = lax.dynamic_slice_in_dim(B, c * cb, cb, axis=2)  # (N,M,Cb)
            inner = _jax.nn.softplus(
                Bc[:, None, None, :, :] * D_jax[..., None])       # (N,J,J,M,Cb)
            pair = inner.sum(axis=3)                              # (N,J,J,Cb)
            reg = (pair * mask2[..., None]).sum(axis=2)           # (N,J,Cb)
            neg = -reg
            if avail_jax is not None:
                neg = jnp.where(avail_jax[:, :, None] > 0, neg, -jnp.inf)
            neg = neg - jnp.max(neg, axis=1, keepdims=True)
            eV = jnp.exp(neg)
            return eV / jnp.sum(eV, axis=1, keepdims=True)        # (N,J,Cb)

        import jax
        sums = jax.lax.map(_chunk_probs, jnp.arange(n_chunks))    # (C,N,J,Cb)
        prob = jnp.sum(sums, axis=(0, 3)) / float(R)              # (N,J)
        prob = jnp.clip(prob, 1e-300, 1.0)
        nll = -jnp.sum(jnp.log(prob[jnp.arange(N), y_jax]))
        if reg_pen > 0:
            nll = nll + reg_pen * jnp.sum(jnp.square(theta))
        if sd_pen > 0 and Kr > 0:
            _logsd = theta[Mf + Kr:Mf + 2 * Kr]
            nll = nll + sd_pen * jnp.sum(jnp.exp(2.0 * _logsd))
        return nll

    @staticmethod
    def _reject_shared_panels(panels, n_tasks, n_alts):
        """Raise when a panel holds more than one choice situation.

        The model has no panel integration: one draw vector is used for every
        situation, so a shared panel id changes nothing.  It must not be
        ignored, because the result would look like a panel fit.
        """
        p = np.asarray(panels).ravel()
        if p.size not in (n_tasks, n_tasks * n_alts):
            raise ValueError(
                f"panels has {p.size} entries for {n_tasks} choice situations "
                f"of {n_alts} alternatives; pass one id per situation or one "
                "per row")
        per_task = p if p.size == n_tasks else p.reshape(n_tasks, n_alts)[:, 0]
        _, tasks_per_panel = np.unique(per_task, return_counts=True)
        shared = int(np.sum(tasks_per_panel > 1))
        if shared:
            raise ValueError(
                "MixedRandomRegret does not integrate over panels: "
                f"{shared} panel(s) hold more than one choice situation, so "
                "the panel ids would be ignored. Pass panels=None to fit each "
                "situation on its own, or use MixedLogit for a panel model.")

    def _fit_jax(self, n_draws):
        import jax
        jax.config.update("jax_enable_x64", True)
        import jax.numpy as jnp

        X = np.asarray(self.X, dtype=np.float64)                  # (N,J,M)
        N, J, M = X.shape
        D = X[:, None, :, :] - X[:, :, None, :]                   # (N,J,J,M)
        eta, uni = self._halton_draws(n_draws)
        y = np.asarray(self.y, dtype=np.int32)
        avail = (np.asarray(self.avail, dtype=np.float64).reshape(N, J)
                 if self.avail is not None else None)

        D_jax = jnp.array(D)
        y_jax = jnp.array(y)
        eta_jax = jnp.array(eta)
        uni_jax = jnp.array(uni)
        f_jax = jnp.array(self.fixed_idx, dtype=jnp.int32)
        r_jax = jnp.array(self.rand_idx, dtype=jnp.int32)
        import numpy as _np
        d_jax = jnp.array(_np.array(self.dist_ids, dtype=_np.int32))
        a_jax = jnp.array(avail) if avail is not None else None

        @jax.jit
        def _neg_ll(t):
            return MixedRandomRegret._jax_mrrm_negloglik(
                t, D_jax, y_jax, eta_jax, uni_jax, f_jax, r_jax, d_jax, a_jax,
                reg_pen=float(getattr(self, 'reg_penalty', 0.0)),
                sd_pen=float(getattr(self, 'sd_penalty', 0.0)))

        _vg = jax.jit(jax.value_and_grad(_neg_ll))

        def _obj(th):
            v, g = _vg(jnp.array(th, dtype=jnp.float64))
            return float(v), np.array(g, dtype=np.float64)

        theta0 = np.zeros(self.Kf + 2 * self.Kr, dtype=float)
        res = minimize(_obj, theta0, jac=True, method='BFGS',
                       options={'maxiter': int(getattr(self, 'maxiter', 2000)),
                                'gtol': float(getattr(self, 'gtol', 1e-6)),
                                'disp': False})
        return res

    def _fit_scipy(self, n_draws):
        """Finite-difference fallback when JAX is unavailable/broken."""
        eta, uni = self._halton_draws(int(n_draws))

        # Use the same NumPy likelihood as post-processing. A second copy here
        # missed the pairwise availability mask and could diverge from the
        # reported objective.
        def _neg_ll(th):
            return self._neg_ll_numpy(
                th, eta=eta, uni=uni, penalties=True)

        theta0 = np.zeros(self.Kf + 2 * self.Kr, dtype=float)
        return minimize(_neg_ll, theta0, method='BFGS',
                        options={'maxiter': int(min(getattr(self, 'maxiter', 2000), 300)),
                                 'disp': False})

    # ------------------------------------------------------------------
    # fit
    # ------------------------------------------------------------------
    def fit(self, n_draws=100, **kwargs):
        """Maximum simulated likelihood over Halton draws."""
        self.n_draws = int(n_draws)
        self.fit_start_time = time()
        if self.Kr == 0:
            # No random coefficients: plain fixed-coefficient RRM. Call
            # RandomRegret.fit directly (NOT fit_jax: its fallback invokes
            # self.fit(), which would recurse back here via the MRO).
            return RandomRegret.fit(self)
        # Engine resolution: explicit model.engine wins, otherwise the global
        # default (SL_ENGINE env var or numba_engine.set_default_engine).
        try:
            try:
                from numba_engine import effective_engine as _mrrm_eff_eng
            except ImportError:
                from .numba_engine import effective_engine as _mrrm_eff_eng
            _mrrm_use_numba = (_mrrm_eff_eng(self) == 'numba')
        except Exception:
            _mrrm_use_numba = (getattr(self, 'engine', None) == 'numba')
        try:
            if _mrrm_use_numba:
                try:
                    from numba_rrm import fit_mrrm_numba
                except ImportError:
                    from .numba_rrm import fit_mrrm_numba
                res = fit_mrrm_numba(self, self.n_draws)
            else:
                res = self._fit_jax(self.n_draws)
        except Exception as e:
            print(f"[MixedRRM] numba/JAX fit failed ({e}); falling back to scipy finite-diff.")
            res = self._fit_scipy(self.n_draws)
        self.result = res
        self.beta = np.asarray(res.x, dtype=float)
        # Raw ``success`` is often False at a stationary point when BFGS
        # stops on precision loss; use the same evidence-based verdict as the
        # fixed-RRM estimator.
        try:
            from rrm import assess_convergence
        except ImportError:
            from .rrm import assess_convergence
        self.converged = bool(
            assess_convergence(res, n_obs=self._n())[0])
        # A new fit starts from a new theta-scale covariance.
        self._Hinv_theta = None
        self.Hinv = None
        self._post_process_mixed()

    def _post_process_mixed(self):
        theta = np.asarray(self.beta, dtype=float)
        # simulated loglik at the optimum (numpy path, deterministic draws)
        try:
            ll = -self._neg_ll_numpy(theta)
        except Exception:
            ll = float('-inf')
        self.loglik = float(ll)
        k = len(theta)
        n = max(self._n(), 1)
        self.aic = 2.0 * k - 2.0 * self.loglik
        self.bic = np.log(n) * k - 2.0 * self.loglik
        names = list(self._attr_names)
        fixed_names = [names[m] for m in self.fixed_idx] if self.Kf else []
        rand_names = [names[m] for m in self.rand_idx]
        self.coeff_names = (fixed_names + rand_names +
                            [f"sd.{v}" for v in rand_names])
        self.labels = np.array(self.coeff_names)
        hess_inv = getattr(self.result, 'hess_inv', None)
        try:
            cov = np.asarray(hess_inv, dtype=float)
            if (cov.shape != (theta.size, theta.size)
                    or not np.all(np.isfinite(cov))):
                raise ValueError("hess_inv is not a finite square matrix")
            # Store the covariance on theta scale.  A real fit used to leave
            # self.Hinv unset, so cov_params() failed after fit().
            self._Hinv_theta = cov.copy()
            self.Hinv = cov.copy()
            se = np.sqrt(np.clip(np.diag(cov), 1e-30, None))
        except Exception:
            se = np.full(len(theta), np.nan)
        # ``theta`` carries the log-sd.  A reader of ``sd.<var>`` wants the
        # standard deviation itself, so report exp(log-sd); its error moves
        # with it (delta method: se(g) = g * se(log g)).  Reporting theta here
        # printed a negative standard deviation whenever the log-sd was below
        # zero, which MixedLogit never does.
        est = theta.copy()
        err = np.asarray(se, dtype=float).copy()
        if self.Kr:
            sd_slice = slice(self.Kf + self.Kr, self.Kf + 2 * self.Kr)
            scale = np.exp(theta[sd_slice])
            est[sd_slice] = scale
            err[sd_slice] = scale * err[sd_slice]
            # The same move applies to the covariance, or ``cov_params()``
            # would label a log-sd variance with an sd name.  With
            # J = diag(exp) on the sd rows, Cov(est) = J Cov(theta) J.
            # Scale the theta-scale matrix kept in ``_Hinv_theta``, so a
            # second call does not put the scale on the sd rows twice.
            # ``fit`` clears that copy for every new fit.
            Hinv = getattr(self, 'Hinv', None)
            if Hinv is not None:
                base = getattr(self, '_Hinv_theta', None)
                if base is None:
                    base = np.asarray(Hinv, dtype=float).copy()
                    self._Hinv_theta = base
                if base.shape == (theta.size, theta.size):
                    jac = np.ones(theta.size)
                    jac[sd_slice] = scale
                    self.Hinv = jac[:, None] * base * jac[None, :]
        self.coeff_est = est
        self.stderr = err
        with np.errstate(divide='ignore', invalid='ignore'):
            z = np.where(err > 1e-30, est / np.where(err <= 1e-30, 1.0, err), np.nan)
            self.zvalues = z
            self.pvalues = 2.0 * (1.0 - _ss.norm.cdf(np.abs(np.where(np.isfinite(z), z, 0.0))))
            self.pvalues = np.where(np.isfinite(z), self.pvalues, np.nan)
        self.signif_lb = est - 1.96 * err
        self.signif_ub = est + 1.96 * err
        self.prob = self._sim_probs_numpy(theta)
        self.estim_time_sec = time() - self.fit_start_time

    # -- numpy likelihood pieces reused by post-processing ----------------
    def _beta_numpy(self, theta, eta, uni):
        n_draws = eta.shape[2]
        N, M = self._n(), len(self._attr_names)
        B = np.zeros((N, M, n_draws))
        if self.Kf:
            B[:, self.fixed_idx, :] = theta[:self.Kf][None, :, None]
        mu = theta[self.Kf:self.Kf + self.Kr][None, :, None]
        sd = np.exp(theta[self.Kf + self.Kr:self.Kf + 2 * self.Kr])[None, :, None]
        for k in range(self.Kr):
            d = self.dist_ids[k]
            if d == 0:
                B[:, self.rand_idx[k], :] = mu[:, k, :] + sd[:, k, :] * eta[:, k, :]
            elif d == 1:
                B[:, self.rand_idx[k], :] = np.exp(mu[:, k, :] + sd[:, k, :] * eta[:, k, :])
            elif d == 2:
                B[:, self.rand_idx[k], :] = np.abs(mu[:, k, :] + sd[:, k, :] * eta[:, k, :])
            elif d == 3:
                B[:, self.rand_idx[k], :] = (
                    mu[:, k, :] + sd[:, k, :] * (2 * uni[:, k, :] - 1))
            else:  # triangular on [-1, 1], inverse CDF of the uniform draw
                u = uni[:, k, :]
                tri = np.where(
                    u <= 0.5,
                    np.sqrt(2 * np.clip(u, 0.0, 1.0)) - 1,
                    1 - np.sqrt(2 * np.clip(1.0 - u, 0.0, 1.0)),
                )
                B[:, self.rand_idx[k], :] = mu[:, k, :] + sd[:, k, :] * tri
        return B

    def _sim_probs_numpy(self, theta, eta=None, uni=None):
        X = np.asarray(self.X, dtype=float)
        N, J, M = X.shape
        D = X[:, None, :, :] - X[:, :, None, :]
        if eta is None or uni is None:
            eta, uni = self._halton_draws(self.n_draws)
        B = self._beta_numpy(theta, eta, uni)
        inner = np.log1p(np.exp(np.clip(B[:, None, None, :, :] * D[..., None], -700, 700)))
        mask = 1.0 - np.eye(J)[None, :, :]
        avail = None
        if self.avail is not None:
            avail = np.asarray(self.avail, dtype=float).reshape(N, J)
            available = (avail > 0).astype(float)
            mask = mask * available[:, :, None] * available[:, None, :]
        reg = (inner.sum(axis=3) * mask[..., None]).sum(axis=2)
        neg = -reg
        if avail is not None:
            neg = np.where(avail[:, :, None] > 0, neg, -np.inf)
        neg = neg - np.max(neg, axis=1, keepdims=True)
        eV = np.exp(neg)
        prob = eV / np.sum(eV, axis=1, keepdims=True)
        return prob.mean(axis=2)

    def _neg_ll_numpy(self, theta, eta=None, uni=None, penalties=False):
        theta = np.asarray(theta, dtype=float)
        sim = self._sim_probs_numpy(theta, eta=eta, uni=uni)
        y = np.asarray(self.y, dtype=int)
        nll = -np.sum(np.log(np.clip(
            sim[np.arange(self._n()), y], 1e-300, 1.0)))
        if penalties:
            _rp = float(getattr(self, 'reg_penalty', 0.0))
            if _rp > 0:
                nll = nll + _rp * float(np.sum(np.square(theta)))
            _sp = float(getattr(self, 'sd_penalty', 0.0))
            if _sp > 0 and self.Kr > 0:
                _lsd = theta[self.Kf + self.Kr:self.Kf + 2 * self.Kr]
                nll = nll + _sp * float(np.sum(np.exp(2.0 * _lsd)))
        return nll

    # NOTE: single-beta regret helpers (get_regret / compute_regrets /
    # compute_probability) are intentionally inherited from RandomRegret, NOT
    # overridden: the fixed-coefficient fit path (Kr == 0 delegation) and the
    # gradient code call them with 1D beta vectors.  An earlier version of this
    # class shadowed them with per-draw (2D) variants, which broke Kr == 0
    # fits with "too many indices" errors.

    # ------------------------------------------------------------------
    # prediction / reporting (theta-aware)
    # ------------------------------------------------------------------
    def predict_proba(self, X=None, avail=None):
        """Simulated choice probabilities at the fitted theta.

        Only in-sample prediction (``X=None``) is supported: out-of-sample
        prediction would need draws for unseen individuals.
        """
        if X is not None:
            raise NotImplementedError(
                "MixedRandomRegret.predict_proba supports in-sample (X=None) "
                "only; refit or simulate manually for new data.")
        return np.asarray(getattr(self, 'prob', None))

    def report(self):
        print("=" * 100)
        print("Method: MixedRRM (simulated ML over Halton draws)")
        print(f"Log-Likelihood: {self.loglik:.6f}")
        print(f"AIC: {self.aic:.6f}")
        print(f"BIC: {self.bic:.6f}")
        print("=" * 100)
        print("{:>28} {:>12} {:>12} {:>12} {:>12}".format(
            "Coeff", "Estimate", "Std.Err.", "z-val", "p-val"))
        print("-" * 100)
        for m, name in enumerate(self.coeff_names):
            line = ("{:>28} {:>12.6f} {:>12.6f} {:>12.6f} {:>12.6f}".format(
                str(name)[:28], float(self.coeff_est[m]),
                float(self.stderr[m]), float(self.zvalues[m]),
                float(self.pvalues[m])))
            if self.pvalues[m] < 0.05:
                line += " (*)"
            print(line)
        print("=" * 100)
