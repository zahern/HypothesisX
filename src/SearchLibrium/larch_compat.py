"""Larch 6 compatibility patches, shipped with SearchLibrium.

Promoted from the SEQ activity-based pipeline (``larch_patches.py`` in
``Z:/test_runs_tours/code/``) so tour scripts, stage models and the new
:mod:`SearchLibrium.larch_models` wrappers share one maintained copy::

    from SearchLibrium.larch_compat import apply_larch_patches
    apply_larch_patches()

What it fixes (see original module docstring for the full story):

1. **Ridge-aware parameter covariance.** Larch's
   ``calculate_parameter_covariance`` differentiates the *pure*
   log-likelihood, so it cannot see the elastic-net/ridge penalty applied
   during estimation — any collinear/flat direction keeps ~0 curvature,
   producing singular Hessians and NaN standard errors. This adds the
   quadratic penalty's second derivative (``2·α·(1−l1_ratio)·w`` on the
   free-parameter diagonal) using the exact spec stashed on the model by
   :class:`SearchLibrium.regularization.elasticnet_objective` (legacy
   ``_larch_reg_*`` attributes from the tour pipeline are honoured too).
2. **Version guard** — the DataTree/sharrow/logsums APIs target Larch 6.0;
   other versions raise an explicit error before patching.
3. **Logsums signature shim** — legacy ``logsums(datatree=...)`` (Larch 5)
   calls transparently attach the tree on Larch 6.
4. **``pf`` inference sync** — writes ridge-aware ``std_err`` / ``t_stat``
   (``value / se``, not the inverted historic form) / ``p_value`` into the
   parameter frame, served through a ``pf`` property shim.
5. **Numba engine graph-None rebuild guards** (promoted 2026-11-11;
   HPC-validated in probe jobs ``lc_graphfix_probe`` / ``lc_classdt_probe``).
   Larch 6.0.x rebuilds fixed/work arrays from graph slots on every
   unmangle/reflow; a graph-less (datatreeless) sub-model — e.g. the class
   membership model whenever upstream wiring skips it — died with
   ``AttributeError "'NoneType' object has no attribute
   'node_slot_arrays'"`` the moment anyone reassigns or reads its dataset.
   Both rebuilds now no-op when ``graph is None``.
6. **LatentClass membership datatree wiring for tree inputs** (promoted
   2026-11-11; same probe lineage). Stock larch auto-wires the class
   membership model's datatree/graph ONLY when ``datatree`` is a Dataset;
   every tree-shaped input (exactly what the production Stage-5 pipeline
   passes) took no branch, so the membership model stayed datatreeless and
   the first ``loglike()`` died inside ``LatentClass.jax_probability``.
   The patch mirrors the Dataset-branch wiring for non-Dataset inputs by
   handing the membership model a minimal flat class dataset (case × K
   altids). Canary-gated: deactivates itself once upstream larch wires
   membership for DataTree inputs natively.
7. **Numba ``d_logloss`` drops the last case.** Its ``stop_case=-1`` default
   slices off the final observation, so SLSQP/BFGS follow a gradient that does
   not match the objective and report success short of the maximum (gradient
   entries near 1 on a 600-case MNL). The patch asks for every case.

Idempotent and a safe no-op when larch is not installed. Patches 5 and 6 share
the marker attributes ``_graph_none_guard`` / ``_qut_membership_wiring``
with the tour pipeline's own ``larch_patches.py``, so applying either copy
first makes the other a no-op (no double wrapping).

Upstream issue candidates and removal conditions
-----------------------------------------------
Every workaround above is catalogued in :data:`UPSTREAM_WORKAROUNDS` with the
upstream defect it covers and the observable condition under which it can be
deleted. The catalogue is data, not prose: ``tests/test_larch_compat.py``
asserts that every marker :func:`apply_larch_patches` installs has an entry,
and that every entry states both a candidate and a removal condition, so a new
patch cannot land without an exit plan.

**File upstream first:** patch 7 (``_full_gradient``), which silently returns
wrong estimates, then patches 5 and 6 (``_graph_none_guard``,
``_qut_membership_wiring``), which fail loudly. All three reproduce on stock
larch with no SearchLibrium code in the picture. Patches 1-4 depend on SearchLibrium's own ridge
objective or are call-compatibility shims, so they are ours to retire.

**Removal order:** the ridge pair (``_ridge_patched``) and the two ``pf``
shims (``_cov_sync``, ``_enriched_shim``) are one unit - they only come out
together. The graph guard and the membership wiring are independent and
each has its own trigger. The ``logsums`` shim is independent of larch
entirely.
"""

from __future__ import annotations

import logging
import os
import re
from typing import NamedTuple, Tuple

import numpy as np

logger = logging.getLogger(__name__)

_APPLIED = False


class UpstreamWorkaround(NamedTuple):
    """One compatibility workaround: what it covers and how it goes away.

    ``marker`` is the attribute stamped on the patched object. The regression
    tests use it to prove that every marker :func:`apply_larch_patches`
    installs has an entry here, so a new patch cannot be added without naming
    the upstream defect and the condition under which it can be deleted.
    """

    key: str
    marker: str
    target: str
    upstream_issue: str
    removal_condition: str
    #: True when the patch may legitimately be absent: it is canary-gated and
    #: retires itself once upstream fixes the defect, so a missing marker is
    #: the expected end state rather than a regression.
    optional: bool = False


#: Catalogue of every workaround below: the upstream defect it covers and the
#: observable condition under which the patch can be removed. Kept as data
#: (not prose) so ``tests/test_larch_compat.py`` can assert that the code and
#: the documentation do not drift apart.
UPSTREAM_WORKAROUNDS: Tuple[UpstreamWorkaround, ...] = (
    UpstreamWorkaround(
        key="graph_none_rebuild_guards",
        marker="_graph_none_guard",
        target="NumbaModel._rebuild_fixed_arrays / _rebuild_work_arrays",
        upstream_issue=(
            "larch 6.0.x rebuilds fixed/work arrays from graph slots on every "
            "unmangle/reflow, so a graphless (datatreeless) sub-model dies "
            "with AttributeError: 'NoneType' object has no attribute "
            "'node_slot_arrays'. Candidate report: 'NumbaModel rebuilds raise "
            "on a graphless sub-model'; stock-larch repro is "
            "larch.Model() (no dataset) followed by "
            "_rebuild_fixed_arrays()."
        ),
        removal_condition=(
            "Remove when larch no-ops both rebuilds for graph is None. Check "
            "by disabling the patch: if a bare larch.Model() survives "
            "_rebuild_fixed_arrays() and "
            "_rebuild_work_arrays(on_missing_data=...), the guard is dead "
            "weight (see "
            "test_graph_none_rebuild_guards_installed)."
        ),
    ),
    UpstreamWorkaround(
        key="latent_class_membership_wiring",
        marker="_qut_membership_wiring",
        target="larch.LatentClass.__init__",
        optional=True,
        upstream_issue=(
            "larch 6.0.x wires class_membership_model.datatree only when "
            "datatree is a Dataset; every DataTree input takes no branch, so "
            "the membership model stays datatreeless and the first loglike() "
            "dies inside LatentClass.jax_probability with 'NoneType' object "
            "has no attribute 'av'. Candidate report: 'LatentClass ignores "
            "DataTree input when wiring the membership model'."
        ),
        removal_condition=(
            "Already canary-gated: _lc_membership_needs_wiring() deactivates "
            "the patch as soon as stock larch leaves "
            "class_membership_model.datatree non-None for a DataTree input. "
            "Delete the patch and its canary once a supported larch release "
            "makes that canary return False."
        ),
    ),
    UpstreamWorkaround(
        key="numba_d_logloss_all_cases",
        marker="_full_gradient",
        target="NumbaModel.d_logloss",
        optional=True,
        upstream_issue=(
            "larch 6.0.46 NumbaModel.d_logloss defaults to stop_case=-1, a "
            "slice that drops the last case, while logloss uses every case. "
            "Optimizers therefore follow an inconsistent gradient and stop "
            "short of the maximum. Candidate report: 'd_logloss omits the "
            "last case'; compare d_logloss(x) with "
            "-d_loglike(x)/total_weight() on any numba model."
        ),
        removal_condition=(
            "Already gated on the stop_case=-1 default: the patch is skipped "
            "once upstream changes it. Delete it when every supported larch "
            "release has d_logloss(x) == -d_loglike(x)/total_weight() "
            "unpatched."
        ),
    ),
    UpstreamWorkaround(
        key="ridge_aware_d2_loglike",
        marker="_ridge_patched",
        target="NumbaModel.d2_loglike",
        upstream_issue=(
            "larch differentiates the pure log-likelihood, so an "
            "elastic-net/ridge penalty applied during estimation is invisible "
            "to the Hessian: collinear directions keep ~0 curvature and the "
            "covariance goes singular (NaN standard errors). Candidate "
            "report: 'second derivatives ignore the estimation objective's "
            "penalty'."
        ),
        removal_condition=(
            "Remove when d2_loglike accepts the estimation objective, or a "
            "documented penalty-curvature hook, so the "
            "2*alpha*(1-l1_ratio)*w diagonal no longer has to be added by "
            "hand (_penalty_diag)."
        ),
    ),
    UpstreamWorkaround(
        key="ridge_aware_jax_param_cov",
        marker="_ridge_patched",
        target="larch.model.jaxmodel.Model.jax_param_cov",
        upstream_issue=(
            "Same upstream cause as ridge_aware_d2_loglike, on the JAX "
            "engine: jax_param_cov inverts the unpenalised information matrix, "
            "so ridge-regularised fits report standard errors that ignore the "
            "penalty."
        ),
        removal_condition=(
            "Remove together with ridge_aware_d2_loglike, once the JAX "
            "covariance path sees the penalty curvature natively."
        ),
    ),
    UpstreamWorkaround(
        key="logsums_datatree_shim",
        marker="_datatree_shim",
        target="NumbaModel.logsums / JaxModel.logsums",
        upstream_issue=(
            "Not an upstream bug: larch 6 moved the tree from the call "
            "argument onto the model, so legacy logsums(datatree=...) calls "
            "(the larch 5 signature) raise TypeError. The shim attaches the "
            "tree and re-mangles before delegating."
        ),
        removal_condition=(
            "Remove when no caller passes datatree= to logsums. Grep for "
            "'logsums(' across src/, scripts/ and the tour/HPC pipelines; "
            "delete the shim once every call site uses the larch 6 signature."
        ),
    ),
    UpstreamWorkaround(
        key="pf_covariance_sync",
        marker="_cov_sync",
        target="NumbaModel/JaxModel.calculate_parameter_covariance",
        upstream_issue=(
            "Not an upstream bug: larch's parameter frame carries the "
            "historical inverted t_stat form and no ridge-aware standard "
            "errors, so the covariance results have to be written back into pf "
            "as std_err / t_stat (value/se) / p_value after estimation."
        ),
        removal_condition=(
            "Remove together with the two ridge patches, and only once "
            "larch's own pf already reports std_err, t_stat as value/se and "
            "p_value without enrichment."
        ),
    ),
    UpstreamWorkaround(
        key="pf_enriched_frame",
        marker="_enriched_shim",
        target="NumbaModel.pf / JaxModel.pf (property)",
        upstream_issue=(
            "Not an upstream bug: exposes the frame produced by "
            "pf_covariance_sync. Deliberately fail-safe - it only returns the "
            "enriched frame when the values match larch's own to 1e-9, so a "
            "stale frame can never mask the real parameter table."
        ),
        removal_condition=(
            "Remove with pf_covariance_sync once larch's own pf carries the "
            "inference columns; the shim has nothing left to expose."
        ),
    ),
)


def _check_larch_version(larch):
    """Reject Larch versions the adapters were not written for."""
    version = str(getattr(larch, "__version__", "unknown"))
    if not re.match(r"^6\.0(?:\.|$)", version):
        raise RuntimeError(
            f"SearchLibrium's Larch adapters require Larch 6.0.x; found {version!r}")


def _reg_terms(model):
    """Penalty spec stashed by elasticnet_objective (with env defaults)."""
    alpha = float(getattr(model, "_sl_reg_alpha",
                          getattr(model, "_larch_reg_alpha",
                                  os.environ.get("SL_REG_ALPHA",
                                                 os.environ.get("GA_L1_L2_ALPHA", "1e-3")))))
    l1_ratio = float(getattr(model, "_sl_reg_l1_ratio",
                             getattr(model, "_larch_reg_l1_ratio",
                                     os.environ.get("SL_REG_L1_RATIO",
                                                    os.environ.get("GA_L1_RATIO", "0.5")))))
    ref = getattr(model, "_sl_reg_ref", getattr(model, "_larch_reg_ref", None))
    w = getattr(model, "_sl_reg_w", getattr(model, "_larch_reg_w", None))
    return alpha, l1_ratio, ref, w


def _penalty_diag(model, n):
    """Diagonal of d²/dβ² of the quadratic elastic-net term, scaled into the
    TOTAL log-likelihood space (logloss penalty × total_weight) to match the
    sign/scale conventions of ``d2_loglike`` / ``jax_param_cov``."""
    alpha, l1_ratio, _ref, w = _reg_terms(model)
    try:
        tw = float(model.total_weight())
    except Exception:  # noqa: BLE001
        tw = 1.0
    if not np.isfinite(tw) or tw <= 0:
        tw = 1.0
    diag = np.full(n, 2.0 * alpha * max(0.0, (1.0 - l1_ratio)) * tw, dtype=float)
    if w is not None and len(w) == n:
        diag *= np.asarray(w, dtype=float)
    hf = getattr(model, "pholdfast", None)
    if hf is not None:
        hf = np.asarray(hf, dtype=bool)
        if hf.shape == (n,):
            diag[hf] = 0.0
    return diag


def apply_larch_patches() -> bool:
    """Apply all Larch compatibility patches (idempotent).

    Returns True when larch was importable (patches applied or already
    present), False when larch is missing (clean no-op). Unsupported Larch
    versions raise RuntimeError.
    """
    global _APPLIED
    try:
        from .jax_utils import ensure_jax_environment
    except ImportError:
        from jax_utils import ensure_jax_environment
    ensure_jax_environment()
    try:
        import larch  # noqa: F401
    except ImportError:
        logger.debug("larch_compat: larch not installed — skipping patches")
        return False
    _check_larch_version(larch)
    if _APPLIED:
        return True

    # ── numba engine: d_logloss must cover every case ────────────────
    def _patch_d_logloss(cls):
        import functools
        import inspect

        orig = cls.d_logloss
        if getattr(orig, "_full_gradient", False):
            return
        stop = inspect.signature(orig).parameters.get("stop_case")
        if stop is None or stop.default != -1:
            return  # fixed upstream

        @functools.wraps(orig)
        def d_logloss(self, x=None, start_case=None, stop_case=None,
                      step_case=None, **kwargs):
            return orig(self, x, start_case=start_case, stop_case=stop_case,
                        step_case=step_case, **kwargs)

        d_logloss._full_gradient = True
        cls.d_logloss = d_logloss

    try:
        from larch.model.numbamodel import NumbaModel as _NumbaModel
        _patch_d_logloss(_NumbaModel)
    except Exception as e:  # noqa: BLE001
        logger.debug("larch_compat: d_logloss patch skipped (%s)", e)

    # ── numba engine: ridge-aware d2_loglike ─────────────────────────
    try:
        from larch.model.numbamodel import NumbaModel
    except Exception as e:  # noqa: BLE001
        NumbaModel = None
        logger.debug("larch_compat: NumbaModel unavailable (%s)", e)

    if NumbaModel is not None and hasattr(NumbaModel, "d2_loglike") \
            and not getattr(NumbaModel.d2_loglike, "_ridge_patched", False):
        _orig_d2 = NumbaModel.d2_loglike

        def _d2_loglike_ridge(self, pvals=None, *args, **kwargs):
            hess = _orig_d2(self, pvals, *args, **kwargs)
            try:
                hess = np.asarray(hess, dtype=float)
                lift = _penalty_diag(self, hess.shape[0])
                if lift.any():
                    hess = hess - lift
                return hess
            except Exception:  # noqa: BLE001
                return hess

        _d2_loglike_ridge._ridge_patched = True
        NumbaModel.d2_loglike = _d2_loglike_ridge
        logger.info("larch_compat: NumbaModel.d2_loglike → ridge-aware")

    # ── jax engine: ridge-aware jax_param_cov ────────────────────────
    try:
        from larch.model.jaxmodel import Model as JaxModel
    except Exception as e:  # noqa: BLE001
        JaxModel = None
        logger.debug("larch_compat: jax Model unavailable (%s)", e)

    if JaxModel is not None and hasattr(JaxModel, "jax_param_cov") \
            and not getattr(JaxModel.jax_param_cov, "_ridge_patched", False):
        _orig_jpc = JaxModel.jax_param_cov

        def _jax_param_cov_ridge(self, pvals=None, *args, **kwargs):
            se, hess, ihess = _orig_jpc(self, pvals, *args, **kwargs)
            try:
                hess = np.asarray(hess, dtype=float).copy()
                lift = _penalty_diag(self, hess.shape[0])
                if lift.any():
                    hess = hess + lift  # information-matrix convention
                ihess = np.linalg.pinv(hess)
                se = np.sqrt(np.clip(np.diag(ihess), 0.0, None))
            except Exception:  # noqa: BLE001
                pass
            return se, hess, ihess

        _jax_param_cov_ridge._ridge_patched = True
        JaxModel.jax_param_cov = _jax_param_cov_ridge
        logger.info("larch_compat: jax_param_cov → ridge-aware")

    # ── logsums signature shim (Larch 5 → 6 API change) ──────────────
    def _logsums_shim(orig):
        import functools

        @functools.wraps(orig)
        def wrapper(self, x=None, *, datatree=None, **kwargs):
            if datatree is not None:
                self.datatree = datatree
                try:
                    self.mangle()
                    self.unmangle()
                except Exception:  # noqa: BLE001
                    pass
                x = None
            return orig(self, x, **kwargs)
        wrapper._datatree_shim = True
        return wrapper

    for _cls in (NumbaModel, JaxModel):
        if _cls is not None and hasattr(_cls, "logsums") \
                and not getattr(_cls.logsums, "_datatree_shim", False):
            setattr(_cls, "logsums", _logsums_shim(_cls.logsums))
            logger.info("larch_compat: %s.logsums → datatree shim", _cls.__name__)

    # ── sync covariance results into pf (std_err / t_stat / p_value) ─
    def _cov_sync_shim(orig):
        import functools

        @functools.wraps(orig)
        def wrapper(self, *args, **kwargs):
            result = orig(self, *args, **kwargs)
            try:
                import pandas as _pd
                from scipy.stats import norm as _norm
                se = getattr(self, "pstderr", None)
                if se is None:
                    return result
                se = np.asarray(se, dtype=float)
                names = list(self.pnames)[:len(se)]
                se_s = _pd.Series(se, index=names)
                with np.errstate(divide="ignore", invalid="ignore"):
                    t = _pd.Series(
                        np.asarray(self.pf["value"], dtype=float)[:len(se)],
                        index=names) / se_s.replace(0.0, np.nan)
                t = t.fillna(0.0)
                pv = 2.0 * _norm.sf(np.abs(t.to_numpy()))
                enriched = _pd.DataFrame({
                    "value": _pd.Series(np.asarray(self.pf["value"], dtype=float)[:len(se)],
                                        index=names),
                    "std_err": se_s, "t_stat": t, "p_value": _pd.Series(pv, index=names),
                })
                try:
                    _bpf = self.pf
                    for _fc in ('holdfast', 'minimum', 'maximum'):
                        if _fc in getattr(_bpf, 'columns', ()):
                            enriched[_fc] = _bpf[_fc].reindex(enriched.index)
                except Exception:
                    pass
                self._inference_pf = enriched
            except Exception as _e:  # noqa: BLE001
                logger.debug("larch_compat: pf covariance sync skipped: %s", _e)
            return result
        wrapper._cov_sync = True
        return wrapper

    for _cls in (NumbaModel, JaxModel):
        if _cls is not None and hasattr(_cls, "calculate_parameter_covariance") \
                and not getattr(_cls.calculate_parameter_covariance, "_cov_sync", False):
            setattr(_cls, "calculate_parameter_covariance",
                    _cov_sync_shim(_cls.calculate_parameter_covariance))
            logger.info("larch_compat: %s.calculate_parameter_covariance → pf sync",
                        _cls.__name__)

    # ── pf property shim ─────────────────────────────────────────────
    def _install_pf_shim(cls):
        if getattr(cls.pf.fget, "_enriched_shim", False):
            return
        base_fget = cls.pf.fget

        def fget2(self):
            base = base_fget(self)
            enr = getattr(self, "_inference_pf", None)
            if enr is not None:
                try:
                    if (len(enr) == len(base)
                            and {"std_err", "t_stat", "p_value"} <= set(enr.columns)
                            and not {"std_err"} <= set(base.columns)
                            and np.allclose(
                                np.asarray(enr["value"], dtype=float),
                                np.asarray(base["value"], dtype=float),
                                atol=1e-9, equal_nan=True)):
                        return enr
                except Exception:  # noqa: BLE001
                    pass
            return base

        orig_prop = cls.pf
        pf = property(fget2, orig_prop.__set__, doc=orig_prop.__doc__)
        pf.fget._enriched_shim = True
        try:
            cls.pf = pf
            logger.info("larch_compat: %s.pf → enriched-frame shim", cls.__name__)
        except Exception as e:  # noqa: BLE001
            logger.debug("larch_compat: pf shim skipped for %s: %s", cls.__name__, e)

    for _cls in (NumbaModel, JaxModel):
        if _cls is not None:
            _install_pf_shim(_cls)

    # ── numba engine: graph-None rebuild guards ──────────────────────
    # Larch 6.0.x rebuilds fixed/work arrays from graph slots on every
    # unmangle/reflow; a graph-less (datatreeless) sub-model therefore dies
    # with AttributeError "'NoneType' object has no attribute
    # 'node_slot_arrays'" the moment anyone reassigns or reads its dataset
    # (first surfaced as the stage-5 LCCM arm's anonymous -1e9 GA sentinel).
    # Guard both rebuilds to a no-op when graph is None: a graphless model has
    # no slots to rebuild FROM, and its evaluation path (flow folds) does not
    # take them from there. Idempotent via the _graph_none_guard marker,
    # shared with the tour pipeline's larch_patches.py.
    try:
        from larch.model import numbamodel as _nbm_g
    except Exception as _e_g:  # noqa: BLE001
        _nbm_g = None
        logger.debug("larch_compat: numbamodel unavailable (%s)", _e_g)
    if _nbm_g is not None:
        for _gname in ("_rebuild_fixed_arrays", "_rebuild_work_arrays"):
            _gorig = getattr(_nbm_g.NumbaModel, _gname, None)
            if _gorig is None or getattr(_gorig, "_graph_none_guard", False):
                continue

            def _graph_guarded(orig, _nm):
                # Forward *args/**kwargs: larch calls
                # _rebuild_work_arrays(on_missing_data=...), and dropping that
                # keyword raises TypeError before the graph guard is reached.
                def _impl(self, *args, **kwargs):
                    if getattr(self, "graph", None) is None:
                        logger.debug(
                            "larch_compat: %s skipped for graphless %s",
                            _nm, type(self).__name__)
                        return
                    return orig(self, *args, **kwargs)
                _impl._graph_none_guard = True
                return _impl

            setattr(_nbm_g.NumbaModel, _gname, _graph_guarded(_gorig, _gname))
            logger.info("larch_compat: NumbaModel.%s → graph-None guard", _gname)

    # ── LatentClass: membership-model datatree wiring for tree inputs ──
    # Larch 6.0.x LatentClass.__init__ auto-wires the class-membership
    # model's datatree/graph ONLY when ``datatree`` is a Dataset (the
    # no-groupid ``set_altids`` branch). Every tree-shaped input — exactly
    # what the production Stage-5 pipeline passes — takes NO branch, so the
    # membership model stays datatreeless: graph None, _data_arrays None,
    # and the first loglike() dies inside LatentClass.jax_probability with
    # "'NoneType' object has no attribute 'av'" (pre-guard form:
    # 'node_slot_arrays'; validated 2026-11-10 via HPC probes
    # lc_graphfix_probe / lc_classdt_probe). Reference arms converge only
    # because they pass a flat Dataset.
    #
    # The patch mirrors the no-groupid wiring for non-Dataset inputs by
    # handing the membership model a minimal flat class dataset
    # (case × K altids) — the intercept-only membership used by the
    # pipeline needs nothing more, larch builds the membership graph from
    # these altids, and reflow overwrites classmodel.dataset with the
    # derived class data anyway. Covariate plumbing stays the caller's
    # business, as in stock larch. Canary-gated: deactivates itself once
    # upstream larch wires membership for DataTree inputs natively.
    def _lc_membership_needs_wiring():
        import pandas as _pd_lc
        from larch.dataset import DataTree as _DT, Dataset as _DS
        try:
            _d = _pd_lc.DataFrame(
                {"case": ["a", "a", "b", "b"], "alt": [1, 2, 1, 2],
                 "ch": [1.0, 0.0, 0.0, 1.0]}
            ).set_index(["case", "alt"])
            dto = _DS.construct.from_idca(_d, fill_missing=0.0)
            _cm = larch.Model()                    # membership model
            _ch = larch.Model()                    # single class
            _ch.utility_co[2] = larch.P("g") * 1.0
            _lc = larch.LatentClass(_cm, {1: _ch}, datatree=_DT(main=dto))
            return getattr(_lc.class_membership_model, "datatree",
                           None) is None
        except Exception as _e_c:  # noqa: BLE001
            logger.debug("larch_compat: LC membership canary failed (%r) "
                         "— assuming wiring needed", _e_c)
            return True

    if _lc_membership_needs_wiring():
        from larch.dataset import DataTree as _DT_w, Dataset as _DS_w
        _LC_cls = larch.LatentClass
        _lc_orig_init = _LC_cls.__init__
        if not getattr(_lc_orig_init, "_qut_membership_wiring", False):

            def _lc_wired_init(self, classmodel, choicemodels,
                               datatree=None, **kw):
                if (classmodel.datatree is None and datatree is not None
                        and not isinstance(datatree, _DS_w)):
                    if kw.get("groupid") is not None:
                        raise ValueError(
                            "Larch DataTree panel inputs require an explicitly "
                            "wired class-membership model")
                    try:
                        _keys = sorted(choicemodels.keys())
                        _rid = datatree.root_dataset
                        _case_ids = np.asarray(_rid[_rid.dc.CASEID].values)
                        import pandas as _pd_lc2
                        _ca = _pd_lc2.DataFrame({
                            "case_id": np.repeat(_case_ids, len(_keys)),
                            "_altid_": np.tile(
                                np.asarray(_keys, dtype=np.int64), len(_case_ids)),
                        }).set_index(["case_id", "_altid_"])
                        classmodel.datatree = _DS_w.construct.from_idca(
                            _ca, fill_missing=0.0)
                        logger.info(
                            "larch_compat: LatentClass membership datatree "
                            "wired for %s input (%d classes)",
                            type(datatree).__name__, len(_keys))
                    except Exception as _e_mw:
                        raise ValueError(
                            "Unable to wire Larch class membership from the "
                            "DataTree case coordinate") from _e_mw
                return _lc_orig_init(self, classmodel, choicemodels,
                                     datatree=datatree, **kw)

            _lc_wired_init._qut_membership_wiring = True
            _LC_cls.__init__ = _lc_wired_init
            logger.info("larch_compat: LatentClass.__init__ → membership "
                        "datatree wiring for tree inputs")

    _APPLIED = True
    logger.info("larch_compat: applied")
    return True


# Backwards-compatible alias for tour scripts migrating off larch_patches.
def apply() -> bool:
    """Alias for :func:`apply_larch_patches`."""
    return apply_larch_patches()


__all__ = ["apply_larch_patches", "apply", "UPSTREAM_WORKAROUNDS",
           "UpstreamWorkaround"]
