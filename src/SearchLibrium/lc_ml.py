"""Machine-learning guided latent-class segmentation for SearchLibrium.

This module implements the two-stage workflow that is usually described as
"use ML to uncover the class-membership model, then let SearchLibrium search
within each class":

1. ``fit_latent_classes`` estimates a latent-class choice model (EM) on a
   long-format choice dataset.  The resulting posterior class probabilities
   define behaviourally distinct segments without imposing a membership
   equation.
2. ``discover_membership`` treats the posterior class labels as a supervised
   target and fits an out-of-the-box classifier (Extra Trees by default) to
   person/household covariates.  Cross-validated AUC / accuracy quantify how
   predictable class membership is; permutation importance and a compact
   multinomial logit identify *which* covariates define the membership model.
3. ``search_within_classes`` assigns people to their most likely class and
   runs the ordinary SearchLibrium specification search independently inside
   every class.  Each class therefore gets its own best MNL/MXL/... model.
4. ``search_joint_latent_class`` is the fully joint alternative: the
   ML-discovered membership covariates seed a latent-class search in which
   SearchLibrium also searches the per-class utility specifications.

The functions deliberately do not hide the statistical caveats:

* class labels are estimated, not observed, so the reported classifier scores
  are *pseudo-label* scores (an optimistic signal unless a held-out LC fit is
  used);
* hard assignment for the per-class search discards membership uncertainty --
  ``search_joint_latent_class`` keeps the soft membership equation instead;
* the per-class searches see smaller samples, so BIC differences across
  classes are not directly comparable to a pooled BIC.  Use a held-out
  log-likelihood to compare the pooled and segmented models.

All functions are optional and lazily import the heavier SearchLibrium pieces,
so ``import SearchLibrium`` remains cheap.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Small data helpers
# ---------------------------------------------------------------------------

def _unique(seq: Iterable[Any]) -> list[Any]:
    return list(dict.fromkeys(list(seq)))


def _coerce_numeric_frame(
    frame: pd.DataFrame,
    candidate_vars: Sequence[str] | None = None,
    *,
    max_categories: int = 12,
    drop_constant: bool = True,
) -> pd.DataFrame:
    """Return a numeric design frame for the membership classifier.

    Numeric columns are passed through (NaNs filled with the column median).
    Low-cardinality object/categorical columns are one-hot encoded.  Columns
    with more than ``max_categories`` levels, or non-numeric columns that
    cannot be coerced, are dropped with a warning rather than silently
    poisoning the classifier.
    """
    if not isinstance(frame, pd.DataFrame):
        frame = pd.DataFrame(frame)
    if candidate_vars is None:
        candidate_vars = list(frame.columns)
    candidate_vars = [str(v) for v in _unique(candidate_vars)
                      if str(v) in frame.columns]

    pieces: list[pd.DataFrame] = []
    for var in candidate_vars:
        col = frame[var]
        if pd.api.types.is_numeric_dtype(col) or pd.api.types.is_bool_dtype(col):
            vals = pd.to_numeric(col, errors="coerce").astype(float)
            med = float(vals.median()) if vals.notna().any() else 0.0
            pieces.append(vals.fillna(med).rename(var))
            continue
        nunique = int(col.nunique(dropna=True))
        if nunique <= max_categories:
            dummies = pd.get_dummies(col, prefix=var, dtype=float)
            if not dummies.empty:
                pieces.append(dummies)
        else:
            logger.warning(
                "discover_membership: dropping non-numeric '%s' with %d "
                "levels (max_categories=%d)", var, nunique, max_categories)

    if not pieces:
        return pd.DataFrame(index=frame.index)

    out = pd.concat(pieces, axis=1)
    if drop_constant:
        keep = [c for c in out.columns if float(out[c].std(ddof=0)) > 0.0]
        out = out[keep]
    return out


def _resolve_posterior_and_people(
    model: Any = None,
    posterior: np.ndarray | None = None,
    person_ids: Sequence[Any] | None = None,
    person_frame: pd.DataFrame | None = None,
) -> tuple[np.ndarray, np.ndarray | None, pd.DataFrame]:
    """Return ``(posterior, person_ids, aligned_frame)``."""
    if model is not None:
        if posterior is None:
            posterior = getattr(model, "posterior", None)
        if person_ids is None:
            person_ids = getattr(model, "panel_ids", None)
        if person_frame is None:
            person_frame = getattr(model, "_person_frame", None)
    if posterior is None:
        raise ValueError("discover_membership needs a fitted model or a posterior array.")
    posterior = np.asarray(posterior, dtype=float)
    if posterior.ndim != 2 or posterior.shape[0] == 0:
        raise ValueError("posterior must be a non-empty (n_people, n_classes) array.")
    if person_frame is None:
        if person_ids is None:
            person_ids = np.arange(posterior.shape[0])
        person_frame = pd.DataFrame(index=pd.Index(person_ids))
    else:
        person_frame = person_frame.copy()
        if person_ids is not None and "person_id" in person_frame.columns:
            person_frame = person_frame.set_index("person_id")

    if person_ids is not None:
        person_ids = np.asarray(person_ids)
        if person_frame.index.equals(pd.Index(person_ids)):
            aligned = person_frame
        else:
            try:
                aligned = person_frame.reindex(pd.Index(person_ids))
            except Exception:
                aligned = person_frame.iloc[0:0]
            if len(aligned) != len(person_ids) or (
                    len(aligned) and bool(aligned.isna().all(axis=None))):
                if len(person_frame) == len(person_ids):
                    aligned = person_frame.reset_index(drop=True)
                    aligned.index = pd.Index(person_ids)
                else:
                    raise ValueError(
                        "person_frame cannot be aligned to the posterior rows: "
                        f"{len(person_frame)} frame rows vs {len(person_ids)} people.")
        person_frame = aligned
    elif len(person_frame) != posterior.shape[0]:
        raise ValueError(
            "person_frame must have one row per posterior row when person_ids "
            f"is None ({len(person_frame)} vs {posterior.shape[0]}).")
    return posterior, person_ids, person_frame


# ---------------------------------------------------------------------------
# Stage 1: latent-class fit
# ---------------------------------------------------------------------------

def fit_latent_classes(
    long_df: pd.DataFrame,
    utility_vars: Sequence[str],
    *,
    membership_vars: Sequence[str] | None = None,
    n_classes: int = 2,
    class_params_spec: Sequence[Sequence[str]] | None = None,
    id_col: str = "choice_id",
    alt_col: str = "alt",
    choice_col: str = "choice",
    panel_col: str | None = "ind_id",
    avail_col: str | None = None,
    membership_intercept: bool = False,
    membership_standardize: bool = True,
    n_init: int = 2,
    maxiter: int = 120,
    class_maxiter: int = 100,
    tol: float = 1e-6,
    smart_init: bool = True,
    seed: int = 0,
    **model_kwargs: Any,
):
    """Fit ``LatentClassMixedLogit`` on a long-format choice frame.

    Parameters mirror :class:`~SearchLibrium.latent_class.LatentClassMixedLogit`
    but accept a DataFrame directly.  The frame must contain every alternative
    of every choice task exactly once (balanced long format).
    """
    utility_vars = [str(v) for v in _unique(utility_vars)]
    membership_vars = ([str(v) for v in _unique(membership_vars)]
                       if membership_vars else [])
    # Allow the two membership switches to be passed either explicitly or via
    # the generic model_kwargs bag without becoming duplicate keywords.
    if "membership_intercept" in model_kwargs:
        membership_intercept = model_kwargs.pop("membership_intercept")
    if "membership_standardize" in model_kwargs:
        membership_standardize = model_kwargs.pop("membership_standardize")
    missing = [v for v in utility_vars + membership_vars
               if v not in long_df.columns]
    if missing:
        raise ValueError(f"fit_latent_classes: missing columns {missing}")
    if n_classes < 2:
        raise ValueError("fit_latent_classes needs n_classes >= 2")

    if class_params_spec is None:
        class_params_spec = [list(utility_vars)] * int(n_classes)
    if len(class_params_spec) != int(n_classes):
        raise ValueError("class_params_spec must have one entry per class")

    varnames = _unique(utility_vars + membership_vars)
    X = long_df[varnames].to_numpy(dtype=float)
    y = long_df[choice_col].to_numpy(dtype=float)
    ids = long_df[id_col].to_numpy()
    alts = long_df[alt_col].to_numpy()
    panels = (long_df[panel_col].to_numpy()
              if panel_col and panel_col in long_df.columns else None)
    avail = (long_df[avail_col].to_numpy(dtype=float)
             if avail_col and avail_col in long_df.columns else None)

    from .latent_class import LatentClassMixedLogit
    try:
        from .jax_utils import ensure_jax_environment
        ensure_jax_environment()
    except Exception:
        pass

    model = LatentClassMixedLogit(
        n_classes=int(n_classes),
        maxiter=int(maxiter),
        class_maxiter=int(class_maxiter),
        tol=float(tol),
        random_state=int(seed),
        n_init=max(1, int(n_init)),
        smart_init=bool(smart_init),
        membership_intercept=bool(membership_intercept),
        membership_standardize=bool(membership_standardize),
        **model_kwargs,
    )
    model.setup(
        X=X, y=y, varnames=varnames, ids=ids, alts=alts, avail=avail,
        class_params_spec=[list(map(str, spec)) for spec in class_params_spec],
        membership_vars=(membership_vars or None),
        panels=panels,
        membership_intercept=bool(membership_intercept),
    )
    model.fit(em_method="squarem")
    try:
        model.get_loglik_null()
    except Exception:
        pass
    return model


# ---------------------------------------------------------------------------
# Stage 2: ML membership discovery
# ---------------------------------------------------------------------------

@dataclass
class MembershipDiscovery:
    """Result of :func:`discover_membership`.

    Attributes
    ----------
    selected_vars : list[str]
        Compact set of membership covariates, ranked by permutation
        importance.
    importance : pandas.DataFrame
        One row per candidate covariate with mean/std permutation importance
        on the negative log-loss scale (higher = more useful).
    logit_coef : pandas.DataFrame
        Coefficients of a multinomial logit refitted on ``selected_vars``
        (standardised inputs), for interpretation.
    cv_accuracy, cv_auc, cv_log_loss : float
        Cross-validated pseudo-label metrics.
    classifier : sklearn estimator
        Fitted classifier used to assign new people to classes.
    tree_rules : str
        Text rules from a shallow decision tree on ``selected_vars``.
    """

    n_classes: int
    class_shares: np.ndarray
    posterior: np.ndarray
    hard_labels: np.ndarray
    person_ids: np.ndarray | None
    selected_vars: list[str]
    candidate_vars: list[str]
    importance: pd.DataFrame
    cv_accuracy: float
    cv_auc: float
    cv_log_loss: float
    classifier: Any
    feature_columns: list[str] = field(default_factory=list)
    raw_candidate_vars: list[str] = field(default_factory=list)
    max_categories: int = 12
    logit_coef: pd.DataFrame | None = None
    tree_rules: str = ""
    intercept: bool = False
    extra: dict = field(default_factory=dict)

    # -- convenience ------------------------------------------------------
    def member_params_spec(
        self,
        n_classes: int | None = None,
        *,
        include_intercept: bool = False,
    ) -> np.ndarray:
        """Per-non-reference-class membership variable spec.

        The shape matches ``member_params_spec`` in
        ``LatentClassMixedLogit`` / ``LarchLatentClass``: one row per
        non-reference class.  Pass ``include_intercept=True`` for the native
        estimator (it understands the ``'_inter'`` marker); for larch set the
        wrapper's ``membership_intercept=True`` instead and leave this False.
        """
        k = int(n_classes if n_classes is not None else self.n_classes)
        base = (["_inter"] if include_intercept else []) + list(self.selected_vars)
        if k <= 1:
            return np.empty((0, len(base)), dtype=object)
        return np.array([list(base) for _ in range(k - 1)], dtype=object)

    def predict_proba(self, person_frame: pd.DataFrame) -> np.ndarray:
        """Predict class probabilities for new people."""
        X = _coerce_numeric_frame(
            person_frame, list(self.raw_candidate_vars),
            max_categories=int(self.max_categories), drop_constant=False)
        X = X.reindex(columns=list(self.feature_columns), fill_value=0.0)
        return np.asarray(
            self.classifier.predict_proba(X.to_numpy(dtype=float)), dtype=float)

    def assign(self, person_frame: pd.DataFrame) -> np.ndarray:
        """Hard class assignment for new people."""
        return self.predict_proba(person_frame).argmax(axis=1)

    def summary(self) -> str:
        lines = [
            "Latent-class membership discovery",
            "---------------------------------",
            f"classes              : {self.n_classes}",
            "shares               : " + ", ".join(
                f"{s:.3f}" for s in np.asarray(self.class_shares).ravel()),
            f"candidates           : {len(self.candidate_vars)}",
            f"selected             : {', '.join(self.selected_vars) or '(none)'}",
            f"CV accuracy          : {self.cv_accuracy:.3f}",
            f"CV AUC               : {self.cv_auc:.3f}",
            f"CV log-loss          : {self.cv_log_loss:.4f}",
        ]
        if len(self.importance):
            lines.append("top permutation importance:")
            for _, row in self.importance.head(10).iterrows():
                lines.append(
                    f"  {row['variable']:<28s} "
                    f"{row['importance_mean']:+.4f} "
                    f"(+/- {row['importance_std']:.4f})")
        if self.tree_rules:
            lines.append("decision-tree rules:")
            lines.append(self.tree_rules.rstrip())
        return "\n".join(lines)


def discover_membership(
    model: Any = None,
    person_frame: pd.DataFrame | None = None,
    *,
    posterior: np.ndarray | None = None,
    person_ids: Sequence[Any] | None = None,
    candidate_vars: Sequence[str] | None = None,
    top_k: int = 5,
    cv: int = 5,
    random_state: int = 0,
    n_estimators: int = 400,
    max_depth: int | None = None,
    min_samples_leaf: int = 10,
    max_categories: int = 12,
    importance_repeats: int = 5,
    max_depth_tree: int = 3,
    classifier: str = "extra_trees",
    n_jobs: int | None = -1,
) -> MembershipDiscovery:
    """Uncover the class-membership model with a supervised ML classifier.

    Parameters
    ----------
    model : fitted latent-class model, optional
        Any object exposing ``posterior`` and ``panel_ids`` (e.g.
        ``LatentClassMixedLogit``).  Alternatively pass ``posterior``.
    person_frame : DataFrame
        One row per person/panel, containing candidate membership covariates.
        If it has a ``person_id`` column (or an index matching the model's
        ``panel_ids``), it is aligned automatically.
    candidate_vars : list[str], optional
        Candidate covariates.  Defaults to every column in ``person_frame``.
    top_k : int
        Number of covariates retained in the compact membership model.
    cv : int
        Stratified cross-validation folds (capped by the smallest class).
    classifier : str
        ``"extra_trees"`` (default) or ``"random_forest"``.
    """
    from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
    from sklearn.inspection import permutation_importance
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeClassifier, export_text

    posterior, person_ids, person_frame = _resolve_posterior_and_people(
        model=model, posterior=posterior, person_ids=person_ids,
        person_frame=person_frame)

    labels = np.asarray(posterior.argmax(axis=1), dtype=int)
    counts = np.bincount(labels, minlength=posterior.shape[1])
    present = np.flatnonzero(counts > 0)
    if len(present) < 2:
        raise ValueError(
            "discover_membership: the fitted model has fewer than two "
            "non-empty classes; refit with more starts or fewer classes.")
    if counts[present].min() < 2:
        raise ValueError(
            "discover_membership: a class has fewer than 2 members; the "
            "classifier cannot be cross-validated. Increase n_init / reduce "
            "n_classes or set min_share higher.")

    if candidate_vars is None:
        candidate_vars = [c for c in person_frame.columns
                          if c not in {"person_id", "panel_id", "ind_id"}]
    candidate_vars = [str(c) for c in _unique(candidate_vars)
                      if str(c) in person_frame.columns]
    X_frame = _coerce_numeric_frame(
        person_frame, candidate_vars, max_categories=max_categories,
        drop_constant=True)
    if X_frame.shape[1] == 0:
        raise ValueError("discover_membership: no usable numeric candidate covariates.")
    X = X_frame.to_numpy(dtype=float)
    used_vars = list(X_frame.columns)

    min_count = int(counts[present].min())
    n_splits = int(max(2, min(int(cv), min_count)))
    clf_name = str(classifier).strip().lower()
    if clf_name in ("random_forest", "rf", "forest"):
        clf_cls = RandomForestClassifier
    else:
        clf_cls = ExtraTreesClassifier
    clf = clf_cls(
        n_estimators=int(n_estimators),
        max_depth=max_depth,
        min_samples_leaf=max(1, int(min_samples_leaf)),
        class_weight="balanced",
        random_state=int(random_state),
        n_jobs=n_jobs,
    )
    cv_split = StratifiedKFold(
        n_splits=n_splits, shuffle=True, random_state=int(random_state))
    try:
        proba = cross_val_predict(clf, X, labels, cv=cv_split,
                                  method="predict_proba")
        pred = proba.argmax(axis=1)
        cv_accuracy = float(accuracy_score(labels, pred))
        cv_log_loss = float(log_loss(labels, proba, labels=np.arange(posterior.shape[1])))
    except Exception as exc:
        logger.warning("discover_membership: cross-validation failed (%s)", exc)
        cv_accuracy, cv_log_loss, proba = float("nan"), float("nan"), None
    cv_auc = float("nan")
    if proba is not None and proba.shape[1] == posterior.shape[1]:
        try:
            if posterior.shape[1] == 2:
                cv_auc = float(roc_auc_score(labels, proba[:, 1]))
            else:
                cv_auc = float(roc_auc_score(
                    labels, proba, multi_class="ovr", average="weighted",
                    labels=np.arange(posterior.shape[1])))
        except Exception as exc:
            logger.warning("discover_membership: AUC failed (%s)", exc)

    clf.fit(X, labels)
    try:
        imp = permutation_importance(
            clf, X, labels, n_repeats=max(1, int(importance_repeats)),
            random_state=int(random_state), scoring="neg_log_loss",
            n_jobs=n_jobs)
        imp_mean, imp_std = imp.importances_mean, imp.importances_std
    except Exception as exc:
        logger.warning("discover_membership: permutation importance failed (%s)", exc)
        imp_mean = np.zeros(X.shape[1])
        imp_std = np.zeros(X.shape[1])

    importance = pd.DataFrame({
        "variable": used_vars,
        "importance_mean": np.asarray(imp_mean, dtype=float),
        "importance_std": np.asarray(imp_std, dtype=float),
    }).sort_values("importance_mean", ascending=False).reset_index(drop=True)

    k = int(max(1, min(int(top_k), len(importance))))
    selected_vars = importance.head(k)["variable"].tolist()

    # Compact interpretable multinomial logit on the selected covariates.
    logit_coef = None
    try:
        sel_idx = [used_vars.index(v) for v in selected_vars]
        scaler = StandardScaler()
        Xs = scaler.fit_transform(X[:, sel_idx])
        logit = LogisticRegression(
            max_iter=2000, class_weight="balanced", C=1.0)
        logit.fit(Xs, labels)
        coef = np.asarray(logit.coef_, dtype=float)
        intercept = np.asarray(logit.intercept_, dtype=float)
        if coef.shape[0] == 1:  # binary sklearn layout -> two-class table
            coef = np.vstack([np.zeros((1, coef.shape[1])), coef])
            intercept = np.concatenate([[0.0], intercept])
        logit_coef = pd.DataFrame(
            coef.T, index=selected_vars,
            columns=[f"class_{c}" for c in range(coef.shape[0])])
        logit_coef.loc["intercept"] = intercept
    except Exception as exc:
        logger.warning("discover_membership: logistic model failed (%s)", exc)

    tree_rules = ""
    try:
        tree = DecisionTreeClassifier(
            max_depth=int(max_depth_tree),
            min_samples_leaf=max(5, len(labels) // 100),
            class_weight="balanced", random_state=int(random_state))
        sel_idx = [used_vars.index(v) for v in selected_vars]
        tree.fit(X[:, sel_idx], labels)
        tree_rules = export_text(
            tree, feature_names=list(selected_vars), decimals=3)
    except Exception as exc:
        logger.warning("discover_membership: decision tree failed (%s)", exc)

    shares = np.asarray(posterior.mean(axis=0), dtype=float)
    return MembershipDiscovery(
        n_classes=int(posterior.shape[1]),
        class_shares=shares,
        posterior=posterior,
        hard_labels=labels,
        person_ids=(None if person_ids is None else np.asarray(person_ids)),
        selected_vars=selected_vars,
        candidate_vars=used_vars,
        importance=importance,
        cv_accuracy=cv_accuracy,
        cv_auc=cv_auc,
        cv_log_loss=cv_log_loss,
        classifier=clf,
        feature_columns=list(used_vars),
        raw_candidate_vars=list(candidate_vars),
        max_categories=int(max_categories),
        logit_coef=logit_coef,
        tree_rules=tree_rules,
    )


# ---------------------------------------------------------------------------
# Stage 3: ordinary SearchLibrium search inside each class
# ---------------------------------------------------------------------------

def _assignment_series(
    class_assignment: Any,
    long_df: pd.DataFrame,
    panel_col: str,
) -> pd.Series:
    if isinstance(class_assignment, pd.Series):
        return class_assignment
    if isinstance(class_assignment, Mapping):
        return pd.Series(dict(class_assignment))
    arr = np.asarray(class_assignment)
    panels = pd.Index(pd.unique(long_df[panel_col]))
    if len(arr) != len(panels):
        raise ValueError(
            "class_assignment array must have one entry per unique panel "
            f"({len(arr)} vs {len(panels)})")
    return pd.Series(arr, index=panels)


def search_within_classes(
    long_df: pd.DataFrame,
    class_assignment: Any,
    *,
    utility_vars: Sequence[str],
    asvarnames: Sequence[str] | None = None,
    isvarnames: Sequence[str] | None = None,
    choice_set: Sequence[Any] | None = None,
    id_col: str = "choice_id",
    alt_col: str = "alt",
    choice_col: str = "choice",
    panel_col: str = "ind_id",
    avail_col: str | None = None,
    models: Sequence[str] = ("multinomial",),
    criterions: Sequence[tuple[str, int]] = (("bic", -1),),
    p_val: float = 0.10,
    algorithm: str = "sa",
    ctrl: tuple | None = (100, 0.01, 8, 5),
    output_dir: str = "sa_runs_lc_ml",
    allow_random: bool = False,
    verbose: bool = False,
    param_kwargs: Mapping[str, Any] | None = None,
) -> dict[int, Any]:
    """Run the usual SearchLibrium search separately inside each class.

    Returns ``{class_label: best Solution or None}``.  A class that is too
    small to estimate, or whose search fails, maps to ``None`` rather than
    aborting the whole workflow.
    """
    from .call_meta import call_search
    from .search import Parameters

    utility_vars = [str(v) for v in _unique(utility_vars)]
    asvarnames = ([str(v) for v in _unique(asvarnames)]
                  if asvarnames is not None else list(utility_vars))
    isvarnames = ([str(v) for v in _unique(isvarnames)]
                  if isvarnames is not None else [])
    if choice_set is None:
        choice_set = sorted(pd.unique(long_df[alt_col]).tolist())
    assignment = _assignment_series(class_assignment, long_df, panel_col)
    base_alt = choice_set[0]
    common = dict(param_kwargs or {})

    results: dict[int, Any] = {}
    for cls in sorted(pd.unique(assignment.dropna()).tolist()):
        people = set(assignment.index[assignment == cls])
        sub = long_df[long_df[panel_col].isin(people)].reset_index(drop=True)
        if sub.empty:
            logger.warning("search_within_classes: class %s is empty", cls)
            results[int(cls)] = None
            continue
        if sub[choice_col].sum() < 2:
            logger.warning("search_within_classes: class %s has too few choices", cls)
            results[int(cls)] = None
            continue
        try:
            avail = (sub[avail_col].to_numpy(dtype=float)
                     if avail_col and avail_col in sub.columns else None)
            params = Parameters(
                criterions=list(criterions),
                df=sub,
                varnames=list(utility_vars),
                asvarnames=list(asvarnames),
                isvarnames=list(isvarnames),
                choice_set=list(choice_set),
                choices=sub[choice_col].to_numpy(),
                alt_var=sub[alt_col].to_numpy(),
                choice_id=sub[id_col].to_numpy(),
                ind_id=sub[panel_col].to_numpy(),
                avail=avail,
                base_alt=base_alt,
                models=list(models),
                p_val=float(p_val),
                allow_random=bool(allow_random),
                allow_bcvars=False,
                allow_corvars=False,
                verbose=bool(verbose),
                **common,
            )
            # The class-specific search already has explicit ASC columns in
            # its candidate pool; a second generic intercept is unidentified.
            params.ps_intercept = False
            out_dir = os.path.join(output_dir, f"class_{cls}")
            os.makedirs(out_dir, exist_ok=True)
            best = call_search(
                params, algorithm=algorithm, ctrl=ctrl,
                output_dir=out_dir, id_num=f"lcml_{cls}")
            results[int(cls)] = best
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("search_within_classes: class %s failed: %s", cls, exc)
            results[int(cls)] = None
    return results


# ---------------------------------------------------------------------------
# Stage 4 (optional): joint latent-class search seeded by ML membership
# ---------------------------------------------------------------------------

def search_joint_latent_class(
    long_df: pd.DataFrame,
    discovery: MembershipDiscovery,
    *,
    utility_vars: Sequence[str],
    n_classes: int | None = None,
    asvarnames: Sequence[str] | None = None,
    isvarnames: Sequence[str] | None = None,
    choice_set: Sequence[Any] | None = None,
    id_col: str = "choice_id",
    alt_col: str = "alt",
    choice_col: str = "choice",
    panel_col: str = "ind_id",
    avail_col: str | None = None,
    criterions: Sequence[tuple[str, int]] = (("bic", -1),),
    p_val: float = 0.10,
    algorithm: str = "sa",
    ctrl: tuple | None = (100, 0.01, 8, 5),
    output_dir: str = "sa_runs_lc_ml",
    membership_intercept: bool = True,
    optimise_class: bool = True,
    optimise_membership: bool = True,
    param_kwargs: Mapping[str, Any] | None = None,
) -> Any:
    """Joint latent-class search seeded with the ML membership model.

    SearchLibrium searches the per-class utility specifications and the
    membership covariates inside the latent-class likelihood.  The ML
    discoveries supply the starting class/membership specification; the
    search can then add or remove terms.
    """
    from .call_meta import call_search
    from .search import Parameters

    utility_vars = [str(v) for v in _unique(utility_vars)]
    asvarnames = ([str(v) for v in _unique(asvarnames)]
                  if asvarnames is not None else list(utility_vars))
    isvarnames = ([str(v) for v in _unique(isvarnames)]
                  if isvarnames is not None else [])
    if choice_set is None:
        choice_set = sorted(pd.unique(long_df[alt_col]).tolist())
    K = int(n_classes if n_classes is not None else discovery.n_classes)
    if K < 2:
        raise ValueError("search_joint_latent_class needs n_classes >= 2")

    lc_constraints = {
        "n_classes": K,
        "class_specific_vars": {
            f"class_{c}": list(utility_vars) for c in range(K)},
        "membership_vars": {str(v): "all" for v in discovery.selected_vars},
    }
    pre_spec = {"latent_class_constraints": lc_constraints}
    common = dict(param_kwargs or {})
    common.setdefault("lc_n_init", 2)
    common.setdefault("lc_smart_init", True)
    avail = (long_df[avail_col].to_numpy(dtype=float)
             if avail_col and avail_col in long_df.columns else None)
    params = Parameters(
        criterions=list(criterions),
        df=long_df.reset_index(drop=True),
        varnames=list(utility_vars),
        asvarnames=list(asvarnames),
        isvarnames=list(isvarnames),
        choice_set=list(choice_set),
        choices=long_df[choice_col].to_numpy(),
        alt_var=long_df[alt_col].to_numpy(),
        choice_id=long_df[id_col].to_numpy(),
        ind_id=long_df[panel_col].to_numpy(),
        avail=avail,
        base_alt=choice_set[0],
        models=["multinomial"],
        p_val=float(p_val),
        allow_random=False,
        allow_bcvars=False,
        allow_corvars=False,
        pre_spec_constraints=pre_spec,
        latent_class=True,
        num_classes=K,
        membership_intercept=bool(membership_intercept),
        class_params_spec=[list(utility_vars)] * K,
        member_params_spec=np.array(
            [list(discovery.selected_vars)] * (K - 1), dtype=object),
        **common,
    )
    os.makedirs(output_dir, exist_ok=True)
    return call_search(
        params, algorithm=algorithm, ctrl=ctrl,
        output_dir=output_dir, id_num="lcml_joint",
        optimise_class=bool(optimise_class),
        optimise_membership=bool(optimise_membership))


__all__ = [
    "MembershipDiscovery",
    "discover_membership",
    "fit_latent_classes",
    "search_joint_latent_class",
    "search_within_classes",
]
