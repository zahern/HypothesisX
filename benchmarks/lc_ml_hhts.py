"""HHTS benchmark: ML-discovered latent-class membership + per-class search.

Workflow
--------
1. Load the cached HHTS tour/person frames and the 371-zone skim matrices used
   by the Stage-5 mode model (same preparation as ``smoke_de_lc.py``).
2. Build a balanced long-format tour-mode choice dataset (DA, SR, Walk, Bike,
   Transit) with mode-specific travel time, crash exposure, ASCs and person
   interactions.
3. Fit a fixed-share latent-class mode model (EM).  The posterior classes are
   the behaviourally distinct segments.
4. Discover the class-membership model with an Extra Trees classifier on
   person/household covariates; report cross-validated AUC/accuracy,
   permutation importance, a compact multinomial logit and decision rules.
5. Run the ordinary SearchLibrium search inside every discovered class
   (pooled model vs segmented models), and compare held-out log-likelihood
   and choice accuracy.
6. Optionally refit the LC model with the ML-selected membership covariates
   and/or run a joint latent-class specification search.

Usage
-----
    python benchmarks/lc_ml_hhts.py --max-persons 6000
    python benchmarks/lc_ml_hhts.py --classes 3 --joint
    python benchmarks/lc_ml_hhts.py --help

The script is deliberately self-contained and writes a timestamped output
folder with ``report.md``, ``results.json``, ``membership_importance.csv`` and
``per_class_specs.csv``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

CODE = Path(os.environ.get("HHTS_CODE_DIR", r"Z:/test_runs_tours/code"))
RUN = Path(os.environ.get(
    "HHTS_RUN_DIR", str(CODE / "runs" / "safety_baseline__27333960.aqua")))
SKIMS = Path(os.environ.get(
    "PIPELINE_SKIMS_PATH", str(CODE.parent / "demand_" / "skims_371.omx")))

MODES = [1, 2, 3, 4, 5]
MODE_NAMES = {1: "DA", 2: "SR", 3: "Walk", 4: "Bike", 5: "Transit"}
MODE_CAR = np.array([1.0, 1.0, 0.0, 0.0, 0.0])
MODE_DA = np.array([1.0, 0.0, 0.0, 0.0, 0.0])

# Utility candidates used by the class-specific searches.  The LC fit uses the
# core set without cost (cost is highly collinear with the ASCs at this level
# of aggregation); the per-class searches may add it.
LC_UTILITY = ["tt", "crash", "asc_SR", "asc_Walk", "asc_Bike",
              "asc_Transit", "inc_transit", "veh_da", "lic_car"]
# Per-class utility search intentionally excludes the person-level availability
# interactions (veh_da, lic_car): they are used to define the latent classes but
# would let a class-specific model identify a mode almost perfectly.
SEARCH_UTILITY = ["tt", "cost", "crash", "asc_SR", "asc_Walk",
                  "asc_Bike", "asc_Transit", "inc_transit"]

MEMBERSHIP_CANDIDATES = [
    "incp", "incp_imputed", "vehrd", "bikes", "nprd", "AGEGROUP", "sexp",
    "CARLICENCE", "WORKSTAT", "rlhp",
    "hh_1person", "hh_couple", "hh_small_group", "hh_large_group",
    "cdap_M", "cdap_N", "cdap_H", "cdap_hh_n_workers",
    "cdap_hh_n_children", "cdap_hh_has_home_adult",
    "cdap_child_x_home_adult", "n_joint_tours_hh", "is_joint_traveller",
    "joint_party_n",
]


def _banner(text: str) -> None:
    print("\n" + "=" * 78)
    print(text)
    print("=" * 78, flush=True)


def _require_pipeline():
    if not CODE.exists():
        raise FileNotFoundError(f"HHTS code directory not found: {CODE}")
    if str(CODE) not in sys.path:
        sys.path.insert(0, str(CODE))
    os.chdir(CODE)
    os.environ.setdefault("PIPELINE_SKIMS_PATH", str(SKIMS))
    os.environ.setdefault("SAFETY_CRASH_MATRIX", "crash_rate_total")
    os.environ.setdefault("STAGE5_CRASH_MATRIX", "crash_rate_total")


def load_hhts_mode_data(
    *,
    max_persons: int | None = None,
    seed: int = 42,
    min_distance_km: float = 0.2,
    max_distance_km: float = 120.0,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Return ``(long_df, person_frame, meta)`` for HHTS tour mode choice."""
    _require_pipeline()
    from validate_safety_arms import (
        _bridge_tours_zones_auto, _ensure_crash_in_skim, _open_skims,
        _prep_hhts_tours, _skim_flat, repair_missing_dist)

    t0 = time.time()
    tours = pd.read_pickle(RUN / "_hhts_tours.pkl")
    persons = pd.read_pickle(RUN / "_hhts_persons.pkl")
    tours = _prep_hhts_tours(tours, persons)
    skims, _ = _open_skims(str(SKIMS))
    skim = repair_missing_dist(_skim_flat(skims), verbose=False)
    skim, _ = _ensure_crash_in_skim(skim)
    tours = _bridge_tours_zones_auto(tours, skims, skim, "lc_ml")
    print(f"[data] loaded {len(tours):,} tours in {time.time() - t0:.1f}s",
          flush=True)

    d = tours[["person_id", "OTAZ", "DTAZ", "tour_mode"]].copy()
    d["person_id"] = d["person_id"].astype(str)
    for c in ("OTAZ", "DTAZ", "tour_mode"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=["OTAZ", "DTAZ", "tour_mode"])
    d = d[d["tour_mode"].isin(MODES)]

    keep = [
        "OTAZ", "DTAZ", "CRASH",
        "SOVTOLL_TIME__AM", "HOV2TOLL_TIME__AM",
        "WLK_LOC_WLK_TOTIVT__AM", "WLK_LOC_WLK_WAIT__AM",
        "DISTWALK", "DISTBIKE", "DIST",
        "SOVTOLL_TOLL__AM", "HOV2TOLL_TOLL__AM",
    ]
    m = d.merge(skim[keep], on=["OTAZ", "DTAZ"], how="inner")
    m = m[(m["DIST"] >= min_distance_km) & (m["DIST"] <= max_distance_km)]
    m = m.reset_index(drop=True)

    pp = persons.copy()
    pp["person_id"] = pp["person_id"].astype(str)
    pp = pp.drop_duplicates("person_id").set_index("person_id")
    if max_persons is not None and len(pp) > int(max_persons):
        rng = np.random.default_rng(seed)
        keep_ids = set(rng.choice(pp.index.to_numpy(), size=int(max_persons),
                                  replace=False))
        pp = pp.loc[sorted(keep_ids)]
        m = m[m["person_id"].isin(keep_ids)].reset_index(drop=True)

    # Mode-specific travel time and cost proxies.
    tt = np.column_stack([
        pd.to_numeric(m["SOVTOLL_TIME__AM"], errors="coerce"),
        pd.to_numeric(m["HOV2TOLL_TIME__AM"], errors="coerce"),
        pd.to_numeric(m["DISTWALK"], errors="coerce") * 12.0,
        pd.to_numeric(m["DISTBIKE"], errors="coerce") * 4.0,
        (pd.to_numeric(m["WLK_LOC_WLK_TOTIVT__AM"], errors="coerce")
         + pd.to_numeric(m["WLK_LOC_WLK_WAIT__AM"], errors="coerce")),
    ])
    dist = pd.to_numeric(m["DIST"], errors="coerce").to_numpy(float)
    cost = np.column_stack([
        pd.to_numeric(m["SOVTOLL_TOLL__AM"], errors="coerce").fillna(0).to_numpy(float)
        + 0.15 * dist,
        pd.to_numeric(m["HOV2TOLL_TOLL__AM"], errors="coerce").fillna(0).to_numpy(float)
        + 0.08 * dist,
        np.zeros(len(m)), np.zeros(len(m)), 3.0 + 0.05 * dist,
    ])
    crash = (np.log1p(pd.to_numeric(m["CRASH"], errors="coerce")
                      .clip(lower=0)).to_numpy(float)[:, None] * MODE_CAR[None, :])
    chosen = np.searchsorted(MODES, m["tour_mode"].astype(int).to_numpy())

    def pcol(name: str, default: float = 0.0) -> np.ndarray:
        if name not in pp.columns:
            return np.full(len(m), default)
        return (pd.to_numeric(m["person_id"].map(pp[name]), errors="coerce")
                .fillna(default).to_numpy(float))

    inc, veh, lic = pcol("incp"), pcol("vehrd"), pcol("CARLICENCE", 1.0)
    inc_s = (inc - inc.mean()) / (inc.std() + 1e-9)
    veh_s = (veh - veh.mean()) / (veh.std() + 1e-9)
    tt_s = (tt - np.nanmean(tt)) / (np.nanstd(tt) + 1e-9)
    cost_s = (cost - np.nanmean(cost)) / (np.nanstd(cost) + 1e-9)
    crash_s = (crash - np.nanmean(crash)) / (np.nanstd(crash) + 1e-9)

    ok = (np.isfinite(tt_s).all(axis=1)
          & np.isfinite(cost_s).all(axis=1)
          & np.isfinite(crash_s).all(axis=1))
    m = m.loc[ok].reset_index(drop=True)
    tt_s, cost_s, crash_s = tt_s[ok], cost_s[ok], crash_s[ok]
    chosen = chosen[ok]
    inc, veh, lic = inc[ok], veh[ok], lic[ok]
    inc_s, veh_s = inc_s[ok], veh_s[ok]

    # Availability: a chosen mode is always available.
    dist_walk = pd.to_numeric(m["DISTWALK"], errors="coerce").to_numpy(float)
    dist_bike = pd.to_numeric(m["DISTBIKE"], errors="coerce").to_numpy(float)
    has_car = (pcol("HHVEH") > 0) if "HHVEH" in pp.columns else (veh > 0)
    has_car &= lic > 0
    avail = np.ones((len(m), len(MODES)), dtype=float)
    avail[:, 0] = has_car.astype(float)
    avail[:, 1] = ((veh > 0) | has_car).astype(float)
    avail[:, 2] = (dist_walk <= 10.0).astype(float)
    avail[:, 3] = (dist_bike <= 15.0).astype(float)
    avail[np.arange(len(m)), chosen] = 1.0

    N = len(m)
    J = len(MODES)
    asc = np.eye(J)[:, 1:]
    pid = m["person_id"].to_numpy()
    uniq_pid, pidx = np.unique(pid, return_inverse=True)

    # Person covariates (constant within person, repeated over alternatives).
    person_cols = [c for c in MEMBERSHIP_CANDIDATES if c in pp.columns]
    person_values = {}
    for c in person_cols:
        col = pp[c]
        if pd.api.types.is_numeric_dtype(col) or pd.api.types.is_bool_dtype(col):
            person_values[c] = pd.to_numeric(
                m["person_id"].map(col), errors="coerce").fillna(0).to_numpy(float)
        else:
            person_values[c] = m["person_id"].map(col).fillna("missing").to_numpy()

    blocks = []
    for j in range(J):
        ctx = {
            "choice_id": np.arange(N),
            "alt": np.full(N, MODES[j]),
            "choice": (chosen == j).astype(int),
            "ind_id": pid,
            "avail": avail[:, j],
            "tt": tt_s[:, j],
            "cost": cost_s[:, j],
            "crash": crash_s[:, j],
            "asc_SR": np.full(N, asc[j, 0]),
            "asc_Walk": np.full(N, asc[j, 1]),
            "asc_Bike": np.full(N, asc[j, 2]),
            "asc_Transit": np.full(N, asc[j, 3]),
            "inc_transit": inc_s if j == 4 else np.zeros(N),
            "veh_da": veh_s if j == 0 else np.zeros(N),
            "lic_car": lic if j in (0, 1) else np.zeros(N),
        }
        for c, vals in person_values.items():
            ctx[c] = vals
        blocks.append(pd.DataFrame(ctx))
    long_df = (pd.concat(blocks, ignore_index=True)
               .sort_values(["choice_id", "alt"]).reset_index(drop=True))

    person_frame = pp.reindex(uniq_pid).copy()
    person_frame.index.name = "person_id"
    for c in MEMBERSHIP_CANDIDATES:
        if c not in person_frame.columns:
            person_frame[c] = 0.0

    meta = {
        "n_tours": int(N),
        "n_persons": int(len(uniq_pid)),
        "mode_shares": {MODE_NAMES[MODES[j]]: float(np.mean(chosen == j))
                        for j in range(J)},
        "mean_distance_km": float(np.mean(dist[ok])),
        "persons": int(len(pp)),
        "source_run": str(RUN),
    }
    print(f"[data] {N:,} tours / {len(uniq_pid):,} persons; "
          f"shares={ {k: round(v, 3) for k, v in meta['mode_shares'].items()} }",
          flush=True)
    return long_df, person_frame, meta


def split_by_person(
    long_df: pd.DataFrame,
    person_frame: pd.DataFrame,
    *,
    train_frac: float = 0.7,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    ids = person_frame.index.to_numpy()
    n_train = int(round(train_frac * len(ids)))
    train_ids = set(rng.choice(ids, size=n_train, replace=False))
    train = long_df[long_df["ind_id"].isin(train_ids)].reset_index(drop=True)
    test = long_df[~long_df["ind_id"].isin(train_ids)].reset_index(drop=True)
    pf_train = person_frame.loc[person_frame.index.isin(train_ids)]
    pf_test = person_frame.loc[~person_frame.index.isin(train_ids)]
    print(f"[split] train {len(train):,} rows ({len(train)//len(MODES):,} tours) / "
          f"{len(pf_train):,} persons; test {len(test):,} rows "
          f"({len(test)//len(MODES):,} tours) / {len(pf_test):,} persons", flush=True)
    return train, test, pf_train, pf_test


def score_mnl_probabilities(
    solution,
    frame: pd.DataFrame,
    *,
    choice_col: str = "choice",
    alt_col: str = "alt",
    id_col: str = "choice_id",
) -> np.ndarray | None:
    """Return the fitted MNL's (n_cases, n_alts) choice probabilities."""
    if solution is None:
        return None
    from SearchLibrium.multinomial_logit import MultinomialLogit

    model = solution["model"]
    varnames = list(getattr(model, "varnames", []))
    if not varnames:
        return None

    def _as_list(value):
        if value is None:
            return []
        if isinstance(value, np.ndarray):
            return value.tolist()
        return list(value)

    isvars = _as_list(getattr(model, "isvars", []))
    transvars = _as_list(getattr(model, "transvars", []))
    fit_intercept = bool(getattr(model, "fit_intercept", False))
    base_alt = getattr(model, "base_alt", None)

    eval_model = MultinomialLogit()
    eval_model.setup(
        X=frame[varnames].to_numpy(dtype=float),
        y=frame[choice_col].to_numpy(dtype=float),
        varnames=varnames,
        isvars=isvars,
        alts=frame[alt_col].to_numpy(),
        ids=frame[id_col].to_numpy(),
        transvars=transvars,
        fit_intercept=fit_intercept,
        init_coeff=np.asarray(model.coeff_est, dtype=float),
        maxiter=0,
        avail=None,
        base_alt=base_alt,
    )
    eval_model.fit()
    avail = eval_model.avail
    if avail is None:
        avail = np.ones(eval_model.X.shape[:2], dtype=float)
    return eval_model.compute_probabilities(
        np.asarray(model.coeff_est, dtype=float), eval_model.X, avail)


def score_mnl_solution(
    solution,
    frame: pd.DataFrame,
    *,
    choice_col: str = "choice",
    alt_col: str = "alt",
    id_col: str = "choice_id",
) -> dict:
    """Evaluate a fitted SearchLibrium MNL at its coefficients on ``frame``.

    ``loglik_per_choice`` divides by the number of *choice tasks*, not by the
    number of long-format rows (alternatives), so it is comparable with the
    latent-class model scores.
    """
    if solution is None:
        return {"loglik": float("-inf"), "n": 0, "n_choices": 0,
                "loglik_per_choice": float("-inf"),
                "accuracy": float("nan")}
    p = score_mnl_probabilities(
        solution, frame, choice_col=choice_col, alt_col=alt_col, id_col=id_col)
    if p is None:
        return {"loglik": float("-inf"), "n": 0, "n_choices": 0,
                "loglik_per_choice": float("-inf"),
                "accuracy": float("nan")}
    try:
        obs = frame[choice_col].to_numpy().reshape(len(p), -1).argmax(axis=1)
        pred = p.argmax(axis=1)
        accuracy = float(np.mean(pred == obs))
        chosen = p[np.arange(len(p)), obs]
        loglik = float(np.log(np.clip(chosen, 1e-300, None)).sum())
    except Exception:
        accuracy, loglik = float("nan"), float("-inf")
    n_choices = int(frame[id_col].nunique()) if id_col in frame.columns else len(p)
    return {
        "loglik": loglik,
        "n": int(len(frame)),
        "n_choices": n_choices,
        "loglik_per_choice": float(loglik / max(n_choices, 1)),
        "accuracy": accuracy,
    }


def score_segmented(
    test_df: pd.DataFrame,
    test_person_frame: pd.DataFrame,
    discovery,
    class_solutions: dict[int, object],
    pooled_solution,
    *,
    choice_col: str = "choice",
    id_col: str = "choice_id",
    panel_col: str = "ind_id",
) -> dict:
    proba = discovery.predict_proba(test_person_frame)
    labels = proba.argmax(axis=1)
    assign = pd.Series(labels, index=test_person_frame.index)
    total_ll = 0.0
    total_rows = 0
    total_choices = 0
    correct = 0
    per_class = {}
    for cls in sorted(np.unique(labels).tolist()):
        people = set(assign.index[assign == cls])
        sub = test_df[test_df[panel_col].isin(people)]
        sol = class_solutions.get(int(cls)) or pooled_solution
        sc = score_mnl_solution(sol, sub, choice_col=choice_col, id_col=id_col)
        per_class[int(cls)] = {**sc, "share_test": float(len(sub) / len(test_df))}
        if np.isfinite(sc["loglik"]):
            total_ll += sc["loglik"]
        total_rows += sc["n"]
        total_choices += sc.get("n_choices", 0)
        if np.isfinite(sc["accuracy"]) and sc["n"]:
            correct += sc["accuracy"] * sc["n"]
    return {
        "loglik": float(total_ll),
        "n": int(total_rows),
        "n_choices": int(total_choices),
        "loglik_per_choice": float(total_ll / max(total_choices, 1)),
        "accuracy": float(correct / max(total_rows, 1)),
        "per_class": per_class,
    }


def score_segmented_soft(
    test_df: pd.DataFrame,
    test_person_frame: pd.DataFrame,
    discovery,
    class_solutions: dict[int, object],
    pooled_solution,
    *,
    choice_col: str = "choice",
    alt_col: str = "alt",
    panel_col: str = "ind_id",
) -> dict:
    """Mixture prediction weighted by the ML membership probabilities."""
    p_pooled = score_mnl_probabilities(pooled_solution, test_df)
    if p_pooled is None:
        return {"loglik": float("-inf"), "n": 0,
                "loglik_per_choice": float("-inf"), "accuracy": float("nan")}
    proba = discovery.predict_proba(test_person_frame)
    person_pos = {pid: i for i, pid in enumerate(test_person_frame.index)}
    rows = np.array([person_pos.get(pid, -1) for pid in test_df[panel_col].to_numpy()])
    if np.any(rows < 0):
        return {"loglik": float("-inf"), "n": 0,
                "loglik_per_choice": float("-inf"), "accuracy": float("nan")}
    weights = proba[rows]
    n_cases, n_alts = p_pooled.shape
    # weights are one row per long-format alternative; collapse to one row per
    # choice task (a person's membership probability is constant within task).
    w_case = weights.reshape(n_cases, n_alts, -1)[:, 0, :]
    mix = np.zeros_like(p_pooled, dtype=float)
    for cls, sol in class_solutions.items():
        p_cls = score_mnl_probabilities(sol, test_df)
        if p_cls is None:
            p_cls = p_pooled
        mix += w_case[:, int(cls)][:, None] * p_cls
    obs = test_df[choice_col].to_numpy().reshape(len(mix), -1).argmax(axis=1)
    chosen = mix[np.arange(len(mix)), obs]
    loglik = float(np.log(np.clip(chosen, 1e-300, None)).sum())
    accuracy = float(np.mean(mix.argmax(axis=1) == obs))
    return {
        "loglik": loglik,
        "n": int(len(test_df)),
        "n_choices": int(len(mix)),
        "loglik_per_choice": float(loglik / max(len(mix), 1)),
        "accuracy": accuracy,
    }


def _solution_spec(solution) -> dict:
    if solution is None:
        return {}
    out = {}
    for key in ("asvars", "isvars", "randvars", "bcvars", "model_n"):
        value = solution.get(key)
        if isinstance(value, np.ndarray):
            value = value.tolist()
        elif isinstance(value, dict):
            value = {str(k): str(v) for k, v in value.items()}
        elif isinstance(value, (list, tuple)):
            value = [str(v) for v in value]
        out[key] = value
    for key in ("bic", "aic", "loglik", "converged"):
        value = solution.get(key)
        if isinstance(value, (np.floating, np.integer)):
            value = float(value)
        out[key] = value
    return out


def write_outputs(
    out_dir: Path,
    *,
    args: argparse.Namespace,
    meta: dict,
    lc_model,
    discovery,
    membership_refit,
    pooled_train,
    pooled_test,
    class_solutions,
    segmented_train,
    segmented_test,
    segmented_soft_test,
    runtime: dict,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)

    importance = discovery.importance.copy()
    importance.to_csv(out_dir / "membership_importance.csv", index=False)
    if discovery.logit_coef is not None:
        discovery.logit_coef.to_csv(out_dir / "membership_logit.csv")

    specs = []
    for cls, sol in class_solutions.items():
        row = {"class": int(cls), **_solution_spec(sol)}
        specs.append(row)
    specs.append({"class": "pooled", **_solution_spec(pooled_train)})
    pd.DataFrame(specs).to_csv(out_dir / "per_class_specs.csv", index=False)

    results = {
        "args": vars(args),
        "meta": meta,
        "latent_class": {
            "n_classes": int(lc_model.n_classes),
            "shares": [float(s) for s in np.asarray(lc_model.class_probs).ravel()],
            "loglik": float(lc_model.loglik),
            "bic": float(lc_model.bic),
            "aic": float(lc_model.aic),
            "converged": bool(lc_model.converged),
            "iterations": int(lc_model.total_iter),
            "min_share": float(getattr(lc_model, "min_class_share_", np.nan)),
        },
        "membership": {
            "selected_vars": list(discovery.selected_vars),
            "cv_accuracy": float(discovery.cv_accuracy),
            "cv_auc": float(discovery.cv_auc),
            "cv_log_loss": float(discovery.cv_log_loss),
            "tree_rules": discovery.tree_rules,
        },
        "membership_refit": membership_refit,
        "pooled": {"train": pooled_train, "test": pooled_test},
        "segmented": {"train": segmented_train, "test": segmented_test,
                      "soft_test": segmented_soft_test},
        "runtime_sec": runtime,
    }
    (out_dir / "results.json").write_text(json.dumps(results, indent=2),
                                           encoding="utf-8")

    def fmt(v, nd=4):
        try:
            return f"{float(v):.{nd}f}"
        except Exception:
            return "—"

    lines = [
        "# HHTS latent-class membership discovery benchmark",
        "",
        f"- Source run: `{meta['source_run']}`",
        f"- Tours: **{meta['n_tours']:,}** / persons: **{meta['n_persons']:,}**",
        f"- Mode shares: " + ", ".join(
            f"{k} {v:.3f}" for k, v in meta["mode_shares"].items()),
        "",
        "## Latent-class segmentation",
        "",
        f"- Classes: **{lc_model.n_classes}**",
        f"- Shares: " + ", ".join(
            f"{s:.3f}" for s in np.asarray(lc_model.class_probs).ravel()),
        f"- Log-likelihood: **{lc_model.loglik:,.2f}**",
        f"- BIC: **{lc_model.bic:,.2f}**",
        f"- Converged: **{bool(lc_model.converged)}** "
        f"({lc_model.total_iter} EM iterations)",
        "",
        "## ML membership model",
        "",
        f"- Selected covariates: **{', '.join(discovery.selected_vars)}**",
        f"- Cross-validated accuracy: **{discovery.cv_accuracy:.3f}**",
        f"- Cross-validated AUC: **{discovery.cv_auc:.3f}**",
        f"- Cross-validated log-loss: **{discovery.cv_log_loss:.4f}**",
        "",
        "### Permutation importance",
        "",
        "| Covariate | Importance (neg log-loss) |",
        "|---|---:|",
    ]
    for _, row in discovery.importance.head(15).iterrows():
        lines.append(
            f"| {row['variable']} | {row['importance_mean']:+.4f} "
            f"(+/- {row['importance_std']:.4f}) |")
    if discovery.logit_coef is not None:
        lines += ["", "### Compact membership logit", "",
                  "```", discovery.logit_coef.round(3).to_string(), "```"]
    if discovery.tree_rules:
        lines += ["", "### Decision-tree rules", "", "```",
                  discovery.tree_rules.rstrip(), "```"]
    if membership_refit:
        lines += ["", "## LC refit with ML-selected membership", "",
                  f"- Log-likelihood: **{membership_refit['loglik']:,.2f}**",
                  f"- BIC: **{membership_refit['bic']:,.2f}** "
                  f"(delta vs fixed shares: {membership_refit['bic_delta']:+,.2f})",
                  f"- Converged: **{membership_refit['converged']}**"]

    lines += [
        "",
        "## Search results",
        "",
        "| Arm | Train BIC | Test log-lik/choice | Test accuracy |",
        "|---|---:|---:|---:|",
        f"| Pooled SearchLibrium | {fmt(pooled_train.get('bic'), 2)} | "
        f"{fmt(pooled_test.get('loglik_per_choice', float('nan')), 4)} | "
        f"{fmt(pooled_test.get('accuracy', float('nan')), 3)} |",
        f"| Segmented (hard ML classes) | "
        f"{fmt(segmented_train.get('sum_bic'), 2)} | "
        f"{fmt(segmented_test.get('loglik_per_choice', float('nan')), 4)} | "
        f"{fmt(segmented_test.get('accuracy', float('nan')), 3)} |",
        f"| Segmented (soft ML membership) | - | "
        f"{fmt(segmented_soft_test.get('loglik_per_choice', float('nan')), 4)} | "
        f"{fmt(segmented_soft_test.get('accuracy', float('nan')), 3)} |",
        "",
        "Pooled specification:",
        "",
        "```",
        json.dumps(_solution_spec(pooled_train), indent=2, default=str),
        "```",
        "",
        "Class-specific specifications:",
        "",
        "```",
        json.dumps([_solution_spec(s) for s in class_solutions.values()],
                   indent=2, default=str),
        "```",
        "",
        f"Runtime: {runtime}",
        "",
        "## How to read this",
        "",
        "- The LC fit is a *fixed-share* EM fit; the ML classifier is trained on",
        "  its posterior labels.  CV scores are therefore pseudo-label scores,",
        "  not gold-standard classification accuracy.",
        "- Per-class searches use hard ML assignments; the soft arm mixes the",
        "  class-specific choice probabilities with the membership probabilities.",
        ("- The LC segmentation used the mode availability flags."
         if args.use_availability else
         "- Availability flags were constructed but not used in this run; pass "
         "`--use-availability` to let the LC fit use them.  The MNL search arms "
         "ignore availability until the Hessian SE path is fixed."),
        "- Test log-likelihood is the primary comparison because the pooled and",
        "  segmented arms have different parameter counts.",
    ]
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--classes", type=int, default=2,
                        help="number of latent classes (default 2)")
    parser.add_argument("--max-persons", type=int, default=None,
                        help="optional person sample for a quick run")
    parser.add_argument("--train-frac", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--p-val", type=float, default=0.10)
    parser.add_argument("--top-k", type=int, default=5,
                        help="membership covariates retained by the ML model")
    parser.add_argument("--ctrl", type=str, default="100,0.01,8,5",
                        help="SA control tuple tI,tF,steps,iter")
    parser.add_argument("--maxiter", type=int, default=120,
                        help="LC EM iterations")
    parser.add_argument("--lc-n-init", type=int, default=2)
    parser.add_argument("--no-refit-membership", action="store_true",
                        help="skip the LC refit with ML-selected covariates")
    parser.add_argument("--use-availability", action="store_true",
                        help="let the latent-class fit use the mode availability "
                             "flags (the MNL search arms still ignore them until "
                             "the availability Hessian SE path is fixed)")
    parser.add_argument("--joint", action="store_true",
                        help="also run the joint latent-class spec search")
    parser.add_argument("--out", type=str, default=None,
                        help="output directory (default benchmarks/outputs/...)")
    args = parser.parse_args(argv)

    ctrl = tuple(int(float(x)) if i != 1 else float(x)
                 for i, x in enumerate(args.ctrl.split(",")))
    if len(ctrl) != 4:
        parser.error("--ctrl must be four comma-separated numbers")

    ts = time.strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out) if args.out else (
        HERE / "outputs" / f"lc_ml_hhts_{ts}")
    out_dir.mkdir(parents=True, exist_ok=True)

    from SearchLibrium import (fit_latent_classes, discover_membership,
                               search_within_classes, search_joint_latent_class)

    runtime = {}
    t0 = time.time()
    _banner("1/5  Load HHTS mode-choice data")
    long_df, person_frame, meta = load_hhts_mode_data(
        max_persons=args.max_persons, seed=args.seed)
    runtime["data_sec"] = round(time.time() - t0, 1)

    _banner("2/5  Split by person")
    train, test, pf_train, pf_test = split_by_person(
        long_df, person_frame, train_frac=args.train_frac, seed=args.seed)

    _banner("3/5  Fit latent-class segmentation + discover membership")
    t0 = time.time()
    _lc_extra = {"avail_col": "avail"} if args.use_availability else {}
    lc_model = fit_latent_classes(
        train, LC_UTILITY, n_classes=args.classes,
        n_init=args.lc_n_init, maxiter=args.maxiter, class_maxiter=100,
        tol=1e-6, smart_init=True, seed=args.seed,
        membership_standardize=True,
        l2_penalty=0.1, l1_penalty=0.0, min_share=0.05, sort_classes=True,
        **_lc_extra)
    runtime["lc_fit_sec"] = round(time.time() - t0, 1)
    print(f"[LC] {lc_model.n_classes} classes, shares="
          f"{np.round(lc_model.class_probs, 3)}, BIC={lc_model.bic:,.1f}, "
          f"converged={lc_model.converged}", flush=True)

    t0 = time.time()
    discovery = discover_membership(
        lc_model, pf_train, candidate_vars=MEMBERSHIP_CANDIDATES,
        top_k=args.top_k, cv=5, random_state=args.seed)
    runtime["membership_sec"] = round(time.time() - t0, 1)
    print("\n" + discovery.summary(), flush=True)

    membership_refit = None
    if not args.no_refit_membership and discovery.selected_vars:
        _banner("3b/5  Refit LC with ML-selected membership covariates")
        t0 = time.time()
        try:
            lc_m = fit_latent_classes(
                train, LC_UTILITY, n_classes=args.classes,
                membership_vars=discovery.selected_vars,
                membership_intercept=True,
                n_init=1, maxiter=args.maxiter, class_maxiter=100,
                tol=1e-6, smart_init=True, seed=args.seed,
                membership_standardize=True,
                l2_penalty=0.1, l1_penalty=0.0, min_share=0.05,
                sort_classes=True, **_lc_extra)
            membership_refit = {
                "loglik": float(lc_m.loglik),
                "bic": float(lc_m.bic),
                "bic_delta": float(lc_m.bic - lc_model.bic),
                "converged": bool(lc_m.converged),
                "shares": [float(s) for s in np.asarray(lc_m.class_probs).ravel()],
                "gammas": (None if lc_m.class_gammas is None
                           else np.asarray(lc_m.class_gammas).round(4).tolist()),
                "membership_vars": list(lc_m.membership_vars or []),
            }
            print(f"[LC membership] BIC={lc_m.bic:,.1f} "
                  f"(delta={membership_refit['bic_delta']:+.1f}) "
                  f"converged={lc_m.converged}", flush=True)
        except Exception as exc:
            print(f"[LC membership] refit failed: {exc}", flush=True)
        runtime["membership_refit_sec"] = round(time.time() - t0, 1)

    _banner("4/5  Pooled SearchLibrium search")
    t0 = time.time()
    from SearchLibrium import Parameters, call_search

    pooled_params = Parameters(
        criterions=[("bic", -1)], df=train,
        varnames=list(SEARCH_UTILITY),
        asvarnames=list(SEARCH_UTILITY), isvarnames=[],
        choice_set=list(MODES), choices=train["choice"].to_numpy(),
        alt_var=train["alt"].to_numpy(), choice_id=train["choice_id"].to_numpy(),
        ind_id=train["ind_id"].to_numpy(), avail=train["avail"].to_numpy(),
        base_alt=MODES[0], models=["multinomial"], p_val=args.p_val,
        allow_random=False, allow_bcvars=False, allow_corvars=False)
    pooled_params.ps_intercept = False
    # NOTE: the MNL Hessian currently returns zero SEs when availability is
    # supplied through the search path; the pooled/class searches therefore
    # use the unrestricted choice set.  The LC segmentation still uses
    # availability, so the discovered classes reflect the realistic choice set.
    pooled_params.avail = None
    pooled_solution = call_search(
        pooled_params, algorithm="sa", ctrl=ctrl,
        output_dir=str(out_dir / "sa_pooled"), id_num="lcml_pooled")
    runtime["pooled_search_sec"] = round(time.time() - t0, 1)

    _banner("5/5  Class-specific SearchLibrium searches")
    t0 = time.time()
    class_assignment = pd.Series(
        discovery.hard_labels, index=pd.Index(lc_model.panel_ids))
    class_solutions = search_within_classes(
        train, class_assignment,
        utility_vars=SEARCH_UTILITY, choice_set=MODES,
        p_val=args.p_val, algorithm="sa", ctrl=ctrl,
        output_dir=str(out_dir / "sa_classes"),
        allow_random=False)
    runtime["class_search_sec"] = round(time.time() - t0, 1)

    class_solutions = {int(k): v for k, v in class_solutions.items()}
    segmented_train_loglik = 0.0
    segmented_train_n = 0
    segmented_train_choices = 0
    train_predictions = []
    for cls, sol in class_solutions.items():
        people = set(class_assignment.index[class_assignment == cls])
        sub = train[train["ind_id"].isin(people)]
        sc = score_mnl_solution(sol, sub)
        segmented_train_loglik += sc["loglik"]
        segmented_train_n += sc["n"]
        segmented_train_choices += sc.get("n_choices", 0)
        train_predictions.append(sc)
    segmented_train = {
        "loglik": float(segmented_train_loglik),
        "n": int(segmented_train_n),
        "n_choices": int(segmented_train_choices),
        "loglik_per_choice": float(
            segmented_train_loglik / max(segmented_train_choices, 1)),
        "sum_bic": float(sum(
            float(s.get("bic", np.nan)) for s in class_solutions.values()
            if s is not None)),
        "per_class": train_predictions,
    }

    _banner("Evaluate on held-out persons")
    pooled_test = score_mnl_solution(pooled_solution, test)
    segmented_test = score_segmented(
        test, pf_test, discovery, class_solutions, pooled_solution)
    segmented_soft_test = score_segmented_soft(
        test, pf_test, discovery, class_solutions, pooled_solution)
    print(f"[test] pooled   ll/choice={pooled_test['loglik_per_choice']:.4f} "
          f"acc={pooled_test['accuracy']:.3f}", flush=True)
    print(f"[test] segmented ll/choice={segmented_test['loglik_per_choice']:.4f} "
          f"acc={segmented_test['accuracy']:.3f}", flush=True)
    print(f"[test] segmented-soft ll/choice="
          f"{segmented_soft_test['loglik_per_choice']:.4f} "
          f"acc={segmented_soft_test['accuracy']:.3f}", flush=True)

    joint_result = None
    if args.joint:
        _banner("Optional: joint latent-class specification search")
        t0 = time.time()
        try:
            joint_sol = search_joint_latent_class(
                train, discovery, utility_vars=SEARCH_UTILITY,
                choice_set=MODES, p_val=args.p_val,
                algorithm="sa", ctrl=ctrl,
                output_dir=str(out_dir / "sa_joint"))
            joint_result = _solution_spec(joint_sol)
            print(f"[joint] BIC={joint_sol.get('bic')} "
                  f"converged={joint_sol.get('converged')}", flush=True)
        except Exception as exc:
            print(f"[joint] failed: {exc}", flush=True)
        runtime["joint_search_sec"] = round(time.time() - t0, 1)

    _banner("Write outputs")
    results = write_outputs(
        out_dir, args=args, meta=meta, lc_model=lc_model,
        discovery=discovery, membership_refit=membership_refit,
        pooled_train=_solution_spec(pooled_solution), pooled_test=pooled_test,
        class_solutions=class_solutions, segmented_train=segmented_train,
        segmented_test=segmented_test, segmented_soft_test=segmented_soft_test,
        runtime=runtime)
    if joint_result is not None:
        results["joint"] = joint_result
        (out_dir / "results.json").write_text(json.dumps(results, indent=2),
                                           encoding="utf-8")

    print(f"\nReport: {out_dir / 'report.md'}", flush=True)
    print(f"Results: {out_dir / 'results.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
