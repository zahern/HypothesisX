"""Stress-test the HHTS ML-membership latent-class workflow.

Focus: the reported ``BIC 29,129 -> 23,960`` improvement is a *negative BIC
delta* (lower is better), not a negative BIC.  This script re-runs the
comparison across seeds, checks the BIC arithmetic against the fitted
parameter count, adds a placebo-membership arm (permuted covariates), and
scores the fitted latent-class models on held-out people.

Usage
-----
    python benchmarks/lc_ml_hhts_stress.py --seeds 0,1,2
    python benchmarks/lc_ml_hhts_stress.py --seeds 0,1,2 --with-search
    python benchmarks/lc_ml_hhts_stress.py --seeds 0 --init-sweep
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

try:
    from lc_ml_hhts import (  # noqa: E402
        LC_UTILITY, MEMBERSHIP_CANDIDATES, MODES, SEARCH_UTILITY,
        load_hhts_mode_data, score_mnl_solution, split_by_person,
    )
except ImportError:  # when imported as benchmarks.lc_ml_hhts_stress
    from benchmarks.lc_ml_hhts import (  # noqa: E402
        LC_UTILITY, MEMBERSHIP_CANDIDATES, MODES, SEARCH_UTILITY,
        load_hhts_mode_data, score_mnl_solution, split_by_person,
    )
from SearchLibrium import (  # noqa: E402
    Parameters, call_search, discover_membership, fit_latent_classes,
    search_within_classes,
)


def _as_array(model, name):
    value = getattr(model, name, None)
    return None if value is None else np.asarray(value, dtype=float)


def lc_parameter_check(model) -> dict:
    """Recompute BIC from the fitted parameter count and check it matches."""
    n_panels = int(model.sample_size)
    n_beta = int(np.asarray(model.coeff_est).size)
    has_membership = bool(
        getattr(model, "_has_membership", False)
        and getattr(model, "class_gammas", None) is not None
        and getattr(model, "optimise_membership", False))
    n_gamma = int(np.asarray(model.class_gammas).size) if has_membership else 0
    n_shares = 0 if n_gamma > 0 else max(0, int(model.n_classes) - 1)
    expected = n_beta + n_gamma + n_shares
    bic_formula = float(np.log(n_panels) * expected - 2.0 * float(model.loglik))
    return {
        "n_panels": n_panels,
        "n_beta": n_beta,
        "n_gamma": n_gamma,
        "n_share": n_shares,
        "num_params_reported": int(model.num_params),
        "num_params_expected": expected,
        "bic_reported": float(model.bic),
        "bic_formula": bic_formula,
        "bic_formula_ok": bool(abs(bic_formula - float(model.bic)) < 1e-6),
        "loglik": float(model.loglik),
    }


def score_latent_class_model(
    model,
    frame: pd.DataFrame,
    person_frame: pd.DataFrame,
    *,
    choice_col: str = "choice",
    alt_col: str = "alt",
    id_col: str = "choice_id",
    panel_col: str = "ind_id",
    avail_col: str | None = None,
) -> dict:
    """Held-out log-likelihood / accuracy for a fitted latent-class model."""
    varnames = list(model.varnames)
    use = frame[[id_col, alt_col, panel_col, choice_col] + varnames].copy()
    if avail_col and avail_col in frame.columns:
        use[avail_col] = frame[avail_col].to_numpy()
        avail = use[avail_col].to_numpy(dtype=float)
    else:
        avail = None
    use["_orig_order"] = np.arange(len(use))
    use = use.sort_values([id_col, alt_col]).reset_index(drop=True)
    ids = use[id_col].to_numpy()
    alts = use[alt_col].to_numpy()
    if avail is not None:
        avail = avail[use["_orig_order"].to_numpy()]

    unique_ids, counts = np.unique(ids, return_counts=True)
    j = int(model.J)
    if np.any(counts != j):
        raise ValueError("held-out frame is not balanced by choice id")
    n = len(unique_ids)
    x = use[varnames].to_numpy(dtype=float).reshape(n, j, len(varnames))
    y = use[choice_col].to_numpy(dtype=float).reshape(n, j)
    chosen = y.argmax(axis=1)
    avail3 = (None if avail is None else avail.reshape(n, j))

    # Class-specific choice probabilities.
    probs = []
    for c in range(int(model.n_classes)):
        beta = (model.class_betas[c] if isinstance(model.class_betas, list)
                else np.asarray(model.class_betas)[c])
        idx = model._class_specs[c]
        util = np.einsum("njk,k->nj", x[:, :, idx], np.asarray(beta, dtype=float))
        if avail3 is not None:
            util = np.where(avail3 > 0, util, -1e300)
        util -= util.max(axis=1, keepdims=True)
        p = np.exp(util)
        p /= np.clip(p.sum(axis=1, keepdims=True), 1e-300, None)
        probs.append(p)
    probs = np.stack(probs, axis=1)  # (N, C, J)

    # Membership priors for the held-out people.
    gammas = _as_array(model, "class_gammas")
    if gammas is not None and getattr(model, "_has_membership", False):
        mvar = list(model.membership_vars or [])
        panel_per_case = (use.drop_duplicates(id_col)
                          .set_index(id_col)[panel_col]
                          .reindex(unique_ids))
        pf = person_frame.reindex(panel_per_case.to_numpy())
        cols = []
        for v in mvar:
            if v == "_inter":
                cols.append(np.ones(n))
            else:
                cols.append(pd.to_numeric(pf[v], errors="coerce")
                            .fillna(0.0).to_numpy(float))
        xm = np.column_stack(cols) if cols else np.zeros((n, 0))
        std = getattr(model, "_memb_standardize_", None)
        if std is not None:
            mu = np.asarray(std.get("mean", []), dtype=float)
            sd = np.asarray(std.get("std", []), dtype=float)
            if mu.size == xm.shape[1] and sd.size == xm.shape[1]:
                start = 1 if mvar and mvar[0] == "_inter" else 0
                xm[:, start:] = (xm[:, start:] - mu[start:]) / sd[start:]
        logits = np.zeros((n, int(model.n_classes)))
        g = np.asarray(gammas, dtype=float)
        logits[:, :g.shape[0]] = xm @ g.T
        logits -= logits.max(axis=1, keepdims=True)
        priors = np.exp(logits)
        priors /= priors.sum(axis=1, keepdims=True)
    else:
        priors = np.tile(np.asarray(model.class_probs, dtype=float).ravel(), (n, 1))

    p_chosen = np.einsum("nc,ncj,nj->n", priors, probs,
                         np.eye(j)[chosen])
    p_mix = np.einsum("nc,ncj->nj", priors, probs)
    loglik = float(np.log(np.clip(p_chosen, 1e-300, None)).sum())
    acc = float(np.mean(p_mix.argmax(axis=1) == chosen))
    return {
        "loglik": loglik,
        "n": int(n),
        "loglik_per_choice": float(loglik / max(n, 1)),
        "accuracy": acc,
    }


def add_placebo_columns(
    train: pd.DataFrame,
    selected_vars: list[str],
    *,
    seed: int,
) -> tuple[pd.DataFrame, list[str]]:
    rng = np.random.default_rng(seed)
    out = train.copy()
    first = out.drop_duplicates("ind_id").set_index("ind_id")
    placebo = []
    for var in selected_vars:
        name = f"{var}__placebo"
        vals = first[var].to_numpy()
        perm = rng.permutation(vals)
        mapping = dict(zip(first.index.to_numpy(), perm))
        out[name] = out["ind_id"].map(mapping).to_numpy()
        placebo.append(name)
    return out, placebo


def fit_pair(train, test, pf_train, pf_test, args, seed: int) -> dict:
    fixed = fit_latent_classes(
        train, LC_UTILITY, n_classes=args.classes,
        n_init=args.fixed_init, maxiter=args.maxiter, class_maxiter=100,
        tol=1e-6, smart_init=True, seed=seed,
        membership_standardize=True,
        l2_penalty=0.1, l1_penalty=0.0, min_share=0.05,
        sort_classes=True)
    disc = discover_membership(
        fixed, pf_train, candidate_vars=MEMBERSHIP_CANDIDATES,
        top_k=args.top_k, cv=5, random_state=seed,
        n_estimators=300, importance_repeats=3)
    membership = fit_latent_classes(
        train, LC_UTILITY, n_classes=args.classes,
        membership_vars=disc.selected_vars,
        membership_intercept=True,
        n_init=args.member_init, maxiter=args.maxiter, class_maxiter=100,
        tol=1e-6, smart_init=True, seed=seed,
        membership_standardize=True,
        l2_penalty=0.1, l1_penalty=0.0, min_share=0.05,
        sort_classes=True)

    train_p, placebo_vars = add_placebo_columns(
        train, disc.selected_vars, seed=seed + 991)
    placebo = fit_latent_classes(
        train_p, LC_UTILITY, n_classes=args.classes,
        membership_vars=placebo_vars,
        membership_intercept=True,
        n_init=1, maxiter=args.maxiter, class_maxiter=100,
        tol=1e-6, smart_init=True, seed=seed,
        membership_standardize=True,
        l2_penalty=0.1, l1_penalty=0.0, min_share=0.05,
        sort_classes=True)

    fs = lc_parameter_check(fixed)
    ms = lc_parameter_check(membership)
    ps = lc_parameter_check(placebo)
    delta_loglik = ms["loglik"] - fs["loglik"]
    delta_params = ms["num_params_expected"] - fs["num_params_expected"]
    delta_bic = ms["bic_reported"] - fs["bic_reported"]
    placebo_delta_bic = ps["bic_reported"] - fs["bic_reported"]
    # Analytic delta-BIC identity: ΔBIC = Δk*ln(n) - 2*Δloglik.
    delta_bic_formula = (delta_params * np.log(fs["n_panels"])
                         - 2.0 * delta_loglik)

    fixed_test = score_latent_class_model(fixed, test, pf_test)
    member_test = score_latent_class_model(membership, test, pf_test)

    return {
        "seed": seed,
        "fixed_bic": fs["bic_reported"],
        "fixed_loglik": fs["loglik"],
        "fixed_params": fs["num_params_expected"],
        "fixed_bic_formula_ok": fs["bic_formula_ok"],
        "member_bic": ms["bic_reported"],
        "member_loglik": ms["loglik"],
        "member_params": ms["num_params_expected"],
        "member_bic_formula_ok": ms["bic_formula_ok"],
        "delta_loglik": delta_loglik,
        "delta_params": delta_params,
        "delta_bic": delta_bic,
        "delta_bic_formula": delta_bic_formula,
        "delta_bic_formula_ok": bool(abs(delta_bic - delta_bic_formula) < 1e-6),
        "placebo_bic": ps["bic_reported"],
        "placebo_delta_bic": placebo_delta_bic,
        "placebo_loglik": ps["loglik"],
        "selected_vars": ", ".join(disc.selected_vars),
        "ml_cv_auc": float(disc.cv_auc),
        "ml_cv_accuracy": float(disc.cv_accuracy),
        "fixed_test_ll_per_choice": fixed_test["loglik_per_choice"],
        "fixed_test_accuracy": fixed_test["accuracy"],
        "member_test_ll_per_choice": member_test["loglik_per_choice"],
        "member_test_accuracy": member_test["accuracy"],
        "delta_test_ll_per_choice": (member_test["loglik_per_choice"]
                                     - fixed_test["loglik_per_choice"]),
        "fixed_shares": ", ".join(
            f"{s:.3f}" for s in np.asarray(fixed.class_probs).ravel()),
        "member_shares": ", ".join(
            f"{s:.3f}" for s in np.asarray(membership.class_probs).ravel()),
        "_fixed_model": fixed,
        "_member_model": membership,
        "_placebo_model": placebo,
        "_discovery": disc,
    }


def search_arms(train, test, pf_test, discovery, args, seed: int) -> dict:
    pooled_params = Parameters(
        criterions=[("bic", -1)], df=train,
        varnames=list(SEARCH_UTILITY),
        asvarnames=list(SEARCH_UTILITY), isvarnames=[],
        choice_set=list(MODES), choices=train["choice"].to_numpy(),
        alt_var=train["alt"].to_numpy(), choice_id=train["choice_id"].to_numpy(),
        ind_id=train["ind_id"].to_numpy(), base_alt=MODES[0],
        models=["multinomial"], p_val=args.p_val,
        allow_random=False, allow_bcvars=False, allow_corvars=False)
    pooled_params.ps_intercept = False
    pooled = call_search(
        pooled_params, algorithm="sa", ctrl=args.ctrl,
        output_dir=str(args.out_dir / f"seed{seed}" / "pooled"),
        id_num=f"stress_pooled_{seed}")

    assignment = pd.Series(
        discovery.hard_labels, index=pd.Index(
            discovery.person_ids if discovery.person_ids is not None
            else np.arange(len(discovery.hard_labels))))
    class_solutions = search_within_classes(
        train, assignment, utility_vars=SEARCH_UTILITY, choice_set=MODES,
        p_val=args.p_val, algorithm="sa", ctrl=args.ctrl,
        output_dir=str(args.out_dir / f"seed{seed}" / "classes"),
        allow_random=False)

    pooled_test = score_mnl_solution(pooled, test)
    pooled_test["loglik_per_choice"] = pooled_test["loglik"] / max(
        pooled_test["n"], 1)
    total_ll, total_n, total_choices, correct = 0.0, 0, 0, 0.0
    proba = discovery.predict_proba(pf_test)
    cls = proba.argmax(axis=1)
    assign = pd.Series(cls, index=pf_test.index)
    for c, sol in class_solutions.items():
        people = set(assign.index[assign == c])
        sub = test[test["ind_id"].isin(people)]
        sc = score_mnl_solution(sol, sub)
        if np.isfinite(sc["loglik"]):
            total_ll += sc["loglik"]
        total_n += sc["n"]
        total_choices += sc.get("n_choices", 0)
        if np.isfinite(sc["accuracy"]):
            correct += sc["accuracy"] * sc["n"]
    return {
        "search_pooled_test_ll": pooled_test["loglik_per_choice"],
        "search_pooled_test_acc": pooled_test["accuracy"],
        "search_seg_test_ll": float(total_ll / max(total_choices, 1)),
        "search_seg_test_acc": float(correct / max(total_n, 1)),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--classes", type=int, default=2)
    parser.add_argument("--max-persons", type=int, default=None)
    parser.add_argument("--train-frac", type=float, default=0.7)
    parser.add_argument("--maxiter", type=int, default=120)
    parser.add_argument("--fixed-init", type=int, default=2)
    parser.add_argument("--member-init", type=int, default=1)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--p-val", type=float, default=0.10)
    parser.add_argument("--ctrl", type=str, default="100,0.01,8,5")
    parser.add_argument("--with-search", action="store_true")
    parser.add_argument("--init-sweep", action="store_true")
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args(argv)
    args.seeds = [int(s.strip()) for s in str(args.seeds).split(",")
                  if s.strip()]
    ctrl = tuple(int(float(x)) if i != 1 else float(x)
                 for i, x in enumerate(args.ctrl.split(",")))
    if len(ctrl) != 4:
        parser.error("--ctrl must be four comma-separated numbers")
    args.ctrl = ctrl

    ts = time.strftime("%Y%m%d_%H%M%S")
    args.out_dir = Path(args.out) if args.out else (
        HERE / "outputs" / f"lc_ml_hhts_stress_{ts}")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print("[stress] loading HHTS mode data ...", flush=True)
    long_df, person_frame, meta = load_hhts_mode_data(
        max_persons=args.max_persons, seed=args.seeds[0])

    rows = []
    init_rows = []
    for i, seed in enumerate(args.seeds):
        print(f"\n[stress] seed {seed} ({i + 1}/{len(args.seeds)})", flush=True)
        train, test, pf_train, pf_test = split_by_person(
            long_df, person_frame, train_frac=args.train_frac, seed=seed)
        t0 = time.time()
        row = fit_pair(train, test, pf_train, pf_test, args, seed)
        row["fit_sec"] = round(time.time() - t0, 1)
        if args.with_search:
            t0 = time.time()
            row.update(search_arms(train, test, pf_test, row["_discovery"],
                                   args, seed))
            row["search_sec"] = round(time.time() - t0, 1)
        rows.append({k: v for k, v in row.items() if not k.startswith("_")})
        print(pd.DataFrame([rows[-1]]).T.to_string(header=False), flush=True)

        if args.init_sweep and i == 0:
            print("[stress] init sweep on first seed ...", flush=True)
            for n_init in (1, 2, 5, 10):
                fixed = fit_latent_classes(
                    train, LC_UTILITY, n_classes=args.classes,
                    n_init=n_init, maxiter=args.maxiter, class_maxiter=100,
                    tol=1e-6, smart_init=True, seed=seed,
                    membership_standardize=True,
                    l2_penalty=0.1, l1_penalty=0.0, min_share=0.05,
                    sort_classes=True)
                init_rows.append({
                    "arm": "fixed", "seed": seed, "n_init": n_init,
                    "loglik": fixed.loglik, "bic": fixed.bic,
                    "params": fixed.num_params,
                    "converged": fixed.converged,
                })
            for n_init in (1, 2, 3):
                member = fit_latent_classes(
                    train, LC_UTILITY, n_classes=args.classes,
                    membership_vars=row["selected_vars"].split(", "),
                    membership_intercept=True,
                    n_init=n_init, maxiter=args.maxiter, class_maxiter=100,
                    tol=1e-6, smart_init=True, seed=seed,
                    membership_standardize=True,
                    l2_penalty=0.1, l1_penalty=0.0, min_share=0.05,
                    sort_classes=True)
                init_rows.append({
                    "arm": "membership", "seed": seed, "n_init": n_init,
                    "loglik": member.loglik, "bic": member.bic,
                    "params": member.num_params,
                    "converged": member.converged,
                })

    results = pd.DataFrame(rows)
    results.to_csv(args.out_dir / "stress_results.csv", index=False)
    if init_rows:
        pd.DataFrame(init_rows).to_csv(
            args.out_dir / "init_sweep.csv", index=False)

    summary_cols = [
        "fixed_bic", "member_bic", "delta_bic", "delta_loglik",
        "delta_params", "placebo_delta_bic", "ml_cv_auc", "ml_cv_accuracy",
        "fixed_test_ll_per_choice", "member_test_ll_per_choice",
        "delta_test_ll_per_choice", "fixed_test_accuracy",
        "member_test_accuracy",
    ]
    summary = results[[c for c in summary_cols if c in results]].agg(
        ["mean", "std", "min", "max"]).T
    summary.to_csv(args.out_dir / "stress_summary.csv")

    lines = [
        "# HHTS ML-membership latent-class stress test",
        "",
        f"- Seeds: {args.seeds}",
        f"- Classes: {args.classes}",
        f"- Data: {meta['n_tours']:,} tours / {meta['n_persons']:,} persons",
        f"- Train share: {args.train_frac}",
        "",
        "## BIC arithmetic",
        "",
        "`delta_bic` is the *difference* `BIC(membership) - BIC(fixed)`; a",
        "negative value is an improvement.  `bic_formula_ok` re-computes",
        "`ln(n_panels) * num_params - 2 * loglik` from the fitted parameter",
        "count and checks it against the model's reported BIC.",
        "",
        "| Seed | Fixed BIC | Membership BIC | Delta BIC | Delta loglik | Delta params | Placebo delta BIC | Formula OK |",
        "|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for _, r in results.iterrows():
        lines.append(
            f"| {int(r['seed'])} | {r['fixed_bic']:,.2f} | "
            f"{r['member_bic']:,.2f} | {r['delta_bic']:+,.2f} | "
            f"{r['delta_loglik']:+,.2f} | {int(r['delta_params'])} | "
            f"{r['placebo_delta_bic']:+,.2f} | "
            f"{bool(r['fixed_bic_formula_ok'] and r['member_bic_formula_ok'])} |")
    lines += [
        "",
        "## Held-out latent-class performance",
        "",
        "| Seed | Fixed LL/choice | Membership LL/choice | Delta LL/choice | Fixed acc | Membership acc | ML AUC |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in results.iterrows():
        lines.append(
            f"| {int(r['seed'])} | {r['fixed_test_ll_per_choice']:.4f} | "
            f"{r['member_test_ll_per_choice']:.4f} | "
            f"{r['delta_test_ll_per_choice']:+.4f} | "
            f"{r['fixed_test_accuracy']:.3f} | "
            f"{r['member_test_accuracy']:.3f} | {r['ml_cv_auc']:.3f} |")
    lines += [
        "",
        "## Aggregate",
        "",
        "```",
        summary.round(4).to_string(),
        "```",
    ]
    if args.with_search and "search_seg_test_ll" in results:
        lines += [
            "",
            "## Search arms",
            "",
            "| Seed | Pooled LL/choice | Segmented LL/choice | Pooled acc | Segmented acc |",
            "|---:|---:|---:|---:|---:|",
        ]
        for _, r in results.iterrows():
            lines.append(
                f"| {int(r['seed'])} | {r['search_pooled_test_ll']:.4f} | "
                f"{r['search_seg_test_ll']:.4f} | "
                f"{r['search_pooled_test_acc']:.3f} | "
                f"{r['search_seg_test_acc']:.3f} |")
    if init_rows:
        lines += [
            "",
            "## Initialisation sweep (first seed)",
            "",
            "A large membership gain should survive more fixed-share starts.",
            "",
            "```",
            pd.DataFrame(init_rows).round(4).to_string(index=False),
            "```",
        ]
    lines += [
        "",
        "## Reading the result",
        "",
        "- BIC is positive in both arms.  The negative number is only the",
        "  `delta_bic` (membership minus fixed); lower BIC is better.",
        "- The delta decomposes exactly into `delta_params * ln(n) -",
        "  2 * delta_loglik`.",
        "- The placebo arm permutes the selected membership covariates within",
        "  people.  It keeps the parameter penalty but destroys the signal, so",
        "  its BIC should not improve like the real membership model.",
        "- Held-out latent-class log-likelihood is the cleanest check that the",
        "  membership equation generalises rather than memorising the training",
        "  classes.",
    ]
    (args.out_dir / "stress_report.md").write_text(
        "\n".join(lines), encoding="utf-8")
    print(f"\n[stress] report: {args.out_dir / 'stress_report.md'}",
          flush=True)
    print(f"[stress] results: {args.out_dir / 'stress_results.csv'}",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
