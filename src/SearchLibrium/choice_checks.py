"""Checks on choice data and utility terms, to run before estimation.

A rank or condition-number test catches a model that cannot be estimated.  The
problems here pass that test: the model converges, but its table is misread or
its fit is overstated.

* ``component``: a total sits next to one of its own parts, so the part's
  coefficient is a difference and not an effect.
* ``interchangeable``: two terms are nearly the same variable within choice
  sets, so neither coefficient can be read on its own.
* ``no_variation``: a term is constant within every choice set.
* ``duplicate_alternatives``: one place is listed under two names.
* ``outcome_derived``: an attraction measure was counted from the choices the
  model explains.
* ``mixed_people``: a fixed trait changes within a person id.  If the id joins
  trips of different people, it breaks grouped cross-validation and clustered standard errors.

Every check reports and leaves the data alone.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

import numpy as np

#: Within-choice-set correlation from which two terms count as one variable.
CORRELATION_LIMIT = 0.95

#: Fewer alternatives than this can share a ranking with the choices by chance.
MIN_RANKED_ALTERNATIVES = 6


@dataclass(frozen=True)
class Finding:
    """One problem: what kind, which terms or alternatives, and what to do."""

    kind: str
    terms: tuple[str, ...]
    message: str


def _is_component(total, part, available) -> bool:
    """Whether ``part`` is ``total`` on some alternatives and zero on the rest.

    A traveller-group interaction also copies its main effect, but for whole
    choice sets.  That is an ordinary specification, so the on/off pattern has
    to vary inside a choice set.
    """
    used = available & (total != 0)
    on = used & (part != 0)
    if not on.any() or np.any(part[available & ~on] != 0):
        return False
    if not np.allclose(part[on], total[on]):
        return False
    return bool(np.any(on.any(axis=1) & (used & ~on).any(axis=1)))


def check_terms(X, names: Sequence[str], availability=None,
                correlation_limit: float = CORRELATION_LIMIT) -> list[Finding]:
    """Check the utility terms of a design with shape (cases, alternatives, terms).

    Values of unavailable alternatives are ignored and may be blank.
    """
    X = np.asarray(X, float)
    names = list(names)
    if X.ndim != 3 or X.shape[2] != len(names):
        raise ValueError("X must have shape (cases, alternatives, len(names))")
    available = (np.ones(X.shape[:2], bool) if availability is None
                 else np.asarray(availability, bool))
    X = np.where(available[..., None], X, 0.0)
    blank = ~np.isfinite(X).all(axis=(0, 1))
    if blank.any():
        raise ValueError("missing or infinite values in "
                         + ", ".join(np.array(names, str)[blank]))
    weight = available / available.sum(axis=1, keepdims=True)
    centred = (X - np.einsum("nj,njk->nk", weight, X)[:, None, :])[available]
    length = np.sqrt((centred ** 2).sum(axis=0))
    values = X[available]
    product = values.T @ values
    scale = np.sqrt(np.diag(product))
    flat = length <= 1e-10 * np.maximum(scale, 1.0)
    findings = [Finding("no_variation", (names[k],),
                        f"{names[k]} does not vary within any choice set, so "
                        "it has no effect on choice; interact it with an "
                        "alternative attribute or drop it")
                for k in np.flatnonzero(flat)]
    unit = centred / np.where(flat, 1.0, length)
    correlation = unit.T @ unit
    # A part p of a total t has p * t == p * p everywhere.  Few pairs meet even
    # the sum of that, so the row-by-row comparison runs for those only.
    may_be_part = np.isclose(product, np.diag(product), rtol=1e-4, atol=0.0)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if flat[i] or flat[j]:
                continue
            for total, part in ((i, j), (j, i)):
                if may_be_part[total, part] and _is_component(
                        X[..., total], X[..., part], available):
                    t, p = names[total], names[part]
                    findings.append(Finding(
                        "component", (t, p),
                        f"{p} is part of {t}, so the coefficient of {p} is the "
                        f"difference between that part and the rest of {t}, "
                        f"not the effect of {p}; use the two parts instead "
                        f"({p} and {t} - {p})"))
            r = correlation[i, j]
            if abs(r) >= correlation_limit:
                findings.append(Finding(
                    "interchangeable", (names[i], names[j]),
                    f"{names[i]} and {names[j]} correlate at {r:.2f} within "
                    "choice sets, so their separate coefficients are not "
                    "reliable; keep one or combine them"))
    return findings


def _name_words(name) -> frozenset[str]:
    words = re.findall(r"\w+", str(name).upper())
    return frozenset("ST" if word == "SAINT" else word for word in words)


def duplicate_alternatives(names: Sequence, distances) -> list[Finding]:
    """Pairs of alternatives that may be one place listed twice.

    A pair is reported when one name contains the other and the two are closer
    than the typical (median) nearest-neighbour distance.  Some real neighbours
    qualify, such as a suburb and its western half, so the pairs are for review.
    """
    names = [str(name) for name in names]
    d = np.array(distances, float)
    if d.shape != (len(names), len(names)):
        raise ValueError("distances must be a square matrix matching names")
    np.fill_diagonal(d, np.inf)
    typical = np.median(d.min(axis=1))
    words = [_name_words(name) for name in names]
    return [Finding("duplicate_alternatives", (names[i], names[j]),
                    f"{names[i]!r} and {names[j]!r} have similar names and are "
                    f"{d[i, j]:.3g} apart (typical neighbour: {typical:.3g}); "
                    "if they are one place, merge them")
            for i, j in zip(*np.nonzero(np.triu(d < typical)))
            if words[i] and words[j]
            and (words[i] <= words[j] or words[j] <= words[i])]


def _outcome_derived(frame, terms, alternative, choice) -> list[Finding]:
    """Alternative attributes that rank alternatives as the choices do."""
    by_alternative = frame.groupby(alternative, observed=True)
    chosen = by_alternative[choice].sum()
    if len(chosen) < MIN_RANKED_ALTERNATIVES or chosen.nunique() < 3:
        return []
    findings = []
    for term in terms:
        if by_alternative[term].nunique().max() > 1:
            continue
        rank = by_alternative[term].first().corr(chosen, method="spearman")
        if rank >= CORRELATION_LIMIT:
            findings.append(Finding(
                "outcome_derived", (term,),
                f"{term} ranks the alternatives almost exactly as the observed "
                f"choices do (rank correlation {rank:.2f}); if it was counted "
                "from these choices, the fit is overstated, so rebuild it from "
                "the training trips of each fold or use an independent source"))
    return findings


def _mixed_people(frame, person, columns) -> list[Finding]:
    varying = frame.groupby(person, observed=True)[list(columns)].nunique(
        dropna=False) > 1
    return [Finding("mixed_people", (column,),
                    f"{column} changes within {int(varying[column].sum())} "
                    f"value(s) of {person}: either {column} is recorded "
                    f"inconsistently or {person} joins different people, and "
                    "then grouped folds and clustered errors are wrong")
            for column in columns if varying[column].any()]


def check_choice_data(frame, terms: Sequence[str], *, case: str,
                      alternative: str, choice: str, person: str | None = None,
                      person_columns: Sequence[str] = (),
                      max_cells: int = 20_000_000) -> list[Finding]:
    """Check a long data frame with one row per case and available alternative.

    ``person_columns`` are fixed traits such as age group or gender; they are
    used to test whether ``person`` really identifies one person.  To bound the
    memory, terms are compared on evenly spaced cases once cases x alternatives
    x terms exceeds ``max_cells``.
    """
    terms = list(terms)
    if frame[[case, alternative]].isna().any(axis=None):
        raise ValueError(f"missing values in {case} or {alternative}")
    if frame.duplicated([case, alternative]).any():
        raise ValueError("an alternative appears twice in a choice set")
    if not (frame.groupby(case, observed=True)[choice].sum() == 1).all():
        raise ValueError("each case needs exactly one chosen alternative")
    rows, cases = frame[case].factorize()
    columns, alternatives = frame[alternative].factorize()
    step = -(-len(cases) * len(alternatives) * max(len(terms), 1) // max_cells)
    used = rows % step == 0
    rows, columns = rows[used] // step, columns[used]
    X = np.zeros((rows.max() + 1, len(alternatives), len(terms)))
    available = np.zeros(X.shape[:2], bool)
    X[rows, columns] = frame.loc[used, terms].to_numpy(float)
    available[rows, columns] = True
    findings = check_terms(X, terms, available)
    if step > 1:
        # A rare term can look constant in the cases that were compared.
        by_case = frame.groupby(case, observed=True)
        findings = [f for f in findings if f.kind != "no_variation"
                    or by_case[f.terms[0]].nunique().max() <= 1]
    findings += _outcome_derived(frame, terms, alternative, choice)
    if person is not None:
        findings += _mixed_people(frame, person, person_columns)
    return findings


__all__ = ["Finding", "check_choice_data", "check_terms",
           "duplicate_alternatives"]
