"""Expanded ACDC2 accessibility variables for destination-choice models."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np


@dataclass(frozen=True)
class ACDC2Features:
    """Site-level expanded ACDC2 variables."""

    complement: np.ndarray
    substitute: np.ndarray
    accessibility: np.ndarray
    attributes: np.ndarray
    site_ids: np.ndarray
    attribute_names: tuple[str, ...]

    @property
    def feature_names(self) -> tuple[str, ...]:
        """Return feature names in the same order as :meth:`as_matrix`."""
        return tuple(f"AC_{x}" for x in self.attribute_names) + tuple(
            f"AS_{x}" for x in self.attribute_names
        )

    def as_matrix(self) -> np.ndarray:
        """Return the concatenated ``[AC | AS]`` feature matrix."""
        return np.concatenate((self.complement, self.substitute), axis=1)

    def to_dict(self) -> dict[str, np.ndarray]:
        """Return each generated variable by name."""
        matrix = self.as_matrix()
        return {name: matrix[:, i].copy() for i, name in enumerate(self.feature_names)}


def _validate(attributes, distances, attribute_names, site_ids):
    b = np.asarray(attributes, dtype=np.float64)
    d = np.asarray(distances, dtype=np.float64)
    if b.ndim != 2 or b.shape[0] < 2 or b.shape[1] < 1:
        raise ValueError("attributes must have shape (at least 2 sites, at least 1 attribute)")
    k, g = b.shape
    if d.shape != (k, k):
        raise ValueError(f"distances must have shape ({k}, {k})")
    if not np.all(np.isfinite(b)) or np.any(b < 0):
        raise ValueError("attributes must be finite and non-negative")
    mask = ~np.eye(k, dtype=bool)
    if not np.all(np.isfinite(d[mask])) or np.any(d[mask] <= 0):
        raise ValueError("off-diagonal distances must be finite and strictly positive")
    diagonal = np.diag(d)
    if not np.all(np.isfinite(diagonal)):
        raise ValueError("diagonal distances must be finite")
    if np.any(diagonal < 0):
        raise ValueError("diagonal distances cannot be negative")
    names = tuple(f"g{i + 1}" for i in range(g)) if attribute_names is None else tuple(map(str, attribute_names))
    if len(names) != g or len(set(names)) != g or any(not x for x in names):
        raise ValueError("attribute_names must be non-empty, unique, and match attribute columns")
    ids = np.arange(k) if site_ids is None else np.asarray(site_ids)
    if ids.shape != (k,) or np.unique(ids).size != k:
        raise ValueError("site_ids must match the sites and be unique")
    return b, d, names, ids


def expanded_acdc2(
    attributes: np.ndarray,
    distances: np.ndarray,
    *,
    attribute_names: Iterable[str] | None = None,
    site_ids: np.ndarray | None = None,
    substitute_threshold: float = 0.0,
    distance_power: float = 1.0,
) -> ACDC2Features:
    """Compute A=(K-1)^-1 sum(k!=j) B_kg/d_jk^p, then split A into AC and AS."""
    b, d, names, ids = _validate(attributes, distances, attribute_names, site_ids)
    if not np.isfinite(substitute_threshold) or substitute_threshold < 0:
        raise ValueError("substitute_threshold must be finite and non-negative")
    if not np.isfinite(distance_power) or distance_power <= 0:
        raise ValueError("distance_power must be finite and positive")
    k = b.shape[0]
    w = np.zeros((k, k), dtype=np.float64)
    mask = ~np.eye(k, dtype=bool)
    w[mask] = np.power(d[mask], -distance_power)
    accessibility = (w @ b) / float(k - 1)
    has_attribute = b > substitute_threshold
    complement = np.where(has_attribute, 0.0, accessibility)
    substitute = np.where(has_attribute, accessibility, 0.0)
    return ACDC2Features(complement, substitute, accessibility, b.copy(), ids.copy(), names)


def pool_acdc2(features: ACDC2Features) -> ACDC2Features:
    """Sum the attribute classes into one ``AC_all`` and one ``AS_all`` term.

    Facility classes usually share one geography, so their accessibility terms
    are close to one variable and a term per class cannot be told apart.
    """
    return ACDC2Features(
        *(values.sum(axis=1, keepdims=True) for values in (
            features.complement, features.substitute,
            features.accessibility, features.attributes)),
        features.site_ids, ("all",))


def select_acdc2_attributes(
    attributes: np.ndarray,
    attribute_names: Sequence[str],
    *,
    exclude: Iterable[str] = (),
) -> tuple[np.ndarray, tuple[str, ...]]:
    b = np.asarray(attributes, dtype=np.float64)
    names = tuple(map(str, attribute_names))
    if b.ndim != 2 or b.shape[1] != len(names):
        raise ValueError("attribute_names must match the attribute columns")
    excluded = set(map(str, exclude))
    unknown = excluded.difference(names)
    if unknown:
        raise ValueError(f"Excluded attributes were not found: {sorted(unknown)}")
    keep = [i for i, name in enumerate(names) if name not in excluded]
    if not keep:
        raise ValueError("At least one attribute must remain")
    return b[:, keep].copy(), tuple(names[i] for i in keep)


def identified_design_diagnostics(design: np.ndarray, *, raise_on_singular: bool = True) -> dict:
    """Diagnose identification from utility differences, not the raw columns.

    A multinomial logit sees only differences of utility across the
    alternatives of a case, so a column that is constant within every choice
    set adds nothing even when the raw design has full column rank.  This
    function differences each case against its first alternative and reports
    the rank, condition number and singular values of that matrix.

    ``design`` is a canonical array of shape ``(N, J, K)``.

    Returns a dict with ``rank``, ``num_columns``, ``condition_number``,
    ``identified`` and ``singular_values``.  When ``raise_on_singular`` is
    true (the default) a rank-deficient design raises ``ValueError`` with the
    rank and condition number in the message, so the design fails before
    estimation instead of fit returning a silently unidentified model.
    """
    arr = np.asarray(design, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError("design must have shape (cases, alternatives, columns)")
    n, j, k = arr.shape
    if j < 2:
        raise ValueError("design needs at least two alternatives per case")
    if k < 1:
        raise ValueError("design needs at least one column")
    if not np.all(np.isfinite(arr)):
        raise ValueError("design must be finite")
    differences = (arr[:, 1:, :] - arr[:, :1, :]).reshape(-1, k)
    singular_values = np.linalg.svd(differences, compute_uv=False)
    rank = int(np.linalg.matrix_rank(differences))
    if singular_values[-1] > 0:
        condition_number = float(singular_values[0] / singular_values[-1])
    else:
        condition_number = float("inf")
    diagnostics = {
        "rank": rank,
        "num_columns": k,
        "condition_number": condition_number,
        "identified": rank == k,
        "singular_values": singular_values,
    }
    if raise_on_singular and rank < k:
        raise ValueError(
            f"design is not identified: rank {rank} of {k} columns in the "
            f"utility differences (condition number {condition_number:.3g})"
        )
    return diagnostics


def map_acdc2_to_alternatives(
    features: ACDC2Features,
    alternative_ids: np.ndarray,
) -> tuple[np.ndarray, tuple[str, ...]]:
    ids = np.asarray(alternative_ids)
    if ids.ndim != 1:
        raise ValueError("alternative_ids must be one-dimensional")
    lookup = {v: i for i, v in enumerate(features.site_ids.tolist())}
    missing = {v for v in ids.tolist() if v not in lookup}
    if missing:
        raise ValueError(f"Alternatives absent from ACDC2 site data: {sorted(missing, key=str)}")
    rows = np.fromiter((lookup[v] for v in ids.tolist()), dtype=np.int64, count=ids.size)
    return features.as_matrix()[rows], features.feature_names
