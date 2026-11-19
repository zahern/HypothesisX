"""Person-level route choice over the fastest / balanced / safest skims.

The three route alternatives are the Pareto points produced by
``build_route_skims_nx.py``.  A person chooses among them with a generalized
cost

    cost_r = time_r + lambda_n * crash_eff(r, mode)

where ``lambda_n`` is the person's willingness to trade minutes for one unit of
normalised crash exposure, and ``crash_eff`` applies a mode-specific weight:
a transit passenger is not driving, and walking/cycling carry no crash
exposure.  The model is a behavioural assignment rule calibrated to the
estimated mode-choice trade-off (route choices are not observed in HHTS), not a
separately estimated route-choice model.

The same module supplies the route logsum, so the three-level route nest can be
fed back into the mode-choice utility as an impedance term.
"""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

__all__ = [
    "DEFAULT_MODE_CRASH_WEIGHT",
    "crash_weight",
    "effective_crash",
    "generalized_cost",
    "route_probabilities",
    "route_logsum",
    "lambda_from_score",
]

#: Share of the car-driver crash exposure carried by each mode.
#: Transit occupants are not driving and a bus is heavier/safer per occupant;
#: shared-ride occupants carry part of the driver risk; walking and cycling are
#: excluded by the model's safety definition.
DEFAULT_MODE_CRASH_WEIGHT: dict[str, float] = {
    "car": 1.0,
    "da": 1.0,
    "sr": 1.0,
    "motorcycle": 1.0,
    "transit": 0.30,
    "bus": 0.30,
    "rail": 0.20,
    "shared": 0.50,
    "ride_share": 0.50,
    "taxi": 0.50,
    "walk": 0.0,
    "bike": 0.0,
    "cycle": 0.0,
}


def crash_weight(mode: str, weights: Mapping[str, float] | None = None) -> float:
    """Crash-exposure weight for a mode, defaulting to 1 for unknown motorised."""
    table = dict(DEFAULT_MODE_CRASH_WEIGHT)
    if weights:
        table.update({str(k).lower(): float(v) for k, v in weights.items()})
    key = str(mode).lower()
    if key in table:
        return float(table[key])
    # Unknown non-motorised labels get zero; unknown motorised labels keep the
    # driver weight rather than silently suppressing safety.
    if any(k in key for k in ("walk", "bike", "cycle", "ped")):
        return 0.0
    return 1.0


def effective_crash(
    crash,
    mode: str = "car",
    weights: Mapping[str, float] | None = None,
):
    """Crash exposure as perceived in ``mode``."""
    return np.asarray(crash, dtype=float) * crash_weight(mode, weights)


def generalized_cost(
    time,
    crash,
    lam: float,
    mode: str = "car",
    weights: Mapping[str, float] | None = None,
):
    """Generalized cost in minutes."""
    return np.asarray(time, dtype=float) + float(lam) * effective_crash(
        crash, mode, weights
    )


def route_probabilities(
    time,
    crash,
    lam: float,
    *,
    mode: str = "car",
    scale: float = 1.0,
    weights: Mapping[str, float] | None = None,
) -> np.ndarray:
    """Logit route probabilities.

    Parameters
    ----------
    time, crash
        Arrays of shape ``(n_cases, n_routes)`` or ``(n_routes,)``.
    lam
        Minutes per unit of normalised crash exposure.  Scalar or array of
        length ``n_cases``.
    scale
        Logit scale in minutes; smaller values make choices sharper.
    """
    t = np.asarray(time, dtype=float)
    c = effective_crash(crash, mode, weights)
    lam = np.asarray(lam, dtype=float)

    if t.shape != c.shape:
        raise ValueError("time and crash must have the same shape")
    cost = t + (lam[..., None] if lam.ndim else lam) * c
    z = -cost / max(float(scale), 1e-9)
    z = z - np.max(z, axis=-1, keepdims=True)
    p = np.exp(z)
    return p / np.sum(p, axis=-1, keepdims=True)


def route_logsum(
    time,
    crash,
    lam: float,
    *,
    mode: str = "car",
    scale: float = 1.0,
    weights: Mapping[str, float] | None = None,
) -> np.ndarray:
    """Logsum of the route nest, in minutes (the mode-choice impedance)."""
    t = np.asarray(time, dtype=float)
    c = effective_crash(crash, mode, weights)
    lam = np.asarray(lam, dtype=float)
    cost = t + (lam[..., None] if lam.ndim else lam) * c
    z = -cost / max(float(scale), 1e-9)
    m = np.max(z, axis=-1, keepdims=True)
    return -scale * (m[..., 0] + np.log(np.sum(np.exp(z - m), axis=-1)))


def lambda_from_score(
    safety_score,
    *,
    base: float,
    gamma_safety: float = 0.6,
    income_z=0.0,
    gamma_income: float = 0.1,
):
    """Map a standardised safety score to a person-specific trade-off.

    ``base`` is the population median minutes per normalised crash unit.
    ``gamma_safety`` > 0 makes safety-sensitive people trade more time for
    crash reduction; ``gamma_income`` makes higher-income people trade less
    time (their time is more valuable).
    """
    s = np.asarray(safety_score, dtype=float)
    y = np.asarray(income_z, dtype=float)
    return float(base) * np.exp(float(gamma_safety) * s
                                - float(gamma_income) * y)
