"""Scenario runs on the fixed rates (issue #32, stage 6).

The survey is one wave, so the rates in
:class:`SearchLibrium.maas_dynamics.DynamicsRates` are assumptions, not
estimates.  A scenario run raises one rate and reads the horizon-end response
that the rate moves first, so the direction can be checked against the
equations instead of trusted.

Several rates move a state *towards* its reference, so the sign of the change
in the raw state depends on which side of the reference the state sits.  On
the real export the mean bundle price is $75 but the mean quality stock ends
at 0.41, below ``quality_reference``, so a bigger ``rho_q`` *lowers* mean
quality.  Those rates are therefore measured by the gap they close or open
instead of by the raw state: ``rho_q`` by the mean distance to
``Q(bundle)``, ``rho_a`` by the mean distance to ``a_bar``, and ``kappa_a``
by the distance from ``a_bar`` that the quality gap buys.  The other rates
move one state in one direction everywhere, so their response is the mean of
that state.

Every response is the mean over respondents on the mean-field path, so a run
is deterministic and repeats exactly.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

try:  # package import
    from .maas_dynamics import DynamicsRates, quality_target, simulate
except ImportError:  # pragma: no cover - flat import
    from maas_dynamics import DynamicsRates, quality_target, simulate

__all__ = ["RATE_RESPONSE", "rate_sensitivity"]

#: The response that each fixed rate moves, and the sign of its change when
#: the rate rises.  The signs follow the Stage 2 equations.  A bigger
#: ``rho_q`` closes more of the quality gap and a bigger ``rho_a`` closes more
#: of the attitude gap.  A bigger ``kappa_a`` carries more of the quality gap
#: into attitude, so the attitude sits further from ``a_bar``.  A bigger
#: subscription loading raises the subscription logit, and ``nu_price`` sits
#: on a positive price.  ``quality_reference`` is subtracted in the attitude
#: flow and ``quality_scale`` divides the price in ``Q(bundle)``.
RATE_RESPONSE = {
    "rho_a": ("attitude gap", -1),
    "rho_q": ("quality gap", -1),
    "rho_u": ("usage", +1),
    "kappa_a": ("attitude gap", +1),
    "nu0": ("subscription", +1),
    "nu_attitude": ("subscription", +1),
    "nu_price": ("subscription", +1),
    "nu_quality": ("subscription", +1),
    "usage_max": ("usage", +1),
    "attitude_reference": ("attitude", +1),
    "quality_reference": ("attitude", -1),
    "quality_scale": ("quality", -1),
    "addon_bonus": ("quality", +1),
}

_COLUMNS = ["rate", "baseline", "shifted", "response", "baseline_value",
            "shifted_value", "change", "expected_sign", "follows"]


def _raised(value, step):
    """Return *value* increased by *step* of its own size, sign kept."""
    value = float(value)
    if value == 0.0:
        return float(step)
    return value + float(step) * abs(value)


def _measures(rates, price, addons, horizon):
    """Horizon-end means and reference distances of one scenario."""
    path = simulate(rates, horizon, price=price, addons=addons)
    target = quality_target(price, addons, rates)
    final = path.final
    reference = float(rates.attitude_reference)
    return {
        "quality": float(np.mean(final["quality"])),
        "quality gap": float(np.mean(np.abs(final["quality"] - target))),
        "attitude": float(np.mean(final["attitude"])),
        "attitude gap": float(np.mean(np.abs(final["attitude"] - reference))),
        "subscription": float(np.mean(final["subscription"])),
        "usage": float(np.mean(final["usage"])),
    }


def rate_sensitivity(*, price=80.0, addons=1.0, horizon=4, step=0.2,
                     rates=None):
    """Raise each fixed rate in turn and report the response direction.

    ``price`` is one value or one per respondent, and every rate rises by
    ``step`` of its own size, so a negative rate still rises.  Returns one row
    per rate: the two values, the response, its value before and after, the
    change, the sign the equations give, and whether the change follows it.
    """
    rates = DynamicsRates() if rates is None else rates
    base = _measures(rates, price, addons, horizon)
    rows = []
    for name, (response, sign) in RATE_RESPONSE.items():
        shifted = _raised(getattr(rates, name), step)
        moved = _measures(replace(rates, **{name: shifted}), price, addons,
                          horizon)
        change = moved[response] - base[response]
        rows.append({
            "rate": name,
            "baseline": float(getattr(rates, name)),
            "shifted": shifted,
            "response": response,
            "baseline_value": base[response],
            "shifted_value": moved[response],
            "change": change,
            "expected_sign": int(sign),
            "follows": bool(change * sign > 0.0),
        })
    return pd.DataFrame(rows, columns=_COLUMNS)
