"""Explicit model maturity levels (issue #6).

A model's status is a claim about numerical evidence, not about age or
importability:

``STABLE``
    Synthetic parameter recovery, probability invariants, gradient validation
    and covariance/inference checks all exist in
    ``tests/test_numerical_validation.py``, and
    ``tests/test_model_maturity.py`` requires each STABLE model to name one
    test per category, so a status edit alone cannot promote a model.
``BETA``
    Implemented and importable, but the validation above is incomplete.  The
    estimates may be right; nothing in CI demonstrates it yet.
``EXPERIMENTAL``
    Known-incomplete (broken setup, blocked dependency, or a likelihood that
    still needs a rewrite).  Constructing one warns.

``BETA`` is the default for anything that inherits :class:`DiscreteChoiceModel`
and does not declare otherwise, so an unclassified model can never be
accidentally presented as validated.
"""

import warnings

STABLE = "STABLE"
BETA = "BETA"
EXPERIMENTAL = "EXPERIMENTAL"

STATUSES = (STABLE, BETA, EXPERIMENTAL)

_EXPERIMENTAL_MESSAGE = (
    "{name} is EXPERIMENTAL: its numerical validation is incomplete, so "
    "estimates should not be trusted without independent checks. See the "
    "model maturity table in the README."
)

# One warning per class per process: a search that constructs the same model
# thousands of times should not spam the log.
_WARNED = set()


def status_of(obj):
    """Return the maturity status of *obj* (a class or an instance)."""
    cls = obj if isinstance(obj, type) else type(obj)
    return getattr(cls, "__status__", None)


def warn_if_experimental(obj, name=None):
    """Warn once when *obj* belongs to an EXPERIMENTAL model class.

    Returns ``True`` when a warning was emitted, ``False`` otherwise, so
    callers (and tests) can tell "not experimental" from "already warned".
    """
    cls = obj if isinstance(obj, type) else type(obj)
    if status_of(cls) != EXPERIMENTAL or cls in _WARNED:
        return False
    _WARNED.add(cls)
    warnings.warn(
        _EXPERIMENTAL_MESSAGE.format(name=name or cls.__name__),
        UserWarning,
        stacklevel=3,
    )
    return True
