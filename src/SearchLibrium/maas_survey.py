"""QUT23501 MaaS survey reconstruction (issue #32, stage 1).

The survey collects a *self-designed* MaaS bundle, not a choice among
alternatives: column ``D2x1``..``D2x9`` hold up to nine option codes that the
respondent picked, and ``D4x1``..``D4x9`` hold the revised bundle for the
respondents who asked for changes (``D3 == 1``).

This module turns those wide code columns into the pieces the hybrid model
needs:

* a binary item matrix (one column per option code),
* the bundle price, parsed from the option labels rather than assumed,
* the routing report (who answered D4 and who must have left it blank),
* a direction check and a reverse coding for the 1-5 Likert items, because
  code 1 means the most positive answer on every scale in this survey.

Nothing here estimates anything. It only reconstructs and validates the
inputs, and it works from in-memory frames so the raw survey never has to be
committed to the repository.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = [
    "BUNDLE_PRICE_ERROR",
    "D2_COLUMNS",
    "D4_COLUMNS",
    "ITEM_CODES",
    "ITEM_COLUMNS",
    "LIKERT_SCALES",
    "RoutingReport",
    "as_code",
    "audit_survey",
    "assert_routing",
    "bundle_matrix",
    "bundle_summary",
    "category_of",
    "check_routing",
    "check_scale_direction",
    "item_counts",
    "load_qut23501",
    "option_catalog",
    "parse_price",
    "recode_likert",
    "row_codes",
    "service_of",
]

#: The nine multi-select columns of the initial bundle.
D2_COLUMNS = tuple("D2x%d" % i for i in range(1, 10))
#: The nine multi-select columns of the revised bundle (filled only if D3 == 1).
D4_COLUMNS = tuple("D4x%d" % i for i in range(1, 10))

#: Every option code in the menu. 22 and 25-43 are never observed; they are
#: kept so the item matrix has one stable column per menu position.
ITEM_CODES = tuple(range(1, 25)) + (44, 45, 46, 47, 48, 49)
ITEM_COLUMNS = tuple("item_%02d" % code for code in ITEM_CODES)

#: A price is only read from the "~ $X" (or "0 day - $0") form at the end of
#: an allowance label. Prose prices such as "1,000 points = $10" are a reward
#: value, not the price of the item, so they must not match.
_PRICE = re.compile(r"(?:~|-)\s*\$\s*(\d+(?:\.\d+)?)")

_PT_SERVICE = {
    1: "pt_unlimited",
    2: "pt_30_all_days",
    3: "pt_30_weekend",
    4: "pt_60_all_days",
    5: "pt_60_weekend",
    6: "pt_30_all_days",
    7: "pt_30_weekend",
    8: "pt_60_all_days",
    9: "pt_60_weekend",
}
_CREDIT_SERVICE = {
    10: "credit_80",
    11: "credit_200",
    12: "credit_300",
    13: "credit_400",
}
_ACCESS_SERVICE = {code: "access_%d_days" % (code - 14) for code in range(14, 25)}
#: 44 is the 30-day access tier. It sits outside 14-24 because the menu list
#: skips the 8-day tier (22) and the 11-29 day tiers.
_ACCESS_SERVICE[44] = "access_30_days"
_ADDON_SERVICE = {
    45: "peer_matching",
    46: "navigation",
    47: "navigation",  # AI navigation replaces basic navigation
    48: "rollover",
    49: "reward_points",
}
_SERVICE = {}
_SERVICE.update(_PT_SERVICE)
_SERVICE.update(_CREDIT_SERVICE)
_SERVICE.update(_ACCESS_SERVICE)
_SERVICE.update(_ADDON_SERVICE)

#: Menu category of every code: ``pt``, ``credit``, ``car_access`` or ``addon``.
_CATEGORY = {}
for _levels, _category in (
    (_PT_SERVICE, "pt"),
    (_CREDIT_SERVICE, "credit"),
    (_ACCESS_SERVICE, "car_access"),
    (_ADDON_SERVICE, "addon"),
):
    for _code in _levels:
        _CATEGORY[_code] = _category

#: Option labels in code order (1 = most positive) for every Likert family.
IMPORTANCE_SCALE = (
    "Extremely important",
    "Very important",
    "Moderately important",
    "Slightly important",
    "Not at all important",
)
IMPORTANCE_SCALE_PLAIN = (
    "Extremely important",
    "Very important",
    "Moderately important",
    "Slightly important",
    "Not important",
)
SAFETY_SCALE = (
    "Extremely safe",
    "Moderately safe",
    "Somewhat safe",
    "Slightly unsafe",
    "Not safe at all",
)
INTEREST_SCALE = (
    "Very interested",
    "Somewhat interested",
    "Neutral",
    "Somewhat disinterested",
    "Very disinterested",
)

LIKERT_SCALES = {}
for _i in range(1, 11):
    LIKERT_SCALES["D1_%d" % _i] = IMPORTANCE_SCALE
for _i in range(1, 7):
    LIKERT_SCALES["F4_%d" % _i] = IMPORTANCE_SCALE_PLAIN
for _i in range(1, 6):
    LIKERT_SCALES["F6_Public_%d" % _i] = SAFETY_SCALE
for _i in range(1, 5):
    LIKERT_SCALES["F6_Micro_%d" % _i] = SAFETY_SCALE
for _i in range(1, 6):
    LIKERT_SCALES["F6_Car_%d" % _i] = SAFETY_SCALE
for _i in range(1, 3):
    LIKERT_SCALES["F6_Emerging_%d" % _i] = SAFETY_SCALE
LIKERT_SCALES["F8"] = INTEREST_SCALE

BUNDLE_PRICE_ERROR = (
    "bundle_summary needs the option labels (to parse prices) or a catalogue "
    "from option_catalog()"
)


def _normalise(text):
    """Strip padding and zero-width characters so labels compare cleanly."""
    return " ".join(str(text).replace("\u200b", "").split())


def _missing(value):
    """Whether a cell holds no value: ``None``, ``NaN`` or a blank string."""
    if value is None:
        return True
    if isinstance(value, (float, np.floating)):
        return bool(np.isnan(value))
    return str(value).strip() == ""


def parse_price(text):
    """Return the stated price of an option label, or ``None``.

    Only the "~ $X" and "0 day - $0" forms count. Add-ons that carry no
    stated price return ``None``; they are treated as zero incremental cost
    but are not silently recorded as priced.
    """
    if _missing(text):
        return None
    match = _PRICE.search(str(text))
    return float(match.group(1)) if match else None


def as_code(value):
    """Return an option code as an int, or ``None`` for a blank cell."""
    if _missing(value):
        return None
    text = str(value).strip()
    try:
        return int(float(text))
    except ValueError:
        raise ValueError("Option code %r is not an integer" % (text,))


def category_of(code):
    """Return the menu category of an option code (``pt``, ``addon``, ...)."""
    code = int(code)
    if code not in _CATEGORY:
        raise KeyError("Unknown MaaS option code %d" % code)
    return _CATEGORY[code]


def service_of(code):
    """Return the service level of an option code.

    Price variants of one service level share a value. Codes 2 and 6 are both
    "30 minutes per day on all days" at different prices, so a respondent who
    picks both has taken the same allowance twice.
    """
    code = int(code)
    if code not in _SERVICE:
        raise KeyError("Unknown MaaS option code %d" % code)
    return _SERVICE[code]


def row_codes(frame, columns=D2_COLUMNS):
    """Return one list of integer option codes per row, blanks dropped."""
    missing = [col for col in columns if col not in frame.columns]
    if missing:
        raise KeyError("Missing bundle columns: %s" % missing)
    out = []
    for values in frame[list(columns)].itertuples(index=False, name=None):
        codes = []
        for value in values:
            code = as_code(value)
            if code is not None:
                codes.append(code)
        out.append(codes)
    return out


def option_catalog(codes, labels, columns=D2_COLUMNS):
    """Build the option catalogue (price, category, service) from the labels.

    Returns a frame indexed by option code with columns ``label``, ``price``,
    ``price_stated``, ``category``, ``service`` and ``n_chosen``.

    Raises
    ------
    ValueError
        If one code appears with two different labels, or the two frames do
        not have the same number of rows.
    """
    if len(codes) != len(labels):
        raise ValueError(
            "codes and labels have %d and %d rows" % (len(codes), len(labels))
        )
    missing = [col for col in columns if col not in codes.columns]
    if missing:
        raise KeyError("Missing bundle columns in codes: %s" % missing)
    missing = [col for col in columns if col not in labels.columns]
    if missing:
        raise KeyError("Missing bundle columns in labels: %s" % missing)

    code_frame = codes[list(columns)].reset_index(drop=True)
    label_frame = labels[list(columns)].reset_index(drop=True)

    texts = {}
    n_chosen = {}
    for col in columns:
        for code_value, label_value in zip(code_frame[col], label_frame[col]):
            code = as_code(code_value)
            if code is None:
                continue
            if code not in _SERVICE:
                raise KeyError("Unknown MaaS option code %d" % code)
            label = _normalise(label_value)
            texts.setdefault(code, set()).add(label)
            n_chosen[code] = n_chosen.get(code, 0) + 1

    for code, seen in texts.items():
        if len(seen) > 1:
            raise ValueError(
                "Option code %d has %d different labels: %s"
                % (code, len(seen), sorted(seen))
            )

    out_columns = [
        "code",
        "label",
        "price",
        "price_stated",
        "category",
        "service",
        "n_chosen",
    ]
    records = []
    for code in sorted(texts):
        label = next(iter(texts[code]))
        price = parse_price(label)
        records.append(
            {
                "code": code,
                "label": label,
                "price": price,
                "price_stated": price is not None,
                "category": category_of(code),
                "service": service_of(code),
                "n_chosen": n_chosen[code],
            }
        )
    # ``columns`` keeps the schema of an empty catalogue usable by callers.
    catalog = pd.DataFrame.from_records(records, columns=out_columns)
    catalog["price_stated"] = catalog["price_stated"].astype(bool)
    return catalog.set_index("code")


def bundle_matrix(codes, columns=D2_COLUMNS):
    """Return the 0/1 item matrix, one row per respondent and one column per code."""
    rows = row_codes(codes, columns=columns)
    matrix = np.zeros((len(rows), len(ITEM_CODES)), dtype=np.int8)
    position = {code: i for i, code in enumerate(ITEM_CODES)}
    for r, chosen in enumerate(rows):
        for code in chosen:
            try:
                matrix[r, position[code]] = 1
            except KeyError:
                raise KeyError("Option code %d is not in the MaaS menu" % code)
    return pd.DataFrame(matrix, columns=ITEM_COLUMNS, index=codes.index)


def item_counts(codes, columns=D2_COLUMNS):
    """Return how many respondents chose each option code, in code order."""
    matrix = bundle_matrix(codes, columns=columns)
    return pd.Series(
        matrix.sum(axis=0).to_numpy(), index=list(ITEM_CODES), dtype=int
    )


def _stated_price(price):
    """Return a price as a float, or ``None`` when the item has no price."""
    return None if _missing(price) else float(price)


def bundle_summary(codes, catalog=None, labels=None, columns=D2_COLUMNS):
    """Return one row per respondent: item count, price and service repeats.

    ``price`` sums the stated prices of the chosen items, but each service
    level counts once. Codes 2 and 6 are the same "30 minutes per day on all
    days" allowance at $40 and $50, so a respondent who picks both pays for
    one allowance, not two: the level counts at its highest stated price and
    the other variant adds nothing. A distinct level, such as code 3 ("30
    minutes per day on weekends"), still adds its own price.

    An item with no stated price adds nothing and is counted in
    ``n_unpriced_items`` so the assumption stays visible. A repeated service
    level counts once there too.

    ``duplicated_service`` is true when the same service level is taken
    twice. That is a real conflict in the data, not a valid bundle, but the
    price must still not be doubled.
    """
    if catalog is None:
        if labels is None:
            raise ValueError(BUNDLE_PRICE_ERROR)
        catalog = option_catalog(codes, labels, columns=columns)
    if len(codes) != len(codes.index):
        raise ValueError("codes must have a unique row index")

    rows = row_codes(codes, columns=columns)
    prices = []
    n_items = []
    n_unpriced = []
    duplicated = []
    for chosen in rows:
        # One price per service level, so a repeated allowance is not paid twice.
        by_service = {}
        for code in chosen:
            if code not in catalog.index:
                raise KeyError("Option code %d is not in the catalogue" % code)
            service = service_of(code)
            price = _stated_price(catalog.at[code, "price"])
            kept = by_service.get(service)
            if price is not None and (kept is None or price > kept):
                by_service[service] = price
            else:
                by_service.setdefault(service, None)
        prices.append(float(sum(p for p in by_service.values() if p is not None)))
        n_items.append(len(chosen))
        n_unpriced.append(sum(1 for p in by_service.values() if p is None))
        duplicated.append(len(by_service) < len(chosen))

    return pd.DataFrame(
        {
            "n_items": n_items,
            "price": prices,
            "n_unpriced_items": n_unpriced,
            "duplicated_service": duplicated,
        },
        index=codes.index,
    )


@dataclass(frozen=True)
class RoutingReport:
    """Result of the D3 -> D4 routing check."""

    n_revised: int
    n_declined: int
    missing_bundle: tuple
    unexpected_bundle: tuple

    @property
    def ok(self):
        return not self.missing_bundle and not self.unexpected_bundle

    def summary(self):
        return (
            "revised=%d declined=%d missing_bundle=%d unexpected_bundle=%d"
            % (
                self.n_revised,
                self.n_declined,
                len(self.missing_bundle),
                len(self.unexpected_bundle),
            )
        )


def check_routing(
    codes,
    decision="D3",
    revised_columns=D4_COLUMNS,
    revised_value=1,
):
    """Check that D4 is filled exactly for the respondents who asked to revise.

    ``D3 == 1`` means "yes, I want changes" and must come with at least one
    D4 item. ``D3 == 2`` means "no" and must come with a blank D4. A blank is
    routing, not missing data, so it must never be imputed.
    """
    if decision not in codes.columns:
        raise KeyError("Missing routing column %r" % decision)
    if len(codes) != len(codes.index):
        raise ValueError("codes must have a unique row index")

    decided = pd.to_numeric(codes[decision], errors="coerce")
    allowed = set(pd.unique(decided.dropna()).astype(int))
    if not allowed.issubset({1, 2}):
        raise ValueError(
            "Unexpected values in %s: %s (expected 1 or 2)"
            % (decision, sorted(allowed - {1, 2}))
        )

    has_bundle = [bool(chosen) for chosen in row_codes(codes, columns=revised_columns)]
    revised = decided == revised_value
    declined = decided == (3 - revised_value)

    missing = tuple(
        codes.index[r] for r in range(len(codes)) if revised.iloc[r] and not has_bundle[r]
    )
    unexpected = tuple(
        codes.index[r] for r in range(len(codes)) if declined.iloc[r] and has_bundle[r]
    )
    return RoutingReport(
        n_revised=int(revised.sum()),
        n_declined=int(declined.sum()),
        missing_bundle=missing,
        unexpected_bundle=unexpected,
    )


def assert_routing(codes, **kwargs):
    """Return the routing report, or raise ``ValueError`` if it is broken."""
    report = check_routing(codes, **kwargs)
    if not report.ok:
        raise ValueError(
            "D3/D4 routing is inconsistent: %s; first missing=%s first unexpected=%s"
            % (
                report.summary(),
                report.missing_bundle[:5],
                report.unexpected_bundle[:5],
            )
        )
    return report


def _label_order(codes, labels, column):
    seen = {}
    for code_value, label_value in zip(codes[column], labels[column]):
        code = as_code(code_value)
        if code is None:
            continue
        label = _normalise(label_value)
        if not label:
            continue
        seen.setdefault(code, set()).add(label)
    order = []
    for code in sorted(seen):
        texts = seen[code]
        if len(texts) > 1:
            raise ValueError(
                "Column %s has %d labels for code %d" % (column, len(texts), code)
            )
        order.append(next(iter(texts)))
    return order


def check_scale_direction(codes, labels, column, expected=None):
    """Check that code 1 is the most positive answer of a Likert column.

    Every scale in this survey runs from 1 = most positive to 5 = least
    positive. If a future export flips it, the lambda signs of the latent
    measurement would flip with it, so this check runs before any recoding.

    Returns ``True`` when the order matches. Raises ``ValueError`` with the
    stored order when it does not.
    """
    expected = tuple(expected) if expected is not None else LIKERT_SCALES.get(column)
    if expected is None:
        raise KeyError("No known scale for column %r" % column)
    if column not in codes.columns or column not in labels.columns:
        raise KeyError("Column %r is missing from codes or labels" % column)
    order = _label_order(codes, labels, column)
    wanted = [_normalise(text).lower() for text in expected]
    got = [text.lower() for text in order]
    if got != wanted:
        raise ValueError(
            "Scale direction is not code 1 = most positive in %s: stored %s, "
            "expected %s" % (column, order, list(expected))
        )
    return True


def recode_likert(frame, columns=None):
    """Reverse code 1-5 Likert items so a higher value is more positive.

    ``new = max + 1 - old``, so 1 ("Extremely important") becomes 5 and 5
    ("Not at all important") becomes 1. Blanks stay blank. Column names and
    order are unchanged; the scale length comes from the known label list, so
    a 1-5 item cannot silently be recoded as 1-7.
    """
    columns = list(LIKERT_SCALES) if columns is None else list(columns)
    out = frame.copy()
    for column in columns:
        if column not in frame.columns:
            raise KeyError("Missing Likert column %r" % column)
        if column not in LIKERT_SCALES:
            raise KeyError("No known scale for Likert column %r" % column)
        top = len(LIKERT_SCALES[column])
        values = pd.to_numeric(frame[column], errors="coerce")
        present = values.dropna()
        if len(present) and ((present < 1) | (present > top)).any():
            raise ValueError(
                "Column %s holds values outside 1-%d" % (column, top)
            )
        out[column] = top + 1 - values
    return out


def load_qut23501(data_dir="data", prefix="QUT23501"):
    """Load the codes and labels frames from a local, untracked data folder.

    The raw survey stays outside version control, so there is no packaged
    copy and no default path that pretends to have one.
    """
    directory = Path(data_dir)
    paths = {
        "codes": directory / ("%s-Codes.csv" % prefix),
        "labels": directory / ("%s-Labels.csv" % prefix),
    }
    for path in paths.values():
        if not path.exists():
            raise FileNotFoundError(
                "Could not find %s. Keep the QUT23501 files in a local, "
                "git-ignored folder and pass data_dir." % path
            )
    frames = {
        name: pd.read_csv(path, keep_default_na=False, low_memory=False)
        for name, path in paths.items()
    }
    return frames["codes"], frames["labels"]


def audit_survey(codes, labels, decision="D3"):
    """Return the stage-1 audit as a plain dictionary.

    The audit is the acceptance record for this stage: it states the item
    counts, the routing result, the repeated-service count, the options with
    no stated price and the Likert direction result. It raises on any
    inconsistency it cannot describe.
    """
    catalog = option_catalog(codes, labels)
    summary = bundle_summary(codes, catalog=catalog)
    routing = check_routing(codes, decision=decision)

    counts = summary["n_items"].value_counts().sort_index()
    chosen = item_counts(codes)

    priced = catalog["price"].dropna()
    unpriced = sorted(catalog.index[~catalog["price_stated"]].tolist())

    directions = {}
    for column in LIKERT_SCALES:
        if column in codes.columns and column in labels.columns:
            try:
                directions[column] = check_scale_direction(codes, labels, column)
            except ValueError as exc:
                directions[column] = str(exc)

    return {
        "n_records": int(len(codes)),
        "n_columns": int(codes.shape[1]),
        "n_option_codes": int(len(catalog)),
        "items_per_record": {int(k): int(v) for k, v in counts.items()},
        "n_items_mean": float(summary["n_items"].mean()),
        "n_duplicated_service": int(summary["duplicated_service"].sum()),
        "price_min": float(priced.min()),
        "price_max": float(priced.max()),
        "unpriced_codes": unpriced,
        "codes_never_chosen": [
            int(code) for code in ITEM_CODES if chosen.get(code, 0) == 0
        ],
        "routing": routing.summary(),
        "routing_ok": routing.ok,
        "scale_direction": directions,
    }
