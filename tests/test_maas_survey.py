"""Stage 1 of issue #32: bundle reconstruction, prices, routing and recoding.

Every fixture here is synthetic. The real QUT23501 files hold respondent-level
data and stay out of the repository, so the tests build their own codes and
labels with the same column names and the same label forms.
"""
import pandas as pd
import pytest

from SearchLibrium.maas_survey import (
    D2_COLUMNS,
    D4_COLUMNS,
    ITEM_CODES,
    audit_survey,
    bundle_matrix,
    bundle_summary,
    category_of,
    check_routing,
    check_scale_direction,
    load_qut23501,
    option_catalog,
    parse_price,
    recode_likert,
    row_codes,
    service_of,
)

OPTIONS = {
    1: "Unlimited PT trips ~ $20",
    2: "30 minutes per day on all days (weekdays and weekends) ~ $40",
    3: "30 minutes per day on weekends (Friday after 3 pm, Saturday and Sunday) ~ $20",
    6: "30 minutes per day on all days (weekdays and weekends) ~ $50",
    14: "0 day - $0",
    15: "1 day ~ $40",
    16: "2 days ~ $80",
    44: "30 days ~ $1200",
    45: (
        "Connects you to other drivers or passengers travelling to similar "
        "destinations to share a vehicle. Travel cost is shared"
    ),
    46: "Basic navigation, traffic updates, and parking information ~ $0",
    47: "AI-assisted multimodal navigation, traffic updates, and parking information",
    49: (
        "Points for Discounts (1 point for every dollar of the total MaaS "
        "plan price. 1,000 points = $10)"
    ),
}


def _fill(columns, rows):
    """Spread each row of option codes across the wide multi-select columns."""
    data = {column: [" "] * len(rows) for column in columns}
    for r, items in enumerate(rows):
        if len(items) > len(columns):
            raise ValueError("A respondent cannot pick more items than columns")
        for j, code in enumerate(items):
            data[columns[j]][r] = str(code)
    return data


def make_survey(initial, revised=None, decisions=None):
    """Build codes/labels frames shaped like the QUT23501 exports."""
    revised = [[] for _ in initial] if revised is None else revised
    if len(revised) != len(initial):
        raise ValueError("initial and revised need one entry per respondent")
    if decisions is None:
        decisions = [1 if items else 2 for items in revised]

    code_columns = _fill(D2_COLUMNS, initial)
    label_columns = {column: list(values) for column, values in code_columns.items()}
    for r, items in enumerate(initial):
        for j, code in enumerate(items):
            label_columns[D2_COLUMNS[j]][r] = OPTIONS[code]

    revised_codes = _fill(D4_COLUMNS, revised)
    revised_labels = {column: list(values) for column, values in revised_codes.items()}
    for r, items in enumerate(revised):
        for j, code in enumerate(items):
            revised_labels[D4_COLUMNS[j]][r] = OPTIONS[code]

    codes = pd.DataFrame({**code_columns, **revised_codes})
    codes["D3"] = [str(value) for value in decisions]
    labels = pd.DataFrame({**label_columns, **revised_labels})
    return codes, labels


def test_parse_price_reads_only_the_option_price():
    assert parse_price("30 minutes per day on all days ~ $40") == 40.0
    assert parse_price("0 day - $0") == 0.0
    assert parse_price("30 days ~ $1200") == 1200.0
    # The reward value is not the price of the item.
    assert parse_price("1,000 points = $10 and can be used in retail") is None
    assert parse_price(OPTIONS[45]) is None
    assert parse_price("") is None
    assert parse_price(None) is None
    assert parse_price(float("nan")) is None


def test_option_catalog_prices_and_service_levels():
    codes, labels = make_survey([[1, 2], [2, 6], [47, 14], [45]])
    catalog = option_catalog(codes, labels)

    assert catalog.at[2, "price"] == 40.0
    assert catalog.at[6, "price"] == 50.0
    assert bool(catalog.at[47, "price_stated"]) is False
    assert bool(catalog.at[45, "price_stated"]) is False
    assert catalog.at[14, "price"] == 0.0
    assert catalog.at[14, "category"] == "car_access"
    assert catalog.at[2, "category"] == "pt"
    # Price variants of one service share a service level.
    assert service_of(2) == service_of(6)
    assert service_of(2) != service_of(3)
    assert category_of(44) == "car_access"


def test_bundle_matrix_has_one_column_per_menu_code():
    codes, _ = make_survey([[1, 2, 45], [14], [49]])
    matrix = bundle_matrix(codes)

    assert matrix.shape == (3, len(ITEM_CODES))
    assert list(matrix.columns) == ["item_%02d" % code for code in ITEM_CODES]
    assert matrix.loc[0, "item_01"] == 1
    assert matrix.loc[0, "item_45"] == 1
    assert matrix.loc[0, "item_14"] == 0
    assert matrix.loc[1, "item_14"] == 1
    assert matrix.loc[2, "item_49"] == 1
    assert int(matrix.to_numpy().sum()) == 5
    assert matrix.to_numpy().max() <= 1
    assert str(matrix["item_01"].dtype) == "int8"


def test_row_codes_drops_blanks_and_keeps_order():
    codes, _ = make_survey([[1, 2], [], [49]])
    assert row_codes(codes) == [[1, 2], [], [49]]


def test_bundle_price_sums_stated_prices():
    codes, labels = make_survey([[1, 2, 46], [45], [14, 49]])
    summary = bundle_summary(codes, labels=labels)

    assert summary["price"].tolist() == [60.0, 0.0, 0.0]
    assert summary["n_items"].tolist() == [3, 1, 2]
    # 45 and 49 carry no stated price, so they add nothing but stay visible.
    assert summary["n_unpriced_items"].tolist() == [0, 1, 1]
    assert summary["duplicated_service"].tolist() == [False, False, False]


def test_duplicated_service_price_is_counted_once():
    # 2 ($40) and 6 ($50) are one allowance, so the pair costs $50, not $90.
    codes, labels = make_survey([[2, 6], [2, 6, 46], [2, 3], [2, 6, 45]])
    summary = bundle_summary(codes, labels=labels)

    assert summary["price"].tolist() == [50.0, 50.0, 60.0, 50.0]
    # The repeat adds nothing to the count of unpriced items either.
    assert summary["n_unpriced_items"].tolist() == [0, 0, 0, 1]
    assert summary["duplicated_service"].tolist() == [True, True, False, True]


def test_duplicated_service_flags_one_level_taken_twice():
    # 2 and 6 are the same allowance at two prices; 2 and 3 are not.
    codes, labels = make_survey([[2, 6], [2, 3], [46, 47], [1, 15]])
    summary = bundle_summary(codes, labels=labels)
    assert summary["duplicated_service"].tolist() == [True, False, True, False]


def test_routing_accepts_a_clean_export():
    codes, _ = make_survey(
        [[1], [2], [3]],
        revised=[[15], [], [16]],
        decisions=[1, 2, 1],
    )
    report = check_routing(codes)
    assert report.ok
    assert report.n_revised == 2
    assert report.n_declined == 1
    assert report.missing_bundle == ()
    assert report.unexpected_bundle == ()


def test_routing_flags_missing_and_unexpected_bundles():
    codes, _ = make_survey(
        [[1], [2], [3]],
        revised=[[], [15], []],
        decisions=[1, 2, 1],
    )
    report = check_routing(codes)
    assert not report.ok
    assert report.missing_bundle == (0, 2)
    assert report.unexpected_bundle == (1,)


def test_routing_rejects_an_unknown_decision_value():
    codes, _ = make_survey([[1]], decisions=[3])
    with pytest.raises(ValueError, match="Unexpected values in D3"):
        check_routing(codes)


def test_audit_reports_items_routing_and_unpriced_options():
    codes, labels = make_survey(
        [[1, 2], [45], [47, 49]],
        revised=[[15], [], []],
        decisions=[1, 2, 2],
    )
    audit = audit_survey(codes, labels)
    assert audit["n_records"] == 3
    assert audit["n_duplicated_service"] == 0
    assert audit["routing_ok"] is True
    assert audit["items_per_record"] == {1: 1, 2: 2}
    assert audit["unpriced_codes"] == [45, 47, 49]
    assert audit["price_min"] == 20.0
    assert audit["price_max"] == 40.0


def test_catalog_rejects_one_code_with_two_labels():
    codes, labels = make_survey([[2], [2]])
    labels.loc[1, "D2x1"] = "30 minutes per day on all days ~ $45"
    with pytest.raises(ValueError, match="different labels"):
        option_catalog(codes, labels)


def test_unknown_option_code_is_rejected():
    codes, labels = make_survey([[2]])
    codes.loc[0, "D2x1"] = "25"
    labels.loc[0, "D2x1"] = "Not a menu option"
    with pytest.raises(KeyError):
        option_catalog(codes, labels)


def test_recode_likert_makes_a_higher_value_more_positive():
    frame = pd.DataFrame(
        {
            "D1_1": [1, 2, 3, 4, 5],
            "F8": [1, 3, 5, 2, 4],
        }
    )
    recoded = recode_likert(frame, ["D1_1", "F8"])
    assert recoded["D1_1"].tolist() == [5, 4, 3, 2, 1]
    assert recoded["F8"].tolist() == [5, 3, 1, 4, 2]
    # The input frame is untouched.
    assert frame["D1_1"].tolist() == [1, 2, 3, 4, 5]


def test_recode_likert_keeps_blanks_blank():
    frame = pd.DataFrame({"F4_1": [1, " ", 5]})
    recoded = recode_likert(frame, ["F4_1"])
    assert recoded["F4_1"].iloc[0] == 5
    assert pd.isna(recoded["F4_1"].iloc[1])
    assert recoded["F4_1"].iloc[2] == 1


def test_recode_likert_rejects_a_value_outside_the_scale():
    frame = pd.DataFrame({"F8": [1, 7]})
    with pytest.raises(ValueError, match="outside 1-5"):
        recode_likert(frame, ["F8"])


def test_scale_direction_accepts_code_one_as_most_positive():
    codes = pd.DataFrame({"F8": ["1", "2", "3", "4", "5"]})
    labels = pd.DataFrame(
        {
            "F8": [
                "Very interested",
                "Somewhat interested",
                "Neutral\u200b",
                "Somewhat disinterested",
                "Very disinterested\u200b",
            ]
        }
    )
    assert check_scale_direction(codes, labels, "F8") is True


def test_scale_direction_flags_a_reversed_export():
    codes = pd.DataFrame({"F8": ["1", "2", "3", "4", "5"]})
    labels = pd.DataFrame(
        {
            "F8": [
                "Very disinterested",
                "Somewhat disinterested",
                "Neutral",
                "Somewhat interested",
                "Very interested",
            ]
        }
    )
    with pytest.raises(ValueError, match="code 1 = most positive"):
        check_scale_direction(codes, labels, "F8")


def test_load_qut23501_asks_for_a_local_folder(tmp_path):
    with pytest.raises(FileNotFoundError, match="git-ignored folder"):
        load_qut23501(tmp_path)
