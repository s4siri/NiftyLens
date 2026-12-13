import pandas as pd
import pytest

from niftylens.data.corporate_actions import parse_purpose, parse_raw


@pytest.mark.parametrize(
    "text, expected",
    [
        (
            "Face Value Split (Sub-Division) - From Rs 10/- Per Share To Rs 2/- Per Share",
            ("split", 5.0, None),
        ),
        ("Bonus 1:1", ("bonus", 2.0, None)),
        ("Bonus 3:2", ("bonus", 2.5, None)),
        ("Dividend - Rs 8 Per Share", ("dividend", None, 8.0)),
        ("Interim Dividend - Rs 3.50 Per Share", ("dividend", None, 3.5)),
        (
            "Final Dividend - Rs 2 Per Share And Special Dividend - Rs 5 Per Share",
            ("dividend", None, 7.0),
        ),
        ("Annual General Meeting", ("other", None, None)),
        ("Rights 1:15 @ Premium Rs 1247/-", ("other", None, None)),
    ],
)
def test_parse_purpose(text, expected):
    assert parse_purpose(text) == expected


def test_parse_raw_api_fields_keeps_eq_and_renames_symbols():
    raw = pd.DataFrame(
        {
            "symbol": ["SSLT", "TCS", "TCS"],
            "series": ["EQ", "EQ", "N1"],
            "subject": ["Dividend - Rs 3 Per Share", "Bonus 1:1", "Interest Payment"],
            "exDate": ["10-Jul-2015", "31-May-2018", "01-Jun-2018"],
        }
    )
    out = parse_raw(raw, {"SSLT": "VEDL"})
    assert list(out.columns) == [
        "ex_date",
        "symbol",
        "action",
        "share_ratio",
        "dividend",
        "purpose",
    ]
    assert out["symbol"].tolist() == ["VEDL", "TCS"]
    assert out["ex_date"].tolist() == [
        pd.Timestamp("2015-07-10"),
        pd.Timestamp("2018-05-31"),
    ]


def test_parse_raw_csv_fields():
    raw = pd.DataFrame(
        {
            "SYMBOL": ["INFY"],
            "SERIES": ["EQ"],
            "PURPOSE": ["Bonus 1:1"],
            "EX-DATE": ["04-Sep-2018"],
        }
    )
    out = parse_raw(raw)
    assert out.loc[0, "action"] == "bonus" and out.loc[0, "share_ratio"] == 2.0


def test_parse_raw_missing_column_raises():
    with pytest.raises(ValueError, match="missing"):
        parse_raw(pd.DataFrame({"symbol": ["X"]}))
