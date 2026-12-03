"""Tests for niftylens.data.membership.

Part 1 tests the logic on tiny made-up stocks.
Part 2 checks the real files in configs/.
"""

import re

import pandas as pd
import pytest

from niftylens.data.membership import (
    CHANGES_FILE,
    CONFIGS,
    OUTPUT_FILE,
    RENAMES_FILE,
    build_membership,
    build_periods,
    read_changes,
    read_renames,
    to_current_symbols,
)

# The five periods when the index had a 51st stock: from the day it joined up
# to, but not including, the day it left. On every other day there are 50.
TEMPORARY_51ST = [
    ("2016-04-01", "2017-09-29"),  # Tata Motors DVR
    ("2023-07-20", "2023-09-07"),  # Jio Financial Services (Reliance demerger)
    ("2025-01-06", "2025-02-10"),  # ITC Hotels (ITC demerger)
    ("2025-10-14", "2025-11-17"),  # TMCV (Tata Motors demerger)
    ("2025-12-05", "2026-02-24"),  # Kwality Wall's (HUL demerger)
]


# ---------------------------------------------------------------------------
# Helpers. These are complete: use them as they are.
# ---------------------------------------------------------------------------


def make_start(symbols):
    """Make a start list shaped like read_start's output.

    make_start(["AAA", "BBB"]) gives two members named "AAA Ltd." and "BBB Ltd.".
    """
    return pd.DataFrame({"symbol": symbols, "company": [f"{s} Ltd." for s in symbols]})


def make_changes(rows):
    """Make a change log shaped like read_changes's output.

    Each row is (date, out_symbol, in_symbol). Use "" when nobody leaves or
    nobody joins, as in the real file. For example:
        make_changes([("2020-03-27", "BBB", "CCC"), ("2020-09-25", "", "")])
    """
    changes = pd.DataFrame(rows, columns=["effective_date", "out_symbol", "in_symbol"])
    changes["in_company"] = [f"{s} Ltd." if s else "" for s in changes["in_symbol"]]
    changes["effective_date"] = pd.to_datetime(changes["effective_date"], format="%Y-%m-%d")
    return changes


def as_rows(periods):
    """Return the periods as CSV lines, sorted like the real file, without the header.

    For example: ["AAA,AAA Ltd.,,", "BBB,BBB Ltd.,,2020-03-27"]
    """
    ordered = periods.sort_values(["symbol", "entry_date"], na_position="first")
    return ordered.to_csv(index=False, date_format="%Y-%m-%d").splitlines()[1:]


# ---------------------------------------------------------------------------
# Part 1: the logic, on made-up stocks.
# Replace each pytest.fail(...) line with your test.
# ---------------------------------------------------------------------------


def test_swap_closes_one_period_and_opens_another():
    """A swap ends one stock's period and starts another's.

    AAA and BBB start as members. On 2020-03-27 BBB leaves and CCC joins.
    """
    start = make_start(["AAA", "BBB"])
    changes = make_changes([("2020-03-27", "BBB", "CCC")])
    periods = build_periods(start, changes)
    assert as_rows(periods) == [
        "AAA,AAA Ltd.,,",
        "BBB,BBB Ltd.,,2020-03-27",
        "CCC,CCC Ltd.,2020-03-27,",
    ]


def test_stock_that_leaves_and_rejoins_gets_two_periods():
    """A stock that leaves and later comes back gets two separate periods.

    AAA and BBB start. On 2018-03-29 BBB leaves and CCC joins.
    On 2020-03-27 AAA leaves and BBB joins again.
    """
    start = make_start(["AAA", "BBB"])
    changes = make_changes(
        [
            ("2018-03-29", "BBB", "CCC"),
            ("2020-03-27", "AAA", "BBB"),
        ]
    )
    periods = build_periods(start, changes)
    assert as_rows(periods) == [
        "AAA,AAA Ltd.,,2020-03-27",
        "BBB,BBB Ltd.,,2018-03-29",
        "BBB,BBB Ltd.,2020-03-27,",
        "CCC,CCC Ltd.,2018-03-29,",
    ]


def test_rows_with_a_blank_side():
    """Rows where nobody leaves, nobody joins, or nothing happens.

    AAA and BBB start. On 2023-07-20 TMP joins and nobody leaves (a 51st
    stock). On 2023-09-07 TMP leaves and nobody joins. 2023-09-29 is a review
    with no change at all.
    """
    start = make_start(["AAA", "BBB"])
    changes = make_changes(
        [
            ("2023-07-20", "", "TMP"),
            ("2023-09-07", "TMP", ""),
            ("2023-09-29", "", ""),
        ]
    )
    periods = build_periods(start, changes)
    assert as_rows(periods) == [
        "AAA,AAA Ltd.,,",
        "BBB,BBB Ltd.,,",
        "TMP,TMP Ltd.,2023-07-20,2023-09-07",
    ]


def test_leaving_when_not_a_member_raises():
    """A change that removes a stock which isn't in the index raises ValueError."""
    start = make_start(["AAA", "BBB"])
    changes = make_changes([("2020-03-27", "ZZZ", "CCC")])
    with pytest.raises(ValueError, match="'ZZZ' leaves but is not a member"):
        build_periods(start, changes)


def test_joining_when_already_a_member_raises():
    """A change that adds a stock which is already in the index raises ValueError."""
    start = make_start(["AAA", "BBB"])
    changes = make_changes([("2020-03-27", "AAA", "BBB")])
    with pytest.raises(ValueError, match="'BBB' joins but is already a member"):
        build_periods(start, changes)


def test_duplicate_start_symbol_raises():
    """A start list with the same symbol twice raises ValueError."""
    start = make_start(["AAA", "AAA"])
    changes = make_changes([])
    with pytest.raises(ValueError, match="Duplicate symbol 'AAA'"):
        build_periods(start, changes)


def test_blank_date_raises(tmp_path):
    """read_changes refuses a blank effective_date and gives its line number."""
    path = tmp_path / "changes.csv"
    path.write_text(
        "effective_date,out_symbol,in_symbol,in_company\n"
        "2020-03-27,BBB,CCC,CCC Ltd.\n"
        ",AAA,DDD,DDD Ltd.\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=re.escape("line(s): [3]")):
        read_changes(path)


def test_renames_replace_old_symbols_only():
    """to_current_symbols turns OLD into NEW and leaves other symbols alone.

    It must also leave the table you pass in unchanged.
    """
    original = pd.DataFrame({"symbol": ["OLD", "TCS"]})
    result = to_current_symbols(original, {"OLD": "NEW"})
    assert result["symbol"].tolist() == ["NEW", "TCS"]
    assert original["symbol"].tolist() == ["OLD", "TCS"]


# ---------------------------------------------------------------------------
# Part 2: checks on the real files in configs/.
# ---------------------------------------------------------------------------


def test_committed_file_matches_a_fresh_build():
    """configs/nifty50_membership.csv is exactly what the code writes today."""
    actual = (CONFIGS / OUTPUT_FILE).read_text(encoding="utf-8")
    expected = build_membership().to_csv(index=False, date_format="%Y-%m-%d")
    assert actual == expected, "Rebuild with: uv run python -m niftylens.data.membership"


def test_periods_of_a_stock_do_not_overlap():
    """Each period ends after it starts, and a stock's next period starts on
    or after the day its previous one ended."""
    membership = build_membership()
    prev = None
    for row in membership.itertuples(index=False):
        if pd.notna(row.entry_date) and pd.notna(row.exit_date):
            assert row.entry_date < row.exit_date, f"{row.symbol}: entry {row.entry_date} >= exit {row.exit_date}"
        if prev is not None and prev.symbol == row.symbol:
            assert pd.notna(prev.exit_date), f"{row.symbol}: open period before another period"
            assert pd.notna(row.entry_date), f"{row.symbol}: second period has blank entry_date"
            assert prev.exit_date <= row.entry_date, (
                f"{row.symbol}: previous exit {prev.exit_date} > next entry {row.entry_date}"
            )
        prev = row


def expected_members(day: pd.Timestamp) -> int:
    """Return 51 if day falls inside any TEMPORARY_51ST window, otherwise 50."""
    for start_str, end_str in TEMPORARY_51ST:
        if pd.Timestamp(start_str) <= day < pd.Timestamp(end_str):
            return 51
    return 50


def test_index_has_50_members_except_known_51st_stock_periods():
    """On 1 Jan 2015 and on every change date the index has 50 members, or 51
    inside one of the TEMPORARY_51ST periods."""
    membership = build_membership()
    change_dates = read_changes(CONFIGS / CHANGES_FILE)["effective_date"].tolist()
    days_to_check = [pd.Timestamp("2015-01-01"), *change_dates]

    for day in days_to_check:
        is_member = (membership["entry_date"].isna() | (membership["entry_date"] <= day)) & (
            membership["exit_date"].isna() | (membership["exit_date"] > day)
        )
        count = int(is_member.sum())
        expected = expected_members(day)
        assert count == expected, f"{day.date()}: expected {expected} members, got {count}"


def test_renames_are_complete():
    """No rename chains (A becomes B, then B becomes C), and no old symbol is
    left in the membership table."""
    renames = read_renames(CONFIGS / RENAMES_FILE)
    old_symbols = set(renames)
    new_symbols = set(renames.values())
    assert (old_symbols & new_symbols) == set(), f"Rename chain found: {old_symbols & new_symbols}"

    membership_symbols = set(build_membership()["symbol"])
    leftover_old = membership_symbols & old_symbols
    assert leftover_old == set(), f"Old symbols still in membership table: {leftover_old}"


def test_symbols_and_companies_are_clean():
    """Every symbol is only capital letters, digits, & or -. Every company name
    is filled in, with no spaces at either end."""
    membership = build_membership()
    for row in membership.itertuples(index=False):
        assert re.fullmatch(r"[A-Z0-9&-]+", row.symbol), f"Bad symbol: {row.symbol!r}"
        assert row.company and row.company == row.company.strip(), f"Bad company: {row.company!r}"
