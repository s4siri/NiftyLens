"""Tests for niftylens.data.universe.

Part 1 tests the logic on a tiny made-up membership table.
Part 2 checks the real files in configs/.
"""

from datetime import date

import pandas as pd
import pytest

from niftylens.data.membership import build_membership
from niftylens.data.universe import load_config, members_between, members_on

# ---------------------------------------------------------------------------
# Helpers. These are complete: use them as they are.
# ---------------------------------------------------------------------------

# A made-up history, written as (symbol, entry_date, exit_date); "" is blank.
#   AAA  a member the whole time
#   BBB  leaves on 2016-03-31, replaced by CCC that same day
#   DDD  leaves on 2015-06-30 (replaced by EEE) and rejoins on 2017-01-02,
#        when EEE leaves
FAKE_PERIODS = [
    ("AAA", "", ""),
    ("BBB", "", "2016-03-31"),
    ("CCC", "2016-03-31", ""),
    ("DDD", "", "2015-06-30"),
    ("DDD", "2017-01-02", ""),
    ("EEE", "2015-06-30", "2017-01-02"),
]


def make_membership(periods=FAKE_PERIODS):
    """Return a membership table shaped like build_membership()'s."""
    df = pd.DataFrame(periods, columns=["symbol", "entry_date", "exit_date"])
    df["company"] = df["symbol"] + " Ltd."
    for column in ["entry_date", "exit_date"]:
        df[column] = pd.to_datetime(df[column].replace("", None), format="%Y-%m-%d")
    return df[["symbol", "company", "entry_date", "exit_date"]]


# ---------------------------------------------------------------------------
# Part 1: the logic, on made-up stocks
# ---------------------------------------------------------------------------


def test_entry_day_counts_and_exit_day_does_not():
    """BBB leaves and CCC joins on 2016-03-31."""
    m = make_membership()
    assert members_on(m, date(2016, 3, 30)) == ["AAA", "BBB", "EEE"]
    assert members_on(m, date(2016, 3, 31)) == ["AAA", "CCC", "EEE"]


def test_blank_dates_mean_no_limit():
    """Blank entry_date means in from the start; blank exit_date means still in."""
    m = make_membership()
    assert members_on(m, date(1990, 1, 1)) == ["AAA", "BBB", "DDD"]
    assert members_on(m, date(2099, 1, 1)) == ["AAA", "CCC", "DDD"]


def test_result_is_a_sorted_list():
    """Even with reversed input rows, members_on returns a sorted Python list."""
    m = make_membership(list(reversed(FAKE_PERIODS)))
    result = members_on(m, date(2015, 1, 1))
    assert isinstance(result, list)
    assert result == ["AAA", "BBB", "DDD"]


def test_a_stock_with_two_periods_appears_once():
    """DDD's two periods over 2015-2018 appear once in members_between."""
    m = make_membership()
    result = members_between(m, date(2015, 1, 1), date(2018, 1, 1))
    assert result == ["AAA", "BBB", "CCC", "DDD", "EEE"]
    assert result.count("DDD") == 1


def test_window_edges():
    """Exiting on the first day excludes a stock; entering on the last day includes it."""
    m = make_membership()
    assert members_between(m, date(2016, 3, 31), date(2016, 12, 31)) == [
        "AAA",
        "CCC",
        "EEE",
    ]
    assert members_between(m, date(2015, 1, 1), date(2015, 6, 30)) == [
        "AAA",
        "BBB",
        "DDD",
        "EEE",
    ]


def test_one_day_window_matches_members_on():
    """A single-day window gives the same result as members_on."""
    m = make_membership()
    for day in [
        date(2015, 6, 29),
        date(2015, 6, 30),
        date(2016, 3, 30),
        date(2016, 3, 31),
        date(2017, 1, 2),
    ]:
        assert members_between(m, day, day) == members_on(m, day)


def test_start_after_end_raises():
    """start after end raises ValueError."""
    with pytest.raises(ValueError):
        members_between(make_membership(), date(2020, 1, 1), date(2019, 1, 1))


# ---------------------------------------------------------------------------
# Part 2: the real files in configs/
# ---------------------------------------------------------------------------


def test_start_date_has_50_members():
    """universe.toml starts on 2015-01-01 and that day has 50 members."""
    start = load_config()["start_date"]
    assert start == date(2015, 1, 1)
    assert len(members_on(build_membership(), start)) == 50


def test_yes_bank_is_in_the_past_universe_only():
    """YESBANK is in on 2019-01-01 and out on its exit date 2020-03-19."""
    m = build_membership()
    assert "YESBANK" in members_on(m, date(2019, 1, 1))
    assert "YESBANK" not in members_on(m, date(2020, 3, 19))


def test_news_window_includes_both_ends():
    """Everyone in on the first or last day of the news window is in members_between."""
    m = build_membership()
    start, end = date(2015, 1, 1), date(2020, 6, 30)
    window = set(members_between(m, start, end))
    assert set(members_on(m, start)) <= window
    assert set(members_on(m, end)) <= window