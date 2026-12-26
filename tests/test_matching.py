"""Tests for niftylens.sentiment.matching. No real snapshot needed."""

import pandas as pd

from niftylens.sentiment.matching import (
    coverage,
    in_categories,
    load_config,
    match_headlines,
    matching_aliases,
)
from niftylens.sentiment.sampling import companies_in, load_aliases

ALIASES = [("HDFC", "HDFC"), ("HDFC Bank", "HDFCBANK"), ("SBI", "SBIN"), ("SBI Life", "SBILIFE")]
UNIVERSE = ["HDFC", "HDFCBANK", "SBIN"]


def news(rows):
    """A table like a news loader returns, from (date, headline, category) tuples."""
    df = pd.DataFrame(rows, columns=["date", "headline", "category"])
    df["date"] = pd.to_datetime(df["date"])
    return df


def symbols_by_headline(matches):
    return matches.groupby("headline")["symbol"].apply(set).to_dict()


def test_blocks_use_up_the_name_and_count_for_no_one():
    aliases = matching_aliases(["HDFC MF"], ALIASES)
    matches = match_headlines(
        news(
            [
                ("2018-07-18", "HDFC MF IPO opens", "business"),
                ("2018-07-19", "HDFC Bank and HDFC gain", "business"),
            ]
        ),
        aliases,
        UNIVERSE,
    )
    assert symbols_by_headline(matches) == {"HDFC Bank and HDFC gain": {"HDFC", "HDFCBANK"}}


def test_only_universe_companies_are_kept():
    matches = match_headlines(
        news(
            [("2017-10-03", "SBI Life lists today", "business"), ("2017-10-04", "SBI cuts rates", "business")]
        ),
        matching_aliases([], ALIASES),
        UNIVERSE,
    )
    assert symbols_by_headline(matches) == {"SBI cuts rates": {"SBIN"}}


def test_a_headline_repeated_on_one_date_counts_once_but_not_across_dates():
    matches = match_headlines(
        news(
            [
                ("2019-01-01", "SBI cuts rates", "business"),
                ("2019-01-01", "SBI cuts rates", "business.india-business"),
                ("2019-01-02", "SBI cuts rates", "business"),
            ]
        ),
        matching_aliases([], ALIASES),
        UNIVERSE,
    )
    assert matches["date"].dt.day.tolist() == [1, 2]


def test_one_row_per_company_with_the_count_of_companies():
    matches = match_headlines(
        news([("2019-01-01", "SBI and HDFC Bank cut rates", "business")]),
        matching_aliases([], ALIASES),
        UNIVERSE,
    )
    assert matches[["symbol", "n_companies"]].values.tolist() == [["HDFCBANK", 2], ["SBIN", 2]]
    assert matches.columns.tolist() == ["date", "headline", "category", "symbol", "n_companies"]


def test_categories_match_whole_prefixes_only():
    df = news(
        [
            ("2019-01-01", "a", "business"),
            ("2019-01-01", "b", "business.india-business"),
            ("2019-01-01", "c", "business-standard"),
            ("2019-01-01", "d", "city.mumbai"),
            ("2019-01-01", "e", None),
        ]
    )
    assert in_categories(df, ["business"])["headline"].tolist() == ["a", "b"]


def test_coverage_lists_every_universe_stock_by_year():
    matches = match_headlines(
        news(
            [
                ("2018-05-01", "SBI cuts rates", "business"),
                ("2019-05-01", "SBI hikes rates", "business"),
                ("2019-06-01", "HDFC Bank gains", "business"),
            ]
        ),
        matching_aliases([], ALIASES),
        UNIVERSE,
    )
    table = coverage(matches, UNIVERSE)
    assert table.to_dict(orient="index") == {
        "SBIN": {2018: 1, 2019: 1, "total": 2},
        "HDFCBANK": {2018: 0, 2019: 1, "total": 1},
        "HDFC": {2018: 0, 2019: 0, "total": 0},
    }


def test_real_aliases_and_blocks_settle_the_toi_cases():
    aliases = matching_aliases(load_config()["blocks"])
    cases = {
        "PNB fraud: CBI quizzes Nirav Modi's CFO": {"PNB"},
        "PNB Housing Finance Q2 net up": set(),
        "ICICI Lombard General shares rise": set(),
        "ICICI annual general meeting: Shareholders seek clarity": {"ICICIBANK"},
        "HDFC mutual fund IPO at price band": set(),
        "HDFC Bank; Kotak net up; Axis's declines": {"HDFCBANK", "AXISBANK"},
        "Jio tariff hike boosts telecom stocks": {"RELIANCE"},
        "Cairn Energy gets $1.6 billion tax demand": set(),
        "Cairn India Q3 up manifold": {"CAIRN"},
        "Gujarat Ambuja Exports starts commercial ops": set(),
        "Ambuja; ACC call off merger after 10 months": {"ACC", "AMBUJACEM"},
        "Zee Learn calls off merger": set(),
        "SBI Card IPO opens": set(),
        "L&T Infotech wins deal": set(),
        "L&T bags order": {"LT"},
        "Infy CFO resigns": {"INFY"},
        "CIL selloff: Govt raises over Rs 22k crore": {"COALINDIA"},
    }
    found = {h: companies_in(h, aliases) - {None} for h in cases}
    assert found == cases


def test_config_is_usable():
    config = load_config()
    alias_names = {alias for alias, _ in load_aliases()}
    assert config["start"] < config["end"]
    assert len(config["blocks"]) == len(set(config["blocks"]))
    assert not alias_names & set(config["blocks"])
