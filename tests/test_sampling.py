"""Tests for niftylens.sentiment.sampling. No network, no real snapshot needed."""

import pandas as pd
import pytest

from niftylens.sentiment.sampling import (
    ALIASES_FILE,
    candidates,
    companies_in,
    draw_sample,
    load_aliases,
    load_config,
)

ALIASES = load_aliases()
MEMBERSHIP_FILE = ALIASES_FILE.parent / "nifty50_membership.csv"


def make_news(headlines):
    """Complete helper. A tiny news table like InfinewsSource.load() returns: date, headline, url."""
    return pd.DataFrame(
        {
            "date": pd.to_datetime(["2025-03-01"] * len(headlines)),
            "headline": headlines,
            "url": [f"https://example.com/{i}" for i in range(len(headlines))],
        }
    )


def make_candidates(companies):
    """Complete helper. A candidates table with one row per entry in companies, on different dates."""
    n = len(companies)
    return pd.DataFrame(
        {
            "date": pd.date_range("2025-02-07", periods=n, freq="D"),
            "headline": [f"Headline {i}" for i in range(n)],
            "url": [f"https://example.com/{i}" for i in range(n)],
            "company": companies,
        }
    )


def test_load_aliases_puts_longest_first():
    """ALIASES is sorted longest alias first, and contains ("ITC Hotels", "ITCHOTELS")."""
    lengths = [len(alias) for alias, _ in ALIASES]
    assert lengths == sorted(lengths, reverse=True)
    assert ("ITC Hotels", "ITCHOTELS") in ALIASES


def test_longer_alias_wins():
    """"ITC Hotels shares jump" gives {"ITCHOTELS"} only; "ITC Q1 profit up" gives {"ITC"}."""
    assert companies_in("ITC Hotels shares jump", ALIASES) == {"ITCHOTELS"}
    assert companies_in("ITC Q1 profit up", ALIASES) == {"ITC"}


def test_whole_words_only():
    """"BEL" matches in "BEL wins order" but not inside "belt"; "Titanic" doesn't match Titan."""
    assert companies_in("BEL wins order", ALIASES) == {"BEL"}
    assert companies_in("belt tightening", ALIASES) == set()
    assert companies_in("Titanic", ALIASES) == set()


def test_names_with_ampersands():
    """"L&T" gives {"LT"} and "M&M" gives {"M&M"}."""
    assert companies_in("L&T", ALIASES) == {"LT"}
    assert companies_in("M&M", ALIASES) == {"M&M"}


def test_curly_apostrophe_matches():
    """"Dr Reddy\u2019s gains" (curly apostrophe) gives {"DRREDDY"}."""
    assert companies_in("Dr Reddy\u2019s gains", ALIASES) == {"DRREDDY"}


def test_two_companies_are_both_found():
    """"Tech Mahindra and Kotak Mahindra Bank fall" gives {"TECHM", "KOTAKBANK"}."""
    assert companies_in("Tech Mahindra and Kotak Mahindra Bank fall", ALIASES) == {
        "TECHM",
        "KOTAKBANK",
    }


def test_non_member_is_not_matched():
    """"Reliance Power surges" names no member, so the result is empty."""
    assert companies_in("Reliance Power surges", ALIASES) == set()


def test_candidates_keep_one_company_headlines_once():
    """Repeated titles and headlines naming 0 or 2 companies are dropped."""
    news = make_news(
        [
            "Wipro gains",
            "Wipro gains",
            "TCS and Infosys fall",
            "Nifty ends flat",
            "ITC Q1 profit up",
        ]
    )
    cands = candidates(news, ALIASES)
    assert cands["headline"].tolist() == ["Wipro gains", "ITC Q1 profit up"]
    assert cands["company"].tolist() == ["WIPRO", "ITC"]
    assert cands.index.tolist() == [0, 1]


def test_draw_sample_caps_each_company():
    """With a cap of 3, no company appears more than 3 times."""
    cands = make_candidates(["WIPRO"] * 10 + ["ITC"] * 10)
    sample = draw_sample(cands, size=6, per_company_cap=3, seed=1)
    assert sample["company"].value_counts().to_dict() == {"WIPRO": 3, "ITC": 3}


def test_draw_sample_output_shape():
    """ids run 1..n, dates are sorted, label and notes are empty strings."""
    cands = make_candidates(["WIPRO"] * 10 + ["ITC"] * 10)
    sample = draw_sample(cands, size=6, per_company_cap=3, seed=1)
    assert sample["id"].tolist() == [1, 2, 3, 4, 5, 6]
    assert sample["date"].is_monotonic_increasing
    assert (sample["label"] == "").all()
    assert (sample["notes"] == "").all()


def test_same_seed_gives_same_sample():
    """Two draws with the same seed are identical."""
    cands = make_candidates(["WIPRO"] * 10 + ["ITC"] * 10)
    first = draw_sample(cands, size=6, per_company_cap=3, seed=42)
    second = draw_sample(cands, size=6, per_company_cap=3, seed=42)
    pd.testing.assert_frame_equal(first, second)


def test_too_few_headlines_raises():
    """Asking for more headlines than the cap allows raises ValueError."""
    cands = make_candidates(["WIPRO"] * 10)
    with pytest.raises(ValueError, match="Only 3"):
        draw_sample(cands, size=5, per_company_cap=3, seed=1)


def test_config_is_valid():
    """The real labelling.toml: start before end, 0 < cap <= size, output ends in .csv."""
    config = load_config()
    assert config["start"] < config["end"]
    assert 0 < config["per_company_cap"] <= config["size"]
    assert config["output"].endswith(".csv")


def test_alias_file_is_clean():
    """No alias is listed twice, and every symbol is in nifty50_membership.csv."""
    alias_names = [alias for alias, _ in ALIASES]
    assert len(alias_names) == len(set(alias_names))

    membership_symbols = set(pd.read_csv(MEMBERSHIP_FILE, dtype=str)["symbol"])
    alias_symbols = {symbol for _, symbol in ALIASES}
    assert alias_symbols <= membership_symbols