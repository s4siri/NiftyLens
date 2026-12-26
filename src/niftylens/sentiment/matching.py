"""Match news headlines to the universe companies they name (docs/news_matching.md).

For the window, categories and blocks in configs/news_study.toml, writes:
  data/processed/news_matches/toi_matches.parquet
      one row per (headline, company): date, headline, category, symbol, n_companies
  data/processed/news_matches/coverage.csv
      matched headlines per stock and year

Run with:  uv run python -m niftylens.sentiment.matching
"""

import tomllib
from pathlib import Path

import pandas as pd

from niftylens.data.membership import build_membership
from niftylens.data.toi import TOISource
from niftylens.data.universe import load_config as load_universe_config
from niftylens.data.universe import members_on
from niftylens.sentiment.sampling import companies_in, load_aliases

REPO = Path(__file__).resolve().parents[3]
CONFIG_FILE = REPO / "configs" / "news_study.toml"
OUTPUT_DIR = REPO / "data" / "processed" / "news_matches"
COLUMNS = ["date", "headline", "category", "symbol", "n_companies"]


def load_config(path: Path = CONFIG_FILE) -> dict:
    """Return the [news_study] section of news_study.toml."""
    with open(path, "rb") as f:
        return tomllib.load(f)["news_study"]


def matching_aliases(
    blocks: list[str], aliases: list[tuple[str, str]] | None = None
) -> list[tuple[str, str | None]]:
    """Company aliases plus blocks (symbol None), longest first, ready for companies_in."""
    pairs = (load_aliases() if aliases is None else aliases) + [(b, None) for b in blocks]
    return sorted(pairs, key=lambda p: len(p[0]), reverse=True)


def in_categories(news: pd.DataFrame, prefixes: list[str]) -> pd.DataFrame:
    """Keep rows whose category is a prefix or starts with prefix + "." ("business", "business.india-business")."""
    category = news["category"].fillna("")
    keep = pd.Series(False, index=news.index)
    for prefix in prefixes:
        keep |= (category == prefix) | category.str.startswith(prefix + ".")
    return news[keep]


def match_headlines(
    news: pd.DataFrame, aliases: list[tuple[str, str | None]], universe: list[str]
) -> pd.DataFrame:
    """One row per (headline, universe company it names). A headline repeated on one date counts once."""
    members = set(universe)
    df = news.drop_duplicates(["date", "headline"])
    found = df["headline"].map(lambda h: sorted((companies_in(h, aliases) - {None}) & members))
    df = df.assign(symbol=found, n_companies=found.map(len))
    df = df[df["n_companies"] > 0].explode("symbol")
    return df[COLUMNS].sort_values(["date", "symbol", "headline"], kind="stable").reset_index(drop=True)


def coverage(matches: pd.DataFrame, universe: list[str]) -> pd.DataFrame:
    """Matched headlines per stock (rows) and year (columns) plus a total; every universe stock appears."""
    table = pd.crosstab(matches["symbol"], matches["date"].dt.year).reindex(sorted(universe), fill_value=0)
    table.columns.name = None
    table["total"] = table.sum(axis=1)
    return table.sort_values(["total"], ascending=False, kind="stable")


def main() -> None:
    config = load_config()
    universe = members_on(build_membership(), load_universe_config()["start_date"])
    news = in_categories(TOISource().load(config["start"], config["end"]), config["category_prefixes"])
    matches = match_headlines(news, matching_aliases(config["blocks"]), universe)
    table = coverage(matches, universe)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    matches.to_parquet(OUTPUT_DIR / "toi_matches.parquet", index=False)
    table.to_csv(OUTPUT_DIR / "coverage.csv")

    n_unique = len(news.drop_duplicates(["date", "headline"]))
    n_matched = len(matches.drop_duplicates(["date", "headline"]))
    print(f"Wrote {OUTPUT_DIR}")
    print(
        f"{n_unique} headlines from {config['start']} to {config['end']} in {config['category_prefixes']}; "
        f"{n_matched} name a universe company ({len(matches)} headline-company rows)\n"
    )
    print(table.to_string())


if __name__ == "__main__":
    main()
