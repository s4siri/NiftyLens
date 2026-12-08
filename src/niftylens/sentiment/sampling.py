"""Pick the IN-FINews headlines that both of us label by hand.

Keeps headlines that name exactly one Nifty 50 company (using
configs/company_aliases.csv), drops repeated titles, caps how many come from
any one company, and draws the sample with a fixed seed, so the same
headlines come out every time. Writes labels/infinews_sample.csv with the
columns: id, headline, company, label, notes, date, url
(label and notes are left blank for the labellers).

Run with:  uv run python -m niftylens.sentiment.sampling
"""

import re
import tomllib
from pathlib import Path

import pandas as pd

from niftylens.data.infinews import InfinewsSource

REPO = Path(__file__).resolve().parents[3]
CONFIG_FILE = REPO / "configs" / "labelling.toml"
ALIASES_FILE = REPO / "configs" / "company_aliases.csv"
OUTPUT_COLUMNS = ["id", "headline", "company", "label", "notes", "date", "url"]


def load_config(path: Path = CONFIG_FILE) -> dict:
    """Return the [infinews_sample] section of labelling.toml."""
    with open(path, "rb") as f:
        return tomllib.load(f)["infinews_sample"]


def load_aliases(path: Path = ALIASES_FILE) -> list[tuple[str, str]]:
    """Return (alias, symbol) pairs, longest alias first.

    Longest first matters: "ITC Hotels" must be tried before "ITC".
    """
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    pairs = [
        (alias.strip(), row.symbol)
        for row in df.itertuples(index=False)
        for alias in row.aliases.split(";")
        if alias.strip()
    ]
    return sorted(pairs, key=lambda p: len(p[0]), reverse=True)


def companies_in(headline: str, aliases: list[tuple[str, str]]) -> set[str]:
    """Return the symbols of every company the headline names.

    Matches whole words only and is case-sensitive ("BEL" but not "belt").
    Once a longer alias matches, that part of the headline is used up, so
    "ITC Hotels" gives ITCHOTELS and not ITC as well. Curly apostrophes are
    treated as straight ones ("Dr Reddy’s" matches "Dr Reddy's").
    """
    text = headline.replace("\u2019", "'")
    found: set[str] = set()
    for alias, symbol in aliases:
        pattern = r"(?<![A-Za-z0-9])" + re.escape(alias) + r"(?![A-Za-z0-9])"
        if re.search(pattern, text):
            found.add(symbol)
            text = re.sub(pattern, " ", text)
    return found


def candidates(news: pd.DataFrame, aliases: list[tuple[str, str]]) -> pd.DataFrame:
    """Return headlines naming exactly one company, each title once.

    Adds a `company` column with that company's symbol.
    """
    df = news.drop_duplicates(subset="headline", keep="first")
    found = df["headline"].map(lambda h: companies_in(h, aliases))
    mask = found.map(len) == 1
    result = df.loc[mask].copy()
    result["company"] = found.loc[mask].map(lambda s: next(iter(s)))
    return result.reset_index(drop=True)


def draw_sample(cands: pd.DataFrame, size: int, per_company_cap: int, seed: int) -> pd.DataFrame:
    """Shuffle with the seed, keep at most per_company_cap rows per company, take `size` rows.

    Returns them sorted by date with an `id` column 1..n and empty label and notes.
    Raises ValueError if fewer than `size` rows are available.
    """
    shuffled = cands.sample(frac=1, random_state=seed)
    capped = shuffled[shuffled.groupby("company").cumcount() < per_company_cap]
    if len(capped) < size:
        raise ValueError(f"Only {len(capped)} headlines available after capping, need {size}")
    sample = capped.head(size).sort_values(["date", "headline"], ignore_index=True)
    sample.insert(0, "id", range(1, len(sample) + 1))
    sample["label"] = ""
    sample["notes"] = ""
    return sample


def main() -> None:
    config = load_config()
    news = InfinewsSource().load(config["start"], config["end"])
    cands = candidates(news, load_aliases())
    sample = draw_sample(cands, config["size"], config["per_company_cap"], config["seed"])
    output = REPO / config["output"]
    output.parent.mkdir(parents=True, exist_ok=True)
    sample[OUTPUT_COLUMNS].to_csv(output, index=False, date_format="%Y-%m-%d")
    print(f"{len(cands)} candidate headlines; wrote {len(sample)} to {output}")
    print(sample["company"].value_counts().describe())


if __name__ == "__main__":
    main()