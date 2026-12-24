"""Split SEntFiN into train, validation and test by company (docs/sentfin_split.md).

Writes data/processed/sentfin_split/split.parquet with the columns:
id, headline, entity, label, company, split
(company is NA for market-wide entities; split is train, val or test).

Run with:  uv run python -m niftylens.sentiment.split
"""

import hashlib
import tomllib
from pathlib import Path

import pandas as pd

from niftylens.data.sentfin import load_annotations
from niftylens.sentiment.sampling import load_aliases

REPO = Path(__file__).resolve().parents[3]
CONFIG_FILE = REPO / "configs" / "sentfin_split.toml"
OUTPUT_FILE = REPO / "data" / "processed" / "sentfin_split" / "split.parquet"
COLUMNS = ["id", "headline", "entity", "label", "company", "split"]
LABELS = ["positive", "negative", "neutral"]
SPLITS = ["train", "val", "test"]


def load_config(path: Path = CONFIG_FILE) -> dict:
    """Return the [sentfin_split] section of sentfin_split.toml."""
    with open(path, "rb") as f:
        return tomllib.load(f)["sentfin_split"]


def load_alias_keys() -> dict[str, str]:
    """Lower-cased alias -> NSE symbol, from configs/company_aliases.csv."""
    return {alias.lower(): symbol for alias, symbol in load_aliases()}


def prepare(annotations: pd.DataFrame, market_wide: set[str], aliases: dict[str, str]) -> pd.DataFrame:
    """Add a `company` column and drop repeated (headline, entity) pairs.

    company is the lower-cased entity, or its NSE symbol if it is a known alias,
    so "RIL" and "Reliance Industries" are one company; it is NA if market-wide.
    Repeated pairs: one copy is kept if all copies agree, all are dropped if not.
    """
    df = annotations.copy()
    lower = df["entity"].str.strip().str.lower()
    df["company"] = lower.map(lambda e: aliases.get(e, e)).where(~lower.isin(market_wide))
    key = df["company"].fillna(lower)
    n_labels = df.groupby([df["headline"], key])["label"].transform("nunique")
    df = df[n_labels == 1].assign(key=key).sort_values(["id", "entity"])
    return df.drop_duplicates(["headline", "key"]).drop(columns="key")


def hash_order(companies, seed: int) -> list[str]:
    """Sort companies by the sha256 of "seed:name"."""
    return sorted(companies, key=lambda c: hashlib.sha256(f"{seed}:{c}".encode()).hexdigest())


def hold_out(rows: pd.DataFrame, share: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (kept, held_out): companies are held out in hash order until they hold `share` of company rows.

    A headline naming only held-out companies goes to held_out with just those rows.
    A headline naming none stays in kept, market-wide rows included.
    A headline naming both is dropped.
    """
    counts = rows["company"].value_counts()
    rows_before = counts.loc[hash_order(counts.index, seed)].cumsum().shift(fill_value=0)
    chosen = rows_before.index[rows_before < share * counts.sum()]

    is_held = rows["company"].isin(chosen)
    is_other = rows["company"].notna() & ~is_held
    any_held = is_held.groupby(rows["headline"]).transform("any")
    any_other = is_other.groupby(rows["headline"]).transform("any")
    return rows[~any_held], rows[any_held & ~any_other & is_held]


def split_sentfin(
    annotations: pd.DataFrame,
    *,
    market_wide: set[str],
    aliases: dict[str, str],
    seed: int,
    test_share: float,
    val_share: float,
) -> pd.DataFrame:
    """Return the kept rows with `company` and `split` columns, sorted by id and entity."""
    rows = prepare(annotations, market_wide, aliases)
    rest, test = hold_out(rows, test_share, seed)
    train, val = hold_out(rest, val_share, seed)
    parts = [train.assign(split="train"), val.assign(split="val"), test.assign(split="test")]
    return pd.concat(parts)[COLUMNS].sort_values(["id", "entity"]).reset_index(drop=True)


def summarize(split: pd.DataFrame) -> pd.DataFrame:
    """Rows, headlines, companies and label counts for each split."""
    groups = split.groupby("split")
    table = pd.DataFrame(
        {
            "rows": groups.size(),
            "headlines": groups["headline"].nunique(),
            "companies": groups["company"].nunique(),
        }
    )
    labels = pd.crosstab(split["split"], split["label"]).reindex(columns=LABELS, fill_value=0)
    return table.join(labels).reindex(SPLITS).fillna(0).astype(int)


def main() -> None:
    config = load_config()
    annotations = load_annotations()
    split = split_sentfin(
        annotations,
        market_wide=set(config["market_wide"]),
        aliases=load_alias_keys(),
        seed=config["seed"],
        test_share=config["test_share"],
        val_share=config["val_share"],
    )
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    split.to_parquet(OUTPUT_FILE, index=False)

    print(f"Wrote {OUTPUT_FILE}")
    print(f"{len(annotations)} rows in, {len(split)} kept, {len(annotations) - len(split)} dropped\n")
    print(summarize(split).to_string())
    for name in ["test", "val"]:
        largest = split.loc[split["split"] == name, "company"].value_counts().head(20)
        print(f"\nLargest {name} companies:\n{largest.to_string()}")


if __name__ == "__main__":
    main()
