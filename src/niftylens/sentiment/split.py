"""Split SEntFiN into train, validation and test by company family (docs/sentfin_split.md).

Writes data/processed/sentfin_split/split.parquet with the columns:
id, headline, entity, label, family, split
(family is NA for market-wide entities; split is train, val or test).

Run with:  uv run python -m niftylens.sentiment.split
"""

import hashlib
import tomllib
from pathlib import Path

import pandas as pd

from niftylens.data.sentfin import load_annotations
from niftylens.sentiment.sampling import ALIASES_FILE

REPO = Path(__file__).resolve().parents[3]
CONFIG_FILE = REPO / "configs" / "sentfin_split.toml"
ENTITIES_FILE = REPO / "configs" / "sentfin_entities.csv"
OUTPUT_FILE = REPO / "data" / "processed" / "sentfin_split" / "split.parquet"
COLUMNS = ["id", "headline", "entity", "label", "family", "split"]
LABELS = ["positive", "negative", "neutral"]
SPLITS = ["train", "val", "test"]


def load_config(path: Path = CONFIG_FILE) -> dict:
    """Return the [sentfin_split] section of sentfin_split.toml."""
    with open(path, "rb") as f:
        return tomllib.load(f)["sentfin_split"]


def load_entities(
    path: Path = ENTITIES_FILE, aliases_path: Path = ALIASES_FILE
) -> tuple[set[str], dict[str, str]]:
    """Return (market_wide, families) from the hand-checked entity list and company_aliases.csv.

    market_wide: lower-case names that are not companies.
    families: lower-case name -> family, for names the first-word rule gets wrong
    ("ril" -> "reliance", "pnb" -> "punjab"). Each alias's family is the first
    word of its company's first alias.
    """
    entities = pd.read_csv(path, dtype=str, keep_default_na=False)
    is_company = entities["kind"] == "company"
    families = {}
    for aliases in pd.read_csv(aliases_path, dtype=str, keep_default_na=False)["aliases"]:
        names = [a.strip().lower() for a in aliases.split(";") if a.strip()]
        for name in names:
            families[name] = names[0].split()[0]
    families.update(zip(entities.loc[is_company, "entity"], entities.loc[is_company, "family"]))
    return set(entities.loc[~is_company, "entity"]), families


def family_of(name: str, families: dict[str, str]) -> str:
    """The longest known name the name starts with decides its family; otherwise its first word."""
    words = name.split()
    for n in range(len(words), 0, -1):
        prefix = " ".join(words[:n])
        if prefix in families:
            return families[prefix]
    return words[0]


def prepare(annotations: pd.DataFrame, market_wide: set[str], families: dict[str, str]) -> pd.DataFrame:
    """Add a `family` column (NA if market-wide) and drop repeated (headline, entity) pairs.

    Entities are compared in lower case. Repeated pairs: one copy is kept if all
    copies agree, all are dropped if not.
    """
    df = annotations.copy()
    lower = df["entity"].str.strip().str.lower()
    df["family"] = lower.map(lambda e: family_of(e, families)).where(~lower.isin(market_wide))
    n_labels = df.groupby([df["headline"], lower])["label"].transform("nunique")
    df = df[n_labels == 1].assign(key=lower).sort_values(["id", "entity"])
    return df.drop_duplicates(["headline", "key"]).drop(columns="key")


def hash_order(families, seed: int) -> list[str]:
    """Sort families by the sha256 of "seed:name"."""
    return sorted(families, key=lambda f: hashlib.sha256(f"{seed}:{f}".encode()).hexdigest())


def hold_out(rows: pd.DataFrame, share: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (kept, held_out): families are held out in hash order until they hold `share` of company rows.

    A headline naming only held-out families goes to held_out with just those rows.
    A headline naming none stays in kept, market-wide rows included.
    A headline naming both is dropped.
    """
    counts = rows["family"].value_counts()
    rows_before = counts.loc[hash_order(counts.index, seed)].cumsum().shift(fill_value=0)
    chosen = rows_before.index[rows_before < share * counts.sum()]

    is_held = rows["family"].isin(chosen)
    is_other = rows["family"].notna() & ~is_held
    any_held = is_held.groupby(rows["headline"]).transform("any")
    any_other = is_other.groupby(rows["headline"]).transform("any")
    return rows[~any_held], rows[any_held & ~any_other & is_held]


def split_sentfin(
    annotations: pd.DataFrame,
    *,
    market_wide: set[str],
    families: dict[str, str],
    seed: int,
    test_share: float,
    val_share: float,
) -> pd.DataFrame:
    """Return the kept rows with `family` and `split` columns, sorted by id and entity."""
    rows = prepare(annotations, market_wide, families)
    rest, test = hold_out(rows, test_share, seed)
    train, val = hold_out(rest, val_share, seed)
    parts = [train.assign(split="train"), val.assign(split="val"), test.assign(split="test")]
    return pd.concat(parts)[COLUMNS].sort_values(["id", "entity"]).reset_index(drop=True)


def summarize(split: pd.DataFrame) -> pd.DataFrame:
    """Rows, headlines, families and label counts for each split."""
    groups = split.groupby("split")
    table = pd.DataFrame(
        {
            "rows": groups.size(),
            "headlines": groups["headline"].nunique(),
            "families": groups["family"].nunique(),
        }
    )
    labels = pd.crosstab(split["split"], split["label"]).reindex(columns=LABELS, fill_value=0)
    return table.join(labels).reindex(SPLITS).fillna(0).astype(int)


def main() -> None:
    config = load_config()
    market_wide, families = load_entities()
    annotations = load_annotations()
    split = split_sentfin(
        annotations,
        market_wide=market_wide,
        families=families,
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
        held = split[split["split"] == name]
        largest = held.groupby("family")["entity"].agg(
            ["size", lambda e: ", ".join(sorted(set(e.str.lower()))[:4])]
        )
        largest.columns = ["rows", "entities"]
        print(
            f"\nLargest {name} families:\n{largest.sort_values('rows', ascending=False).head(20).to_string()}"
        )


if __name__ == "__main__":
    main()
