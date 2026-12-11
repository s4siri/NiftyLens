"""SEntFiN 1.1: 10,753 Indian financial headlines, each labelled per entity.

Each headline names one or more entities (companies, but also "Nifty",
"gold", "Sebi" ...) with a sentiment for each: positive, negative or neutral.
It has no dates, so it is a labelled training set, not a NewsSource.

Kaggle needs a login, so the CSV is downloaded by hand into
data/cache/sentfin/ (see configs/news_sources.toml). check_download() only
verifies it. build_snapshot() saves data/snapshots/sentfin/<date>/sentfin.parquet
plus manifest.csv.

Build a snapshot with:  uv run python -m niftylens.data.sentfin
"""

import json
import tomllib
from datetime import date
from pathlib import Path

import pandas as pd

from niftylens.data.manifest import manifest_row, sha256_of, write_manifest

REPO = Path(__file__).resolve().parents[3]
CONFIG_FILE = REPO / "configs" / "news_sources.toml"
CACHE_DIR = REPO / "data" / "cache" / "sentfin"
SNAPSHOT_ROOT = REPO / "data" / "snapshots" / "sentfin"
SNAPSHOT_FILE = "sentfin.parquet"
SOURCE = "sentfin"

RENAMES = {"S No.": "id", "Title": "headline", "Decisions": "decisions", "Words": "words"}
LABELS = {"positive", "negative", "neutral"}


def load_config(path: Path = CONFIG_FILE) -> dict:
    """Return the [sentfin] section of news_sources.toml."""
    with open(path, "rb") as f:
        return tomllib.load(f)["sentfin"]


def check_download(config: dict, cache_dir: Path = CACHE_DIR) -> Path:
    """Return the path of the hand-downloaded CSV after checking its sha256.

    Raise FileNotFoundError, saying where to download it from, if it's missing.
    Raise ValueError if its sha256 doesn't match config["sha256"].
    """
    csv_path = cache_dir / config["file"]
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Missing {csv_path}. Download SEntFiN from {config['record']} "
            f"and unzip it into {cache_dir}"
        )
    actual = sha256_of(csv_path)
    if actual != config["sha256"]:
        raise ValueError(
            f"Checksum mismatch for {csv_path}: expected {config['sha256']}, got {actual}"
        )
    return csv_path


def build_snapshot(csv_path: Path, folder: Path, config: dict, download_date: date) -> Path:
    """Save the CSV as folder/sentfin.parquet with a manifest; return the Parquet path.

    Renames columns with RENAMES and keeps `decisions` as the original JSON text.
    Raise ValueError, naming the ids, if any `decisions` isn't valid JSON.
    Raise FileExistsError if the snapshot already exists.
    start_date and end_date stay blank in the manifest: the data is undated.
    """
    parquet_path = folder / SNAPSHOT_FILE
    if parquet_path.exists():
        raise FileExistsError(f"Snapshot already exists: {parquet_path}")

    df = pd.read_csv(csv_path).rename(columns=RENAMES)

    bad_ids = []
    for row_id, text in zip(df["id"], df["decisions"]):
        try:
            parsed = json.loads(text)
        except (TypeError, json.JSONDecodeError):
            bad_ids.append(row_id)
            continue
        if not isinstance(parsed, dict):
            bad_ids.append(row_id)

    if bad_ids:
        raise ValueError(f"Invalid decisions JSON for id(s): {bad_ids}")

    folder.mkdir(parents=True, exist_ok=True)
    df.to_parquet(parquet_path, index=False)

    row = manifest_row(
        parquet_path,
        source=SOURCE,
        url_or_api=config["record"],
        download_date=download_date,
        rows=len(df),
        start_date=None,
        end_date=None,
        notes=f"from {config['file']}, sha256 {config['sha256']}; version {config['version']}",
    )
    write_manifest(folder, [row])
    return parquet_path


def latest_snapshot(snapshot_root: Path = SNAPSHOT_ROOT) -> Path:
    """Return the Parquet file in the newest dated folder; FileNotFoundError if none."""
    snapshots = sorted(snapshot_root.glob(f"*/{SNAPSHOT_FILE}"))
    if not snapshots:
        raise FileNotFoundError(f"No SEntFiN snapshot found in {snapshot_root}")
    return snapshots[-1]


def load_annotations(snapshot_root: Path = SNAPSHOT_ROOT) -> pd.DataFrame:
    """One row per (headline, entity): columns id, headline, entity, label.

    Raise ValueError if any label isn't in LABELS.
    """
    raw = pd.read_parquet(latest_snapshot(snapshot_root))
    rows = [
        {"id": row_id, "headline": headline, "entity": entity, "label": label}
        for row_id, headline, text in zip(raw["id"], raw["headline"], raw["decisions"])
        for entity, label in json.loads(text).items()
    ]
    df = pd.DataFrame(rows, columns=["id", "headline", "entity", "label"])
    unexpected = set(df["label"]) - LABELS
    if unexpected:
        raise ValueError(f"Unexpected sentiment label(s): {sorted(unexpected)}")
    return df


def load_headlines(snapshot_root: Path = SNAPSHOT_ROOT) -> pd.DataFrame:
    """One row per headline whose entities all share one label.

    Columns: id, headline, label, entities (a list of the entity names).
    Drops headlines whose entities disagree. For repeated titles, keeps the
    first copy if all copies have the same label, and drops them all if not.
    Sorted by id, with a plain 0 to n-1 index.
    """
    annotations = load_annotations(snapshot_root)
    per_headline = annotations.groupby("id").agg(
        headline=("headline", "first"),
        n_labels=("label", "nunique"),
        label=("label", "first"),
        entities=("entity", list),
    )
    agreed = per_headline[per_headline["n_labels"] == 1].reset_index()
    title_label_counts = agreed.groupby("headline")["label"].transform("nunique")
    clean = (
        agreed[title_label_counts == 1]
        .sort_values("id")
        .drop_duplicates(subset="headline", keep="first")
    )
    return clean[["id", "headline", "label", "entities"]].reset_index(drop=True)


def main() -> None:
    config = load_config()
    csv_path = check_download(config)
    folder = SNAPSHOT_ROOT / date.today().isoformat()
    parquet_path = build_snapshot(csv_path, folder, config, date.today())
    annotations = load_annotations()
    headlines = load_headlines()
    print(f"Wrote {parquet_path}")
    print(f"{annotations['id'].nunique()} headlines, {len(annotations)} entity labels")
    print(f"{len(headlines)} headlines with one agreed label")
    print(headlines["label"].value_counts())


if __name__ == "__main__":
    main()