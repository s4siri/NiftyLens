"""IN-FINews: 3,348 Moneycontrol articles from Feb to Aug 2025 (Zenodo, CC BY 4.0).

download() fetches the original CSV into data/cache/infinews/, keeping it only
if its checksum matches. build_snapshot() turns it into
data/snapshots/infinews/<download date>/infinews.parquet plus manifest.csv.
InfinewsSource.load() reads the newest snapshot.

Build a snapshot with:  uv run python -m niftylens.data.infinews
"""

import tomllib
import urllib.request
from datetime import date
from pathlib import Path

import pandas as pd

from niftylens.data.manifest import manifest_row, sha256_of, write_manifest
from niftylens.data.news import REQUIRED_COLUMNS, NewsSource

REPO = Path(__file__).resolve().parents[3]
CONFIG_FILE = REPO / "configs" / "news_sources.toml"
CACHE_DIR = REPO / "data" / "cache" / "infinews"
SNAPSHOT_ROOT = REPO / "data" / "snapshots" / "infinews"
SNAPSHOT_FILE = "infinews.parquet"
SOURCE = "infinews"

# The original columns we rename; the rest are just lowercased.
RENAMES = {"Title": "headline", "Date": "date", "URL": "url"}
EXTRA_COLUMNS = ["publisher", "url", "description", "keywords", "author"]


def load_config(path: Path = CONFIG_FILE) -> dict:
    """Return the [infinews] section of news_sources.toml."""
    with open(path, "rb") as f:
        return tomllib.load(f)["infinews"]


def download(config: dict, cache_dir: Path = CACHE_DIR) -> Path:
    """Return the cached original CSV, downloading it if needed.

    A download is kept only if its sha256 matches; otherwise ValueError.
    """
    path = cache_dir / config["file"]
    if path.exists():
        actual = sha256_of(path)
        if actual != config["sha256"]:
            raise ValueError(
                f"Cached {path} has sha256 {actual}, expected {config['sha256']}. "
                "Delete it and run again to download a fresh copy."
            )
        return path

    cache_dir.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    with urllib.request.urlopen(config["url"], timeout=120) as response:
        part.write_bytes(response.read())
    actual = sha256_of(part)
    if actual != config["sha256"]:
        part.unlink()
        raise ValueError(
            f"Downloaded {config['file']} has sha256 {actual}, expected {config['sha256']}. "
            "The published file has changed or the download is broken; nothing was kept."
        )
    part.replace(path)
    return path


def build_snapshot(csv_path: Path, folder: Path, config: dict, download_date: date) -> Path:
    """Save the CSV as folder/infinews.parquet with a manifest; return the Parquet path.

    Renames columns with RENAMES, lowercases the rest, and turns date into a
    datetime64 column. Values are otherwise kept exactly as published.
    Raise FileExistsError if the snapshot already exists: snapshots are never
    edited, so a new download goes in a new dated folder.
    """
    parquet_path = folder / SNAPSHOT_FILE
    if parquet_path.exists():
        raise FileExistsError(f"{parquet_path} already exists; snapshots are never edited")

    df = pd.read_csv(csv_path)
    df = df.rename(columns=RENAMES)
    df.columns = [column.lower() for column in df.columns]
    df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d")

    folder.mkdir(parents=True, exist_ok=True)
    df.to_parquet(parquet_path, index=False)

    row = manifest_row(
        parquet_path,
        source=SOURCE,
        url_or_api=config["record"],
        download_date=download_date,
        rows=len(df),
        start_date=df["date"].min().date(),
        end_date=df["date"].max().date(),
        notes=f"from {config['file']}, sha256 {config['sha256']}",
    )
    write_manifest(folder, [row])
    return parquet_path


def category_from_url(urls: pd.Series) -> pd.Series:
    """Return the folder each story sits in, or NA if it sits at the top of the site.

    .../news/business/markets/story.html -> "markets"
    .../news/business/story.html -> "business"
    .../banking/story.html -> "banking"
    """
    return urls.str.extract(r"^https?://[^/]+/(?:[^/]+/)*?([^/]+)/[^/]+$", expand=False)

class InfinewsSource(NewsSource):
    """Loads IN-FINews headlines from the newest snapshot."""

    def __init__(self, snapshot_root: Path = SNAPSHOT_ROOT, publisher: str = "Moneycontrol"):
        self.snapshot_root = snapshot_root
        self.publisher = publisher

    def latest_snapshot(self) -> Path:
        """Return the Parquet file in the newest dated folder.

        Raise FileNotFoundError if there is no snapshot yet.
        """
        if not self.snapshot_root.is_dir():
            raise FileNotFoundError(f"No IN-FINews snapshots in {self.snapshot_root}")
        folders = sorted(p for p in self.snapshot_root.iterdir() if p.is_dir())
        if not folders:
            raise FileNotFoundError(f"No IN-FINews snapshots in {self.snapshot_root}")
        return folders[-1] / SNAPSHOT_FILE

    def load(self, start: date, end: date) -> pd.DataFrame:
        """Return REQUIRED_COLUMNS then EXTRA_COLUMNS for dates start..end, both included.

        Sorted by date, with a plain 0 to n-1 index.
        """
        df = pd.read_parquet(self.latest_snapshot())
        in_range = df["date"].between(pd.Timestamp(start), pd.Timestamp(end))
        df = df[in_range].copy()
        df["source"] = SOURCE
        df["publisher"] = self.publisher
        df["category"] = category_from_url(df["url"])
        df = df[REQUIRED_COLUMNS + EXTRA_COLUMNS]
        return df.sort_values("date", kind="stable", ignore_index=True)


def main() -> None:
    config = load_config()
    csv_path = download(config)
    folder = SNAPSHOT_ROOT / date.today().isoformat()
    parquet_path = build_snapshot(csv_path, folder, config, date.today())
    print(f"Wrote {parquet_path}")


if __name__ == "__main__":
    main()
