"""Times of India headlines: 3.65 million dated headlines, 2001 to March 2022 (CC0).

Harvard Dataverse serves the CSV, downloaded by hand into data/cache/toi/
(see configs/news_sources.toml). check_download() only verifies it.
build_snapshot() saves data/snapshots/toi/<date>/toi.parquet plus manifest.csv.
TOISource.load() reads the newest snapshot.

Every category is kept. Note: in 2017, "business.international-business"
has about 29,000 extra headlines (March to October), so per-year business
counts jump that year; filter by category before comparing years.

Build a snapshot with:  uv run python -m niftylens.data.toi
"""

import tomllib
from datetime import date
from pathlib import Path

import pandas as pd

from niftylens.data.manifest import manifest_row, sha256_of, write_manifest
from niftylens.data.news import REQUIRED_COLUMNS, NewsSource

REPO = Path(__file__).resolve().parents[3]
CONFIG_FILE = REPO / "configs" / "news_sources.toml"
CACHE_DIR = REPO / "data" / "cache" / "toi"
SNAPSHOT_ROOT = REPO / "data" / "snapshots" / "toi"
SNAPSHOT_FILE = "toi.parquet"
SOURCE = "toi"

RENAMES = {"publish_date": "date", "headline_text": "headline", "headline_category": "category"}
EXTRA_COLUMNS = ["publisher"]


def load_config(path: Path = CONFIG_FILE) -> dict:
    """Return the [toi] section of news_sources.toml."""
    with open(path, "rb") as f:
        return tomllib.load(f)["toi"]


def check_download(config: dict, cache_dir: Path = CACHE_DIR) -> Path:
    """Return the hand-downloaded CSV's path after checking its sha256.

    FileNotFoundError (saying where to get it) if missing; ValueError on a wrong sha256.
    """
    csv_path = cache_dir / config["file"]
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Missing {csv_path}. Download the Times of India CSV from Harvard Dataverse "
            f"({config['record']}) into {cache_dir}"
        )
    actual = sha256_of(csv_path)
    if actual != config["sha256"]:
        raise ValueError(
            f"Checksum mismatch for {csv_path}: expected {config['sha256']}, got {actual}"
        )
    return csv_path


def build_snapshot(csv_path: Path, folder: Path, config: dict, download_date: date) -> Path:
    """Save the CSV as folder/toi.parquet with a manifest; return the Parquet path.

    Renames columns with RENAMES and turns date (written like 20150327) into
    a datetime64 column. FileExistsError if the snapshot already exists.
    The manifest's start_date and end_date are the first and last dates.
    """
    parquet_path = folder / SNAPSHOT_FILE
    if parquet_path.exists():
        raise FileExistsError(f"Snapshot already exists: {parquet_path}")

    df = pd.read_csv(csv_path, dtype=str).rename(columns=RENAMES)
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d")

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
        notes=f"from {config['file']}, sha256 {config['sha256']}; version {config['version']}",
    )
    write_manifest(folder, [row])
    return parquet_path


def latest_snapshot(snapshot_root: Path = SNAPSHOT_ROOT) -> Path:
    """Return the Parquet file in the newest dated folder; FileNotFoundError if none."""
    snapshots = sorted(snapshot_root.glob(f"*/{SNAPSHOT_FILE}"))
    if not snapshots:
        raise FileNotFoundError(f"No TOI snapshot found in {snapshot_root}")
    return snapshots[-1]


class TOISource(NewsSource):
    """Loads Times of India headlines from the newest snapshot."""

    def __init__(self, snapshot_root: Path = SNAPSHOT_ROOT, publisher: str = "The Times of India"):
        self.snapshot_root = snapshot_root
        self.publisher = publisher

    def load(self, start: date, end: date) -> pd.DataFrame:
        """Return REQUIRED_COLUMNS then EXTRA_COLUMNS for dates start..end, both included.

        Sorted by date (rows on the same date keep their file order), plain index.
        """
        df = pd.read_parquet(latest_snapshot(self.snapshot_root))
        mask = (df["date"] >= pd.Timestamp(start)) & (df["date"] <= pd.Timestamp(end))
        filtered = df.loc[mask].copy()
        filtered["source"] = SOURCE
        filtered["publisher"] = self.publisher
        return filtered[REQUIRED_COLUMNS + EXTRA_COLUMNS].sort_values(
            "date", kind="stable", ignore_index=True
        )


def main() -> None:
    config = load_config()
    csv_path = check_download(config)
    folder = SNAPSHOT_ROOT / date.today().isoformat()
    parquet_path = build_snapshot(csv_path, folder, config, date.today())
    print(f"Wrote {parquet_path}")


if __name__ == "__main__":
    main()