import hashlib
import time
from datetime import date, datetime
from pathlib import Path

import pandas as pd
from jugaad_data.nse import bhavcopy_save

from niftylens.data.base import DataSource

SOURCE = "nse_bhavcopy"
REPO_ROOT = Path(__file__).resolve().parents[3]
SNAPSHOT_ROOT = REPO_ROOT / "data" / "snapshots" / SOURCE
CACHE_DIR = REPO_ROOT / "data" / "cache" / "bhavcopy"
SYMBOL_CHANGES = REPO_ROOT / "configs" / "symbol_changes.csv"
PAUSE_SECONDS = 2
COLUMNS = ["date", "symbol", "open", "high", "low", "close", "volume"]

# NSE changed the bhavcopy format in July 2024, so map both to our names.
OLD_FORMAT = {
    "TIMESTAMP": "date",
    "SYMBOL": "symbol",
    "SERIES": "series",
    "OPEN": "open",
    "HIGH": "high",
    "LOW": "low",
    "CLOSE": "close",
    "TOTTRDQTY": "volume",
}
NEW_FORMAT = {
    "TradDt": "date",
    "TckrSymb": "symbol",
    "SctySrs": "series",
    "OpnPric": "open",
    "HghPric": "high",
    "LwPric": "low",
    "ClsPric": "close",
    "TtlTradgVol": "volume",
}


def save_snapshot(df: pd.DataFrame, symbol: str, folder: Path) -> Path:
    """Save one symbol's prices as Parquet. Never overwrite."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{symbol}.parquet"
    if path.is_file():
        raise FileExistsError(f"The file '{path}' already exists.")

    df.to_parquet(path, index=False)
    return path


def manifest_row(path: Path, df: pd.DataFrame, notes: str = "") -> dict:
    """One manifest row describing a saved file."""
    D = {}
    D["file"] = path.name
    D["source"] = SOURCE
    D["url_or_api"] = "jugaad_data.nse.bhavcopy_save"
    D["download_date"] = date.today()
    D["rows"] = len(df)
    D["start_date"] = df["date"].min()
    D["end_date"] = df["date"].max()
    D["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    D["notes"] = notes
    return D


def fetch_day(day: date, cache: Path) -> pd.DataFrame | None:
    """Return one day's raw bhavcopy, downloading it only if it isn't cached.

    Returns None on holidays or failed downloads. Failures aren't cached,
    so a rerun retries them.
    """
    cached = cache / f"{day.isoformat()}.csv"
    if not cached.exists():
        tmp = cache / "tmp"
        tmp.mkdir(parents=True, exist_ok=True)
        try:
            downloaded = Path(bhavcopy_save(day, tmp))
        except Exception:  # noqa: BLE001 - holidays raise too; the per-year check catches real gaps
            return None
        downloaded.rename(cached)
    return pd.read_csv(cached)


def clean_day(raw: pd.DataFrame) -> pd.DataFrame:
    """One day's bhavcopy (old or new format) -> EQ rows in our 7 columns."""
    if "TckrSymb" in raw.columns:
        mapping, date_format = NEW_FORMAT, "%Y-%m-%d"
    else:
        mapping, date_format = OLD_FORMAT, "%d-%b-%Y"
    df = raw.rename(columns=mapping)[list(mapping.values())].copy()
    df["series"] = df["series"].astype(str).str.strip()
    df = df[df["series"] == "EQ"].copy()
    df["symbol"] = df["symbol"].astype(str).str.strip()
    try:
        df["date"] = pd.to_datetime(
            df["date"].astype(str).str.strip(), format=date_format
        )
    except ValueError:
        date_format = "%d-%b-%y"
        df["date"] = pd.to_datetime(
            df["date"].astype(str).str.strip(), format=date_format
        )
    return df[COLUMNS].reset_index(drop=True)


def load_symbol_changes(path: Path = SYMBOL_CHANGES) -> dict[str, str]:
    """Old NSE symbol -> current symbol, e.g. {"SSLT": "VEDL"}."""
    changes = pd.read_csv(path)
    return dict(zip(changes["old_symbol"], changes["new_symbol"]))


def rename_symbols(df: pd.DataFrame, changes: dict[str, str]) -> pd.DataFrame:
    """Replace old symbols with current ones, on every date."""
    df = df.copy()
    df["symbol"] = df["symbol"].replace(changes)
    return df


def newest_folder() -> Path | None:
    """Return the newest dated snapshot folder (YYYY-MM-DD), or None if there is none."""
    max_date = datetime.strptime("0001-01-01", "%Y-%m-%d").date()
    for child in SNAPSHOT_ROOT.iterdir():
        if child.is_dir():
            try:
                temp_date = datetime.strptime(child.name, "%Y-%m-%d").date()
                max_date = max(max_date, temp_date)
            except ValueError:
                continue
    if max_date == datetime.strptime("0001-01-01", "%Y-%m-%d").date():
        print("snapshots empty")
        return None
    folder = SNAPSHOT_ROOT / max_date.isoformat()
    return folder


def download(
    symbols: list[str], start: date, end: date, cache: Path = CACHE_DIR
) -> None:
    """Fetch daily bhavcopies, keep our stocks, save one Parquet per stock + manifest."""
    cache.mkdir(parents=True, exist_ok=True)
    changes = load_symbol_changes()
    wanted = set(symbols)
    frames, no_file = [], []

    for ts in pd.bdate_range(start, end):
        day = ts.date()
        was_cached = (cache / f"{day.isoformat()}.csv").exists()
        raw = fetch_day(day, cache)
        if raw is None:
            no_file.append(day)
            continue
        df = rename_symbols(clean_day(raw), changes)
        frames.append(df[df["symbol"].isin(wanted)])
        if not was_cached:
            print(f"{day} done")
            time.sleep(PAUSE_SECONDS)
        else:
            print(f"{day} already there")

    prices = pd.concat(frames, ignore_index=True)
    folder = SNAPSHOT_ROOT / date.today().isoformat()
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for symbol, df in prices.groupby("symbol"):
        df = df.sort_values("date").reset_index(drop=True)
        if not df["date"].is_unique:
            raise ValueError(f"{symbol} has repeated dates")
        path = folder / f"{symbol}.parquet"
        if not path.exists():
            save_snapshot(df, symbol, folder)
        rows.append(manifest_row(path, df))
    pd.DataFrame(rows).to_csv(folder / "manifest.csv", index=False)

    (folder / "no_file_days.txt").write_text("\n".join(map(str, no_file)))
    print(
        f"Saved {len(rows)} stocks at path {folder}. Weekdays with no file: {len(no_file)}"
    )
    print("Not found at all:", sorted(wanted - set(prices["symbol"])))


class NseBhavcopySource(DataSource):
    """Daily NSE prices read from an nse_bhavcopy snapshot folder.

    Uses the newest snapshot unless a specific folder is given.
    """

    def __init__(self, folder: Path | str | None = None):
        if folder is None:
            self.folder = newest_folder()
            if self.folder is None:
                raise FileNotFoundError("No Snapshots Found")
        else:
            self.folder = Path(folder)

    def load(self, start: date, end: date, *, symbols: list[str]) -> pd.DataFrame:
        """Prices for the given symbols from start to end, both days included,
        sorted by date then symbol. Raises FileNotFoundError for a missing symbol."""

        df_sym = pd.read_csv(self.folder / "manifest.csv")

        dfs = []
        start_ts = pd.Timestamp(start)
        end_ts = pd.Timestamp(end)

        for symbol in symbols:
            matches = df_sym[df_sym["file"] == f"{symbol}.parquet"]
            path = self.folder / f"{symbol}.parquet"
            if not matches.empty and len(matches) == 1:
                temp = pd.read_parquet(path)
                temp = temp[temp["date"].between(start_ts, end_ts)]
                dfs.append(temp)
            else:
                raise FileNotFoundError(
                    f"stock data file {symbol}.parquet does not exist."
                )
        if not dfs:
            return pd.DataFrame(columns=COLUMNS)
        required_df = pd.concat(dfs, ignore_index=True)

        return required_df.sort_values(
            by=["date", "symbol"], ascending=[True, True]
        ).reset_index(drop=True)
