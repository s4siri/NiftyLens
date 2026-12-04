import hashlib
import time
from datetime import date
from pathlib import Path

import pandas as pd
from jugaad_data.nse import bhavcopy_save

SOURCE = "nse_bhavcopy"
SNAPSHOT_ROOT = Path("data/snapshots") / SOURCE
CACHE_DIR = Path("data/cache/bhavcopy")
SYMBOL_CHANGES = Path("configs/symbol_changes.csv")
PAUSE_SECONDS = 1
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
    df["date"] = pd.to_datetime(df["date"].astype(str).str.strip(), format=date_format)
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
            time.sleep(PAUSE_SECONDS)
        print(f"{day} done")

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
    print(f"Saved {len(rows)} stocks. Weekdays with no file: {len(no_file)}")
    print("Not found at all:", sorted(wanted - set(prices["symbol"])))
