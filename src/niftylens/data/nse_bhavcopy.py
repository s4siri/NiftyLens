import hashlib
import time
from datetime import date
from pathlib import Path

import pandas as pd
from jugaad_data.nse import stock_df

SOURCE = "nse_bhavcopy"
SNAPSHOT_ROOT = Path("data/snapshots") / SOURCE


def fetch(symbol: str, start: date, end: date) -> pd.DataFrame:
    """Download raw daily prices for one symbol from NSE."""

    df = stock_df(symbol=symbol, from_date=start, to_date=end, series="EQ" )
    return df


def clean(raw: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Turn jugaad-data's table into our standard price columns."""

    df = raw.rename(columns={"DATE":"date", "SYMBOL":"symbol", "OPEN":"open", "HIGH":"high", "LOW":"low", "CLOSE":"close", "VOLUME":"volume"})
    df = df[["date","symbol","open","high","low","close","volume"]].copy()
    df["date"] = (pd.to_datetime(df["date"]) + pd.Timedelta(hours = 5, minutes = 30)).dt.normalize()
    df["symbol"] = symbol


    df = df.sort_values(by="date")
    df = df.reset_index(drop=True)

    return df



def save_snapshot(df: pd.DataFrame, symbol: str, folder: Path) -> Path:
    """Save one symbol's prices as Parquet. Never overwrite."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{symbol}.parquet"
    if path.is_file():
        raise FileExistsError(f"The file '{path}' already exists.")


    df.to_parquet(path,index=False)
    return path


def manifest_row(path: Path, df: pd.DataFrame, notes: str = "") -> dict:
    """One manifest row describing a saved file."""
    D = {}
    D["file"] = path.name
    D["source"] = SOURCE
    D["url_or_api"] = "jugaad_data.nse.stock_df"
    D["download_date"] = date.today()
    D["rows"] = len(df)
    D["start_date"] = df["date"].min()
    D["end_date"] = df["date"].max()
    D["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    D["notes"] = notes
    return D


    # file, source, url_or_api, download_date, rows, start_date, end_date, sha256, notes


def download(symbols: list[str], start: date, end: date) -> None:
    """Fetch, clean and save each symbol, then write manifest.csv."""
    folder = SNAPSHOT_ROOT / date.today().isoformat()
    folder.mkdir(parents=True, exist_ok=True)
    rows = []

    for symbol in symbols:
        path = folder / f"{symbol}.parquet"
        if path.exists():
            rows.append(manifest_row(path, pd.read_parquet(path)))
            continue
        try: 
            df = fetch(symbol, start, end)
            df = clean(df, symbol)
            rows.append(manifest_row(save_snapshot(df, symbol, folder), df))
        except Exception as e:    # noqa: BLE001 - one failing stock must not stop the batch
            print(f"FAILED {symbol}: {e}")
        time.sleep(3)  # be polite to NSE
    pd.DataFrame(rows).to_csv(folder / "manifest.csv", index=False)