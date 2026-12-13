"""Benchmark (Nifty 50 Total Return Index) and risk-free rate (RBI 91-day T-bill).

TRI: download_tri() calls niftyindices.com one calendar year at a time and saves
  data/snapshots/niftyindices/<today>/NIFTY50_TRI.parquet  (date, close) + manifest.
Risk-free: RBI has no simple API, so download the 91-day T-bill cut-off yields as a
  CSV from RBI's DBIE site and pass it to import_rbi_tbill_csv(). That saves
  data/snapshots/rbi/<today>/tbill_91d.parquet  (date, yield as a fraction).
  If no RBI snapshot exists, daily_risk_free() falls back to the fixed rate in
  configs/benchmark.toml (the plan's stated backup).
"""

import hashlib
import json
import time
import tomllib
from datetime import date
from pathlib import Path

import pandas as pd

from niftylens.data.clock import today_ist

REPO_ROOT = Path(__file__).resolve().parents[3]
SNAPSHOTS = REPO_ROOT / "data" / "snapshots"
CONFIG = REPO_ROOT / "configs" / "benchmark.toml"
TRI_URL = "https://www.niftyindices.com/Backpage.aspx/getTotalReturnIndexString"
TRI_REFERER = "https://www.niftyindices.com/reports/historical-data"
PAUSE_SECONDS = 2


def _read_config(path: Path = CONFIG) -> dict:
    with open(path, "rb") as f:
        return tomllib.load(f)


def _write_snapshot(
    df: pd.DataFrame, source: str, filename: str, url_or_api: str, notes: str = ""
) -> Path:
    folder = SNAPSHOTS / source / today_ist().isoformat()
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / filename
    if path.exists():
        raise FileExistsError(f"{path} already exists; snapshots are never overwritten")
    df.to_parquet(path, index=False)
    manifest = folder / "manifest.csv"
    row = pd.DataFrame(
        [
            {
                "file": filename,
                "source": source,
                "url_or_api": url_or_api,
                "download_date": today_ist().isoformat(),
                "rows": len(df),
                "start_date": df["date"].min().date(),
                "end_date": df["date"].max().date(),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "notes": notes,
            }
        ]
    )
    if manifest.exists():
        row = pd.concat([pd.read_csv(manifest), row], ignore_index=True)
    row.to_csv(manifest, index=False)
    print(f"Saved {len(df)} rows to {path}")
    return path


def _newest(source: str, filename: str) -> Path | None:
    root = SNAPSHOTS / source
    if not root.exists():
        return None
    for folder in sorted((p for p in root.iterdir() if p.is_dir()), reverse=True):
        if (folder / filename).exists():
            return folder / filename
    return None


# ---------- Total Return Index ----------


def parse_tri_records(records: list[dict]) -> pd.DataFrame:
    """niftyindices JSON records -> date, close (TRI level), sorted.

    Field names are matched loosely ("Date", "TotalReturnsIndex", ...) because
    the site has renamed them before.
    """
    if not records:
        return pd.DataFrame(columns=["date", "close"])
    keys = records[0].keys()
    date_key = next(k for k in keys if "date" in k.lower())
    value_key = next(k for k in keys if "return" in k.lower() or "tri" in k.lower())
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(
                [r[date_key] for r in records], format="mixed", dayfirst=True
            ).normalize(),
            "close": pd.to_numeric(
                [str(r[value_key]).replace(",", "") for r in records]
            ),
        }
    )
    df = df.drop_duplicates("date").sort_values("date").reset_index(drop=True)
    if not df["date"].is_unique:
        raise ValueError("TRI has repeated dates")
    return df


def download_tri(start: date, end: date, index_name: str | None = None) -> Path:
    """Fetch the Total Return Index year by year and save one snapshot."""
    import requests

    index_name = index_name or _read_config()["benchmark"]["index_name"]
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) Chrome/120.0 Safari/537.36",
            "Content-Type": "application/json; charset=UTF-8",
            "Referer": TRI_REFERER,
        }
    )
    session.get(TRI_REFERER, timeout=30)
    records = []
    for year in range(start.year, end.year + 1):
        s, e = max(start, date(year, 1, 1)), min(end, date(year, 12, 31))
        cinfo = {
            "name": index_name,
            "startDate": s.strftime("%d-%b-%Y"),
            "endDate": e.strftime("%d-%b-%Y"),
            "indexName": index_name,
        }
        r = session.post(
            TRI_URL, data=json.dumps({"cinfo": json.dumps(cinfo)}), timeout=30
        )
        r.raise_for_status()
        chunk = json.loads(r.json()["d"])
        records.extend(chunk)
        print(f"{year}: {len(chunk)} rows")
        time.sleep(PAUSE_SECONDS)
    df = parse_tri_records(records)
    filename = index_name.replace(" ", "") + "_TRI.parquet"
    return _write_snapshot(df, "niftyindices", filename, TRI_URL)


def load_tri(index_name: str = "NIFTY 50") -> pd.DataFrame:
    """Newest TRI snapshot: date, close."""
    path = _newest("niftyindices", index_name.replace(" ", "") + "_TRI.parquet")
    if path is None:
        raise FileNotFoundError("No TRI snapshot: run download_tri() first")
    return pd.read_parquet(path)


# ---------- Risk-free rate ----------


def import_rbi_tbill_csv(
    path: Path, date_col: str, yield_col: str, date_format: str | None = None
) -> Path:
    """Snapshot an RBI 91-day T-bill CSV. Yields in percent (e.g. 6.45) are stored as fractions."""
    raw = pd.read_csv(path)
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(
                raw[date_col], format=date_format or "mixed", dayfirst=True
            ).dt.normalize(),
            "yield": pd.to_numeric(raw[yield_col], errors="coerce") / 100,
        }
    ).dropna()
    df = (
        df.sort_values("date")
        .drop_duplicates("date", keep="last")
        .reset_index(drop=True)
    )
    if not df["yield"].between(0, 0.2).all():
        raise ValueError(
            "yields outside 0-20%: check the column and that values are percentages"
        )
    return _write_snapshot(
        df, "rbi", "tbill_91d.parquet", f"RBI DBIE CSV: {Path(path).name}"
    )


def daily_risk_free(dates: pd.Series | pd.DatetimeIndex) -> pd.Series:
    """Daily risk-free return for each date.

    Uses the latest T-bill yield known on or before each date (no look-ahead);
    falls back to the fixed annual rate in configs/benchmark.toml.
    """
    cfg = _read_config()["risk_free"]
    n = cfg["trading_days_per_year"]
    idx = pd.DatetimeIndex(dates)
    path = _newest("rbi", "tbill_91d.parquet")
    if path is None:
        annual = pd.Series(cfg["fixed_annual_rate"], index=idx)
    else:
        tb = pd.read_parquet(path).set_index("date")["yield"].sort_index()
        annual = tb.reindex(tb.index.union(idx)).ffill().reindex(idx)
        annual = annual.fillna(cfg["fixed_annual_rate"])
    return (1 + annual) ** (1 / n) - 1
