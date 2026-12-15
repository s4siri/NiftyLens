"""Benchmark (Nifty 50 Total Return Index) and risk-free rate (RBI 91-day T-bill).

TRI: download_tri() fetches it from niftyindices.com through jugaad-data's
  index_tri_raw() and saves
  data/snapshots/niftyindices/<today>/NIFTY50_TRI.parquet  (date, close) + manifest.
  If the site blocks scripts, export the TRI as CSV from niftyindices.com
  (Reports > Historical Data > Total Return Index) and use import_tri_csv().
Risk-free: RBI has no simple API, so download the 91-day T-bill cut-off yields as a
  CSV from RBI's DBIE site and pass it to import_rbi_tbill_csv(). That saves
  data/snapshots/rbi/<today>/tbill_91d.parquet  (date, yield as a fraction).
  If no RBI snapshot exists, daily_risk_free() falls back to the fixed rate in
  configs/benchmark.toml (the plan's stated backup).
"""

import hashlib
import tomllib
from datetime import date
from pathlib import Path

import pandas as pd

from niftylens.data.clock import today_ist

REPO_ROOT = Path(__file__).resolve().parents[3]
SNAPSHOTS = REPO_ROOT / "data" / "snapshots"
CONFIG = REPO_ROOT / "configs" / "benchmark.toml"
TRI_API = "jugaad_data.nse.index_tri_raw (niftyindices.com getTotalReturnIndexString)"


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
    keys = list(records[0].keys())
    date_key = next((k for k in keys if "date" in k.lower()), None)
    value_key = next(
        (k for k in keys if "return" in k.lower() or "tri" in k.lower()), None
    )
    if date_key is None or value_key is None:
        raise ValueError(f"can't find the date and TRI fields among {keys}")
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


def _fetch_tri_records(index_name: str, start: date, end: date) -> list[dict]:
    """Raw TRI records from niftyindices.com, via jugaad-data (it splits the dates)."""
    from jugaad_data.nse import index_tri_raw

    return index_tri_raw(index_name, index_name, start, end)


def download_tri(start: date, end: date, index_name: str | None = None) -> Path:
    """Fetch the Total Return Index from niftyindices.com and save one snapshot."""
    index_name = index_name or _read_config()["benchmark"]["index_name"]
    df = parse_tri_records(_fetch_tri_records(index_name, start, end))
    if df.empty:
        raise ValueError(f"niftyindices returned no TRI rows for {index_name}")
    print(df.groupby(df["date"].dt.year).size().to_string())
    filename = index_name.replace(" ", "") + "_TRI.parquet"
    return _write_snapshot(df, "niftyindices", filename, TRI_API)


def import_tri_csv(path: Path, index_name: str | None = None) -> Path:
    """Snapshot a TRI CSV exported by hand from niftyindices.com."""
    index_name = index_name or _read_config()["benchmark"]["index_name"]
    raw = pd.read_csv(path)
    raw.columns = [str(c).strip() for c in raw.columns]
    df = parse_tri_records(raw.to_dict("records"))
    filename = index_name.replace(" ", "") + "_TRI.parquet"
    return _write_snapshot(
        df, "niftyindices", filename, f"niftyindices.com CSV export: {Path(path).name}"
    )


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
