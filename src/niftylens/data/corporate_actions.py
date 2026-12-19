"""NSE corporate actions: download, parse and snapshot.

Each action's free-text PURPOSE is parsed into one of:
  split    - face value sub-division, share_ratio = old FV / new FV
  bonus    - "Bonus a:b", share_ratio = (a + b) / b
  dividend - rupees per share, summed over all parts of the text
  other    - anything else (rights, demergers, AGMs, buybacks); not adjusted

Two ways to get the raw data:
  1. download(): NSE's corporate-actions API, one request per symbol.
  2. import_csv(): the CSV you can export by hand from
     nseindia.com > Corporate Filings > Corporate Actions (fallback if NSE blocks scripts).
Both write data/snapshots/nse_corp_actions/<today>/corporate_actions.parquet + manifest.csv.
"""

import hashlib
import re
import time
from datetime import date
from pathlib import Path

import pandas as pd

from niftylens.data.clock import today_ist

SOURCE = "nse_corp_actions"
REPO_ROOT = Path(__file__).resolve().parents[3]
SNAPSHOT_ROOT = REPO_ROOT / "data" / "snapshots" / SOURCE
SYMBOL_CHANGES = REPO_ROOT / "configs" / "symbol_changes.csv"
API_URL = "https://www.nseindia.com/api/corporates-corporateActions"
HOME_URL = "https://www.nseindia.com/companies-listing/corporate-filings-actions"
PAUSE_SECONDS = 2
COLUMNS = ["ex_date", "symbol", "action", "share_ratio", "dividend", "purpose"]

# Field names differ between the API (JSON) and the hand-exported CSV.
RAW_RENAMES = {
    "symbol": "symbol",
    "SYMBOL": "symbol",
    "series": "series",
    "SERIES": "series",
    "subject": "purpose",
    "PURPOSE": "purpose",
    "exDate": "ex_date",
    "EX-DATE": "ex_date",
}

# NSE's PURPOSE text is typed by hand, so the patterns allow its common
# abbreviations and typos: "Fv Splt Frm Rs 10 To Re 1", "Per Sh", "Hsare",
# "Dividned", "Int Div", "Rs - 7.65".
_SPLIT = re.compile(
    r"(?:split|splt|sub-?division).*?(?:from|frm)\s*(?:rs|re)?\.?\s*([\d.]+)"
    r".*?to\s*(?:rs|re)?\.?\s*([\d.]+)",
    re.IGNORECASE,
)
_BONUS = re.compile(r"bonus\s*(?:issue\s*)?(\d+)\s*:\s*(\d+)", re.IGNORECASE)
_DIVIDEND_WORD = re.compile(r"\bdiv", re.IGNORECASE)
_DIVIDEND_AMOUNT = re.compile(
    r"(?:rs|re)?\.?\s*-?\s*(\d+(?:\.\d+)?)\s*/?-?\s*per\b", re.IGNORECASE
)
_DEMERGER = re.compile(r"demerger|scheme\s*of\s*ar+ange?ment", re.IGNORECASE)


def parse_purpose(purpose: str) -> tuple[str, float | None, float | None]:
    """Turn NSE's PURPOSE text into (action, share_ratio, dividend_per_share).

    action is one of:
      split / bonus / split+bonus : share_ratio = new shares per old share
      dividend                    : dividend = rupees per share (all parts summed)
      demerger                    : a demerger or scheme of arrangement; no ratio
                                    in the text, so adjust.py estimates it from prices
      other                       : not a price event (AGM, buyback, rights, ...)
    """
    text = " ".join(str(purpose).split())
    ratio, kinds = 1.0, []
    if m := _SPLIT.search(text):
        old_fv, new_fv = float(m.group(1)), float(m.group(2))
        if new_fv > 0 and old_fv > new_fv:
            ratio *= old_fv / new_fv
            kinds.append("split")
    if m := _BONUS.search(text):
        new, held = int(m.group(1)), int(m.group(2))
        if held > 0 and new > 0:
            ratio *= (new + held) / held
            kinds.append("bonus")
    if kinds:
        return "+".join(kinds), ratio, None
    if _DIVIDEND_WORD.search(text):
        amounts = [float(a) for a in _DIVIDEND_AMOUNT.findall(text)]
        if amounts and sum(amounts) > 0:
            return "dividend", None, sum(amounts)
    if _DEMERGER.search(text):
        return "demerger", None, None
    return "other", None, None


def load_symbol_changes(path: Path = SYMBOL_CHANGES) -> dict[str, str]:
    """Old NSE symbol -> current symbol."""
    if not path.exists():
        return {}
    changes = pd.read_csv(path)
    return dict(zip(changes["old_symbol"], changes["new_symbol"]))


def parse_raw(raw: pd.DataFrame, changes: dict[str, str] | None = None) -> pd.DataFrame:
    """Raw API/CSV rows -> one row per action in our columns, EQ series only."""
    df = raw.rename(columns={k: v for k, v in RAW_RENAMES.items() if k in raw.columns})
    missing = {"symbol", "purpose", "ex_date"} - set(df.columns)
    if missing:
        raise ValueError(
            f"corporate actions data is missing columns: {sorted(missing)}"
        )
    if "series" in df.columns:
        df = df[df["series"].astype(str).str.strip().isin(["EQ", ""])]
    df = df.copy()
    df["symbol"] = df["symbol"].astype(str).str.strip().replace(changes or {})
    df["ex_date"] = pd.to_datetime(
        df["ex_date"].astype(str).str.strip(), format="%d-%b-%Y", errors="coerce"
    )
    df = df[df["ex_date"].notna()]
    parsed = df["purpose"].map(parse_purpose)
    df["action"] = parsed.map(lambda p: p[0])
    df["share_ratio"] = pd.array(parsed.map(lambda p: p[1]), dtype="Float64")
    df["dividend"] = pd.array(parsed.map(lambda p: p[2]), dtype="Float64")
    df = df[COLUMNS].drop_duplicates()
    return df.sort_values(["ex_date", "symbol"]).reset_index(drop=True)


def fetch_symbol(session, symbol: str, start: date, end: date) -> pd.DataFrame:
    """One symbol's raw corporate actions from NSE's API."""
    params = {
        "index": "equities",
        "symbol": symbol,
        "from_date": start.strftime("%d-%m-%Y"),
        "to_date": end.strftime("%d-%m-%Y"),
    }
    r = session.get(API_URL, params=params, timeout=30)
    r.raise_for_status()
    return pd.DataFrame(r.json())


def _save(raw: pd.DataFrame, url_or_api: str, notes: str) -> Path:
    folder = SNAPSHOT_ROOT / today_ist().isoformat()
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "corporate_actions.parquet"
    if path.exists():
        raise FileExistsError(f"{path} already exists; snapshots are never overwritten")
    parsed = parse_raw(raw, load_symbol_changes())
    parsed.to_parquet(path, index=False)
    manifest = pd.DataFrame(
        [
            {
                "file": path.name,
                "source": SOURCE,
                "url_or_api": url_or_api,
                "download_date": today_ist().isoformat(),
                "rows": len(parsed),
                "start_date": parsed["ex_date"].min().date() if len(parsed) else pd.NA,
                "end_date": parsed["ex_date"].max().date() if len(parsed) else pd.NA,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "notes": notes,
            }
        ]
    )
    manifest.to_csv(folder / "manifest.csv", index=False)
    print(f"Saved {len(parsed)} actions to {path}")
    print(parsed["action"].value_counts().to_string())
    return path


def download(symbols: list[str], start: date, end: date) -> Path:
    """Download all symbols' actions from NSE and save one snapshot."""
    import requests

    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/120.0 Safari/537.36",
            "Accept": "application/json, text/plain, */*",
            "Referer": HOME_URL,
        }
    )
    session.get(HOME_URL, timeout=30)  # NSE sets the cookies its API needs here
    frames, failed = [], []
    for symbol in symbols:
        try:
            frames.append(fetch_symbol(session, symbol, start, end))
            print(f"{symbol} done")
        except Exception as e:  # noqa: BLE001 - report every failure, keep going
            failed.append(symbol)
            print(f"FAILED {symbol}: {e}")
        time.sleep(PAUSE_SECONDS)
    if not frames:
        raise RuntimeError(
            "No symbol downloaded. NSE may be blocking scripts: use import_csv()."
        )
    notes = f"failed: {' '.join(failed)}" if failed else ""
    return _save(pd.concat(frames, ignore_index=True), API_URL, notes)


def import_csv(paths: list[Path]) -> Path:
    """Snapshot corporate-action CSVs exported by hand from nseindia.com."""
    raw = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    raw.columns = [c.strip() for c in raw.columns]
    return _save(
        raw,
        "nseindia.com corporate actions CSV export",
        f"files: {' '.join(Path(p).name for p in paths)}",
    )


def load_actions(folder: Path | None = None) -> pd.DataFrame:
    """Read the newest (or given) corporate-actions snapshot."""
    if folder is None:
        dated = (
            sorted(p for p in SNAPSHOT_ROOT.iterdir() if p.is_dir())
            if SNAPSHOT_ROOT.exists()
            else []
        )
        if not dated:
            raise FileNotFoundError(f"No corporate-actions snapshot in {SNAPSHOT_ROOT}")
        folder = dated[-1]
    actions = pd.read_parquet(Path(folder) / "corporate_actions.parquet")
    # Re-parse the original text, so parser fixes apply without a new download.
    parsed = actions["purpose"].map(parse_purpose)
    actions["action"] = parsed.map(lambda p: p[0])
    actions["share_ratio"] = pd.array(parsed.map(lambda p: p[1]), dtype="Float64")
    actions["dividend"] = pd.array(parsed.map(lambda p: p[2]), dtype="Float64")
    return actions
