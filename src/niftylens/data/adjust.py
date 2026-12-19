"""Adjust raw NSE prices for splits, bonuses and dividends (total-return prices).

Backward adjustment: the latest prices stay as traded, earlier prices are scaled.
For an action with ex-date e, every day before e is multiplied by:
  split / bonus : 1 / share_ratio               (volume is multiplied by share_ratio)
  dividend      : 1 - dividend / close_before_e (reinvests the dividend)
So a buy-and-hold return computed from adjusted closes includes dividends,
matching the Nifty 50 Total Return Index.

  demerger      : the text gives no ratio, so the factor is ESTIMATED as
                  ex-date open / previous close (the drop is taken to be the
                  value of the shares handed out), or ex-date close / previous
                  close if the drop by the close is bigger. Logged as
                  estimated; replace with the company's official cost-split
                  ratio if precision matters.

Not adjusted (logged as "other"), a known limitation for the report:
  rights issues (e.g. IDEA, March 2019: new shares sold at a discount pull the
  price down without a real loss), buybacks, and dividends with no amount.
Large unexplained price jumps are reported by find_jumps() so they can be checked.

Output: data/processed/nse_bhavcopy_adjusted/<SYMBOL>.parquet + manifest.csv,
in the same layout as the raw snapshot, so NseBhavcopySource(folder=...) reads it.
"""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from niftylens.data.clock import today_ist

REPO_ROOT = Path(__file__).resolve().parents[3]
PROCESSED_DIR = REPO_ROOT / "data" / "processed" / "nse_bhavcopy_adjusted"
PRICE_COLUMNS = ["open", "high", "low", "close"]
COLUMNS = ["date", "symbol", "open", "high", "low", "close", "volume"]
JUMP_THRESHOLD = 0.35  # |log return| above this (~30% day) gets flagged


def adjustment_factors(
    prices: pd.DataFrame, actions: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-day price and volume factors for one symbol, plus a log of applied actions.

    prices: one symbol, columns date + close, sorted by date.
    actions: that symbol's rows from the corporate-actions snapshot.
    Returns (factors DataFrame with date, price_factor, volume_factor; log DataFrame).
    """
    dates = prices["date"].to_numpy()
    closes = prices["close"].to_numpy(dtype=float)
    opens = prices["open"].to_numpy(dtype=float)
    price_factor = np.ones(len(prices))
    volume_factor = np.ones(len(prices))
    log = []

    for act in actions.sort_values("ex_date").itertuples():
        before = dates < np.datetime64(act.ex_date)
        if not before.any() or act.ex_date > prices["date"].max():
            continue  # action outside the price history: no day on both sides
        if act.action in ("split", "bonus", "split+bonus"):
            ratio = float(act.share_ratio)
            price_factor[before] /= ratio
            volume_factor[before] *= ratio
            factor = 1 / ratio
        elif act.action == "dividend":
            prev_close = closes[before][-1]
            div = float(act.dividend)
            if not 0 < div < prev_close:
                log.append(
                    {
                        "ex_date": act.ex_date,
                        "action": "dividend",
                        "factor": np.nan,
                        "note": f"skipped: dividend {div} vs close {prev_close}",
                    }
                )
                continue
            factor = 1 - div / prev_close
            price_factor[before] *= factor
        elif act.action == "demerger":
            after = np.flatnonzero(~before)
            prev_close = closes[before][-1]
            ex_open, ex_close = opens[after[0]], closes[after[0]]
            # Use the bigger drop, at the open or by the close: NSE's opening
            # price can understate it (ADANIENT 2015 opened -10%, closed -81%).
            candidates = [
                (price / prev_close, f"ex-date {name} / previous close")
                for name, price in (("open", ex_open), ("close", ex_close))
                if 0 < price < prev_close
            ]
            if candidates:
                factor, how = min(candidates)
            else:
                log.append(
                    {
                        "ex_date": act.ex_date,
                        "action": "demerger",
                        "factor": np.nan,
                        "note": f"skipped: no drop from previous close {prev_close}",
                    }
                )
                continue
            price_factor[before] *= factor
            log.append(
                {
                    "ex_date": act.ex_date,
                    "action": "demerger",
                    "factor": factor,
                    "note": f"estimated: {how}",
                }
            )
            continue
        else:
            log.append(
                {
                    "ex_date": act.ex_date,
                    "action": act.action,
                    "factor": np.nan,
                    "note": f"not adjusted: {act.purpose}",
                }
            )
            continue
        log.append(
            {"ex_date": act.ex_date, "action": act.action, "factor": factor, "note": ""}
        )

    factors = pd.DataFrame(
        {
            "date": prices["date"].to_numpy(),
            "price_factor": price_factor,
            "volume_factor": volume_factor,
        }
    )
    return factors, pd.DataFrame(log, columns=["ex_date", "action", "factor", "note"])


def adjust_symbol(
    prices: pd.DataFrame, actions: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Adjusted prices (same columns) and the action log for one symbol."""
    prices = prices.sort_values("date").reset_index(drop=True)
    factors, log = adjustment_factors(prices, actions)
    out = prices.copy()
    for col in PRICE_COLUMNS:
        out[col] = (
            prices[col].to_numpy(dtype=float) * factors["price_factor"].to_numpy()
        )
    out["volume"] = (
        prices["volume"].to_numpy(dtype=float) * factors["volume_factor"].to_numpy()
    ).round()
    out["volume"] = out["volume"].astype("int64")
    return out[COLUMNS], log


def find_jumps(
    adjusted: pd.DataFrame, threshold: float = JUMP_THRESHOLD
) -> pd.DataFrame:
    """Days whose adjusted close moved more than `threshold` in log terms.

    After adjustment, a jump like this is usually a missing split/bonus/demerger,
    occasionally a real crash (e.g. YESBANK in March 2020). Check each by hand.
    """
    a = adjusted.sort_values("date")
    log_ret = np.log(a["close"]).diff()
    jumps = a.loc[log_ret.abs() > threshold, ["date", "symbol", "close"]].copy()
    jumps["log_return"] = log_ret[log_ret.abs() > threshold]
    return jumps.reset_index(drop=True)


def adjust_snapshot(
    raw_folder: Path, actions: pd.DataFrame, out_dir: Path = PROCESSED_DIR
) -> pd.DataFrame:
    """Adjust every stock in a raw snapshot folder; write processed files.

    Returns the table of flagged jumps across all stocks.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows, logs, jumps = [], [], []
    for path in sorted(Path(raw_folder).glob("*.parquet")):
        prices = pd.read_parquet(path)
        symbol = path.stem
        adjusted, log = adjust_symbol(prices, actions[actions["symbol"] == symbol])
        out_path = out_dir / path.name
        adjusted.to_parquet(out_path, index=False)
        log.insert(0, "symbol", symbol)
        logs.append(log)
        jumps.append(find_jumps(adjusted))
        manifest_rows.append(
            {
                "file": out_path.name,
                "source": "nse_bhavcopy+nse_corp_actions",
                "url_or_api": f"adjusted from {Path(raw_folder).name}",
                "download_date": today_ist().isoformat(),
                "rows": len(adjusted),
                "start_date": adjusted["date"].min().date() if len(adjusted) else pd.NA,
                "end_date": adjusted["date"].max().date() if len(adjusted) else pd.NA,
                "sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(),
                "notes": "",
            }
        )
    pd.DataFrame(manifest_rows).to_csv(out_dir / "manifest.csv", index=False)
    pd.concat(logs, ignore_index=True).to_csv(
        out_dir / "adjustment_log.csv", index=False
    )
    all_jumps = pd.concat(jumps, ignore_index=True) if jumps else pd.DataFrame()
    all_jumps.to_csv(out_dir / "jumps_to_check.csv", index=False)
    print(
        f"Adjusted {len(manifest_rows)} stocks into {out_dir}; {len(all_jumps)} jumps to check"
    )
    return all_jumps
