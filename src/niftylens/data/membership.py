"""Build Nifty 50 membership periods from the change log.

Reads three hand-made files in configs/:
  nifty50_start.csv    the 50 members on 1 Jan 2015
  nifty50_changes.csv  each change since then: a stock leaving and/or one joining per row
                       (both blank for a review that changed nothing)
  symbol_changes.csv   renamed stocks: old symbol -> current symbol

Writes configs/nifty50_membership.csv, one row per membership period:
  symbol, company, entry_date, exit_date
A blank entry_date means the stock was already a member on 1 Jan 2015.
A blank exit_date means it is still a member.

Rebuild the file with:  uv run python -m niftylens.data.membership
"""

from pathlib import Path

import pandas as pd

# This file is in src/niftylens/data/, so the repo root is three folders up.
# That finds configs/ whichever folder you run the command from.
CONFIGS = Path(__file__).resolve().parents[3] / "configs"
START_FILE = "nifty50_start.csv"
CHANGES_FILE = "nifty50_changes.csv"
RENAMES_FILE = "symbol_changes.csv"
OUTPUT_FILE = "nifty50_membership.csv"
COLUMNS = ["symbol", "company", "entry_date", "exit_date"]


def read_start(path: Path) -> pd.DataFrame:
    """Return the start list: columns symbol, company, source_url, all as text."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def read_changes(path: Path) -> pd.DataFrame:
    """Return the change log with effective_date as real dates, oldest first.

    Empty cells stay as "" (not NaN), and rows with the same date keep their
    order from the file. Raise ValueError, naming the file's line numbers, if
    any effective_date is blank.
    """
    changes = pd.read_csv(path, dtype=str, keep_default_na=False)
    changes["effective_date"] = pd.to_datetime(changes["effective_date"], format="%Y-%m-%d")
    missing = changes["effective_date"].isna()
    if missing.any():
        bad_lines = [i + 2 for i in changes.index[missing].tolist()]
        raise ValueError(f"Missing effective_date in {path.name} on line(s): {bad_lines}")
    return changes.sort_values("effective_date", kind="stable", ignore_index=True)


def read_renames(path: Path) -> dict[str, str]:
    """Return {old_symbol: new_symbol} from symbol_changes.csv."""
    renames = pd.read_csv(path, dtype=str, keep_default_na=False)
    return dict(zip(renames["old_symbol"], renames["new_symbol"]))


def build_periods(start: pd.DataFrame, changes: pd.DataFrame) -> pd.DataFrame:
    """Walk forward through the changes; return one row per membership period.

    changes must be oldest first, as read_changes returns it. Columns are
    COLUMNS. entry_date is NaT for stocks already in the index on 1 Jan 2015,
    and exit_date is NaT for stocks still in it. Raise ValueError if the start
    list has a symbol twice, or if a stock leaves while not a member or joins
    while already a member.
    """
    open_periods: dict[str, tuple[str, pd.Timestamp]] = {}
    for row in start.itertuples(index=False):
        if row.symbol in open_periods:
            raise ValueError(f"Duplicate symbol {row.symbol!r} in start list")
        open_periods[row.symbol] = (row.company, pd.NaT)

    periods: list[dict] = []
    for row in changes.itertuples(index=False):
        if row.out_symbol:
            if row.out_symbol not in open_periods:
                raise ValueError(
                    f"{row.effective_date.date()}: {row.out_symbol!r} leaves but is not a member"
                )
            company, entry_date = open_periods.pop(row.out_symbol)
            periods.append(
                {
                    "symbol": row.out_symbol,
                    "company": company,
                    "entry_date": entry_date,
                    "exit_date": row.effective_date,
                }
            )

        if row.in_symbol:
            if row.in_symbol in open_periods:
                raise ValueError(
                    f"{row.effective_date.date()}: {row.in_symbol!r} joins but is already a member"
                )
            open_periods[row.in_symbol] = (row.in_company, row.effective_date)

    for symbol, (company, entry_date) in open_periods.items():
        periods.append(
            {
                "symbol": symbol,
                "company": company,
                "entry_date": entry_date,
                "exit_date": pd.NaT,
            }
        )
    return pd.DataFrame(periods, columns=COLUMNS)


def to_current_symbols(periods: pd.DataFrame, renames: dict[str, str]) -> pd.DataFrame:
    """Return a copy of periods with old symbols replaced by current ones."""
    result = periods.copy()
    result["symbol"] = result["symbol"].replace(renames)
    return result


def build_membership(configs: Path = CONFIGS) -> pd.DataFrame:
    """Read the three config files and return the finished membership table."""
    start = read_start(configs / START_FILE)
    changes = read_changes(configs / CHANGES_FILE)
    renames = read_renames(configs / RENAMES_FILE)
    periods = to_current_symbols(build_periods(start, changes), renames)
    return periods.sort_values(["symbol", "entry_date"], na_position="first", ignore_index=True)


def main() -> None:
    membership = build_membership()
    membership.to_csv(CONFIGS / OUTPUT_FILE, index=False, date_format="%Y-%m-%d")
    print(f"Wrote {len(membership)} membership periods to {CONFIGS / OUTPUT_FILE}")


if __name__ == "__main__":
    main()
