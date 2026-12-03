"""Build Nifty 50 membership periods from the change log."""

from pathlib import Path

import pandas as pd

CONFIGS = Path(__file__).resolve().parents[3] / "configs" #to find your CSV files regardless of which folder you run the command from.
START_FILE = "nifty50_start.csv"
CHANGES_FILE = "nifty50_changes.csv"
RENAMES_FILE = "symbol_changes.csv"
OUTPUT_FILE = "nifty50_membership.csv"
COLUMNS = ["symbol", "company", "entry_date", "exit_date"]


def read_start(path: Path) -> pd.DataFrame:
    """Return the start list: columns symbol, company, source_url, all as text."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def read_changes(path: Path) -> pd.DataFrame:
    """Return the change log with effective_date as real dates, oldest first."""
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
    """Walk forward through the changes; return one row per membership period."""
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
