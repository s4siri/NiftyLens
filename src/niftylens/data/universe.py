"""Pick the stocks a backtest may trade, from Nifty 50 membership history.

The universe is the index as it stood on a past date, so stocks that later
left it are still included (no survivorship bias). Membership periods come
from niftylens.data.membership; the start date is in configs/universe.toml.

Print the members on the start date with:  uv run python -m niftylens.data.universe
"""

import tomllib
from datetime import date
from pathlib import Path

import pandas as pd

from niftylens.data.membership import CONFIGS, build_membership

CONFIG_FILE = CONFIGS / "universe.toml"


def load_config(path: Path = CONFIG_FILE) -> dict:
    """Return the settings in configs/universe.toml (start_date is a datetime.date)."""
    with open(path, "rb") as f:
        return tomllib.load(f)


def members_on(membership: pd.DataFrame, day: date) -> list[str]:
    """Return the sorted symbols that were in the index on day.

    A stock is a member if its entry_date is blank or on/before day, and its
    exit_date is blank or after day. On a change day the stock that leaves is
    out and the stock that joins is in.
    """
    day_ts = pd.Timestamp(day)
    mask = (
        (membership["entry_date"].isna() | (membership["entry_date"] <= day_ts))
        & (membership["exit_date"].isna() | (membership["exit_date"] > day_ts))
    )
    return membership.loc[mask, "symbol"].drop_duplicates().sort_values().tolist()


def members_between(membership: pd.DataFrame, start: date, end: date) -> list[str]:
    """Return the sorted symbols that were in the index on any day from start to end.

    Both days are included. A stock with two periods appears once. Raise
    ValueError if start is after end.
    """
    if start > end:
        raise ValueError(f"start ({start}) is after end ({end})")
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    mask = (
        (membership["entry_date"].isna() | (membership["entry_date"] <= end_ts))
        & (membership["exit_date"].isna() | (membership["exit_date"] > start_ts))
    )
    return membership.loc[mask, "symbol"].drop_duplicates().sort_values().tolist()


def main() -> None:
    config = load_config()
    start = config["start_date"]
    members = members_on(build_membership(), start)
    print(f"{len(members)} Nifty 50 members on {start}:")
    print(", ".join(members))


if __name__ == "__main__":
    main()