import pandas as pd
from math import sqrt
import tomllib
from pathlib import Path

def daily_returns(equity: pd.DataFrame) -> pd.Series:
    series = equity.set_index("date")["equity"].sort_index()
    return series.pct_change().iloc[1:]

def cagr(equity: pd.DataFrame) -> float:
    equity.set_index("date")
    first = equity.loc[equity["date"].idxmin(), "equity"]
    last = equity.loc[equity["date"].idxmax(), "equity"]
    nday = (equity.loc[equity["date"].idxmax(), "date"] - equity.loc[equity["date"].idxmin(), "date"]).days
    return (last/first) ** (365.25/nday) - 1


def max_drawdown(equity: pd.DataFrame) -> float:
    series = equity.sort_values("date")["equity"]
    return float((series / series.cummax() - 1).min())

def sharpe(equity: pd.DataFrame, risk_free: pd.Series) -> float:
    """ Raises ValueError when excess.std() is zero """

    excess = daily_returns(equity) - risk_free.sort_values("date")
    if excess.std() == 0:
        raise ValueError("excess.std() cannot be zero")
    with Path("configs/benchmark.toml").open("rb") as f:
        data = tomllib.load(f)
    return excess.mean() / excess.std() * sqrt(data["trading_days_per_year"])

