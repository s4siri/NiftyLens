"""Backtest engine: turns a strategy's 0/1 signals into an equity curve and trades.

STUB. The contract below is agreed and stable; the logic is not written yet.
Build against these columns: `metrics` and the app's backtest page are the
only two consumers, so a change here has to be agreed by both of us.

How it runs (docs/engine_session_prep.md, section 1):
  - a signal uses data up to day t's close and is acted on at day t+1's open
  - long only, whole shares, costs from backtest/costs.py
  - money is split into N fixed slices of capital / N, N = 50; a slice is
    not resized when another stock enters or leaves
  - cash earns the daily T-bill rate
  - a stock whose price series ends for good is sold at its last available
    close with normal sell costs, and that slice's money stays in cash
"""

from dataclasses import dataclass

import pandas as pd

EQUITY_COLUMNS = ["date", "cash", "holdings_value", "dead_cash", "equity", "n_positions"]
TRADE_COLUMNS = ["date", "symbol", "side", "shares", "price", "value", "cost", "reason"]

SIDES = ["buy", "sell"]
REASONS = ["signal", "delisted"]


@dataclass(frozen=True, eq=False)
class BacktestConfig:
    """One run's settings.

    starting_capital: rupees at the start, split into n_slices.
    n_slices: N in capital / N. The universe size, not the number held.
    cost_multiplier: passed to backtest/costs.py; 0 switches costs off.
    risk_free: daily rates indexed by date, from data/benchmark.py.
        An empty Series means cash earns nothing (the hand-checked cases).
    """

    starting_capital: float
    n_slices: int
    cost_multiplier: float = 1.0
    risk_free: pd.Series | None = None


@dataclass(frozen=True, eq=False)
class BacktestResult:
    """equity: one row per trading day. trades: one row per trade."""

    equity: pd.DataFrame
    trades: pd.DataFrame


def empty_equity() -> pd.DataFrame:
    """An empty equity table with the agreed columns. For building against."""
    return pd.DataFrame(columns=EQUITY_COLUMNS)


def empty_trades() -> pd.DataFrame:
    """An empty trades table with the agreed columns. For building against."""
    return pd.DataFrame(columns=TRADE_COLUMNS)


def check_universe_dates(
    prices: pd.DataFrame, symbols: list[str], may_end_early: list[str]
) -> pd.DataFrame:
    """Check every symbol's price series starts and ends when it should.

    Returns one row per symbol: symbol, first_date, last_date.

    Raises ValueError, naming the symbols, if either guard fails:
      - a symbol does not trade on the first trading day in `prices`. These
        companies were in the index that day, so a late start is a missed
        rename in symbol_changes.csv, not a market fact.
      - a symbol's series ends before the last trading day and the symbol is
        not in `may_end_early`. Watch VEDL: symbol_changes.csv marks its old
        symbol as unconfirmed.
    """
    raise NotImplementedError


def run_backtest(
    prices: pd.DataFrame, signals: pd.DataFrame, config: BacktestConfig
) -> BacktestResult:
    """Run one strategy over one price panel.

    prices: date, symbol, open, high, low, close, volume. Adjusted prices,
        one row per (date, symbol), already cut to the universe.
    signals: date, symbol, signal (0 or 1), from Strategy.signals().

    Each trading day, in this order: sell what turned off at today's open,
    buy what turned on at today's open, accrue the day's risk-free rate on
    cash, then value the holdings at today's close and append an equity row.
    Selling before buying matters: the cash from a sale pays for a buy.
    """
    raise NotImplementedError
