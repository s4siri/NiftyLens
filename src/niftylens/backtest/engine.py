"""Backtest engine: turns a strategy's 0/1 signals into an equity curve and trades.

`metrics` and the app's backtest page are the only two consumers of the two
output tables, so a change to their columns has to be agreed by both of us.

How it runs (docs/engine_session_prep.md, section 1):
  - a signal uses data up to day t's close and is acted on at day t+1's open
  - long only, whole shares, costs from backtest/costs.py
  - money is split into N fixed slices of capital / N, N = 50; a slice is
    not resized when another stock enters or leaves
  - cash earns the daily T-bill rate
  - a stock whose price series ends for good is sold at its last available
    close with normal sell costs, and that slice's money stays in cash

Signals are read as targets, not as edges: on day t the engine moves each
stock towards its day t-1 signal. A buy a slice could not afford, or that
had no price that day, is simply retried the next day.
"""

from dataclasses import dataclass

import pandas as pd

from niftylens.backtest.costs import CostRates, trade_cost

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
        None or an empty Series means cash earns nothing (the hand-checked cases).
    dead_cash_earns_interest: whether a retired slice keeps earning the daily
        rate. Still an open decision; it is cash in an account either way, but
        True means "dead" only describes the money not being redeployed.
    """

    starting_capital: float
    n_slices: int
    cost_multiplier: float = 1.0
    risk_free: pd.Series | None = None
    dead_cash_earns_interest: bool = True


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
    prices: pd.DataFrame,
    symbols: list[str],
    may_end_early: list[str],
    allow_late_start: bool = False,
) -> pd.DataFrame:
    """Check every symbol's price series starts and ends when it should.

    Returns one row per symbol: symbol, first_date, last_date.

    Raises ValueError, naming the symbols, if any guard fails:
      - a symbol has no prices at all;
      - a symbol does not trade on the first trading day in `prices`. These
        companies were in the index that day, so a late start is a missed
        rename in symbol_changes.csv, not a market fact;
      - a symbol's series ends before the last trading day and the symbol is
        not in `may_end_early`. Watch VEDL: symbol_changes.csv marks its old
        symbol as unconfirmed.

    allow_late_start=True skips the second guard. Only for universes picked
    after the start date, such as today's list in scripts/survivorship.py,
    where a stock listed later really did start late.
    """
    first_day = prices["date"].min()
    last_day = prices["date"].max()
    span = prices.groupby("symbol")["date"].agg(first_date="min", last_date="max")

    missing = [s for s in symbols if s not in span.index]
    if missing:
        raise ValueError(f"no prices at all for: {sorted(missing)}")

    span = span.loc[list(symbols)].reset_index()

    late = span.loc[span["first_date"] > first_day, "symbol"].tolist()
    if late and not allow_late_start:
        raise ValueError(
            f"these symbols do not trade on {first_day.date()}, the first day: "
            f"{sorted(late)}. They were in the index that day, so this is a "
            f"missed rename in symbol_changes.csv, not a delisting."
        )

    allowed = set(may_end_early)
    early = span.loc[
        (span["last_date"] < last_day) & (~span["symbol"].isin(allowed)), "symbol"
    ].tolist()
    if early:
        raise ValueError(
            f"these symbols end before {last_day.date()} and are not in "
            f"may_end_early: {sorted(early)}. Check symbol_changes.csv."
        )

    return span


def _affordable_shares(
    price: float, available: float, rates: CostRates, multiplier: float
) -> int:
    """Most whole shares buyable with `available`, counting the buy cost."""
    shares = int(available // price)
    while shares > 0:
        value = shares * price
        if value + trade_cost("buy", value, rates, multiplier) <= available:
            break
        shares -= 1
    return shares


def run_backtest(
    prices: pd.DataFrame, signals: pd.DataFrame, config: BacktestConfig
) -> BacktestResult:
    """Run one strategy over one price panel.

    prices: date, symbol, open, high, low, close, volume. Adjusted prices,
        one row per (date, symbol), already cut to the universe.
    signals: date, symbol, signal (0 or 1), from Strategy.signals().

    Each trading day, in this order: sell what should no longer be held at
    today's open, buy what should be held at today's open, accrue the day's
    risk-free rate on cash, sell any holding whose price series ends today at
    today's close, then value the holdings and append an equity row.

    Selling before buying matters: the cash from a sale pays for a buy.
    """
    if config.n_slices <= 0:
        raise ValueError("n_slices must be positive")
    if config.starting_capital <= 0:
        raise ValueError("starting_capital must be positive")

    repeated = prices.duplicated(["date", "symbol"])
    if repeated.any():
        first = prices.loc[repeated].iloc[0]
        raise ValueError(
            f"prices have {int(repeated.sum())} repeated (date, symbol) rows, "
            f"e.g. {first['symbol']} on {first['date']}"
        )

    rates = CostRates.from_toml()
    multiplier = config.cost_multiplier

    opens = prices.set_index(["date", "symbol"])["open"]
    closes = prices.set_index(["date", "symbol"])["close"]
    final_day = prices.groupby("symbol")["date"].max()
    by_day = {d: g["symbol"].tolist() for d, g in prices.groupby("date")}
    all_dates = sorted(prices["date"].unique())
    symbols = sorted(prices["symbol"].unique())

    signal_rows = {
        d: dict(zip(g["symbol"], g["signal"]))
        for d, g in signals.groupby("date")
    }
    # A strategy only emits rows for days a stock has prices, so a missing
    # signal means "no new information": carry the last one forward rather
    # than reading it as "stay out" and selling after every gap.
    last_signal: dict[str, int] = {s: 0 for s in symbols}

    slice_cash = {s: config.starting_capital / config.n_slices for s in symbols}
    holdings: dict[str, int] = {}
    last_close: dict[str, float] = {}
    retired: set[str] = set()
    dead_cash = 0.0

    trades: list[dict] = []
    equity_rows: list[dict] = []
    previous_date = None

    for date in all_dates:
        trading_today = set(by_day.get(date, []))

        if previous_date is not None:
            wanted = {s: v for s, v in last_signal.items() if s not in retired}

            for symbol in sorted(holdings):
                if wanted.get(symbol, 0) == 1 or symbol not in trading_today:
                    continue
                shares = holdings[symbol]
                price = float(opens[(date, symbol)])
                value = shares * price
                cost = trade_cost("sell", value, rates, multiplier)
                slice_cash[symbol] += value - cost
                del holdings[symbol]
                trades.append(
                    {
                        "date": date, "symbol": symbol, "side": "sell",
                        "shares": shares, "price": price, "value": value,
                        "cost": cost, "reason": "signal",
                    }
                )

            for symbol in symbols:
                if (
                    wanted.get(symbol, 0) != 1
                    or symbol in holdings
                    or symbol not in trading_today
                ):
                    continue
                price = float(opens[(date, symbol)])
                shares = _affordable_shares(price, slice_cash[symbol], rates, multiplier)
                if shares == 0:
                    continue
                value = shares * price
                cost = trade_cost("buy", value, rates, multiplier)
                slice_cash[symbol] -= value + cost
                holdings[symbol] = shares
                trades.append(
                    {
                        "date": date, "symbol": symbol, "side": "buy",
                        "shares": shares, "price": price, "value": value,
                        "cost": cost, "reason": "signal",
                    }
                )

        daily_rate = 0.0
        if config.risk_free is not None and len(config.risk_free):
            daily_rate = float(config.risk_free.get(date, 0.0))
        if daily_rate:
            for symbol in slice_cash:
                slice_cash[symbol] *= 1 + daily_rate
            if config.dead_cash_earns_interest:
                dead_cash *= 1 + daily_rate

        for symbol in sorted(trading_today):
            last_close[symbol] = float(closes[(date, symbol)])

        for symbol in sorted(trading_today):
            # A series ending on the panel's own last day is not a delisting.
            if final_day[symbol] != date or date == all_dates[-1]:
                continue
            if symbol in holdings:
                shares = holdings.pop(symbol)
                price = last_close[symbol]
                value = shares * price
                cost = trade_cost("sell", value, rates, multiplier)
                slice_cash[symbol] += value - cost
                trades.append(
                    {
                        "date": date, "symbol": symbol, "side": "sell",
                        "shares": shares, "price": price, "value": value,
                        "cost": cost, "reason": "delisted",
                    }
                )
            dead_cash += slice_cash.pop(symbol)
            retired.add(symbol)

        holdings_value = sum(shares * last_close[s] for s, shares in holdings.items())
        cash = sum(slice_cash.values())
        equity_rows.append(
            {
                "date": date,
                "cash": cash,
                "holdings_value": holdings_value,
                "dead_cash": dead_cash,
                "equity": cash + holdings_value + dead_cash,
                "n_positions": len(holdings),
            }
        )
        for symbol, value in signal_rows.get(date, {}).items():
            last_signal[symbol] = int(value)
        previous_date = date

    return BacktestResult(
        equity=pd.DataFrame(equity_rows, columns=EQUITY_COLUMNS),
        trades=pd.DataFrame(trades, columns=TRADE_COLUMNS),
    )
