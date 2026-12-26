"""How much would a backtest on today's Nifty 50 list flatter the results?

Honesty checklist: "the report shows how much a today's-list universe would
flatter results". Runs buy-and-hold, MA 50/200 and RSI 14/30/70 with the
settings of run_backtest.py on two universes:
  - start: the members on the start date (configs/universe.toml), as in every
    other run;
  - today: the members on the last day of the price data.
A stock on today's list that listed after the start date is bought the day
after its first trading day; until then its slice waits in cash.

Run with:  uv run python scripts/survivorship.py
"""

from pathlib import Path

import pandas as pd

from niftylens.backtest.engine import BacktestConfig, check_universe_dates, run_backtest
from niftylens.backtest.strategies.buy_and_hold import BuyAndHold
from niftylens.backtest.strategies.ma_crossover import MovingAverageCrossover
from niftylens.backtest.strategies.rsi import RSIStrategy
from niftylens.data.benchmark import daily_risk_free
from niftylens.data.membership import build_membership
from niftylens.data.universe import load_config, members_on
from niftylens.stats.metrics import cagr, max_drawdown, sharpe

REPO_ROOT = Path(__file__).resolve().parents[1]
ADJUSTED = REPO_ROOT / "data" / "processed" / "nse_bhavcopy_adjusted"
STARTING_CAPITAL = 1_00_00_000
MAY_END_EARLY = ["CAIRN", "HDFC", "IDFC"]
STRATEGIES = {
    "buy_and_hold": BuyAndHold(),
    "ma_50_200": MovingAverageCrossover(50, 200),
    "rsi_14_30_70": RSIStrategy(window=14, lower=30, upper=70),
}


def load_prices(symbols: list[str]) -> pd.DataFrame:
    prices = pd.concat([pd.read_parquet(ADJUSTED / f"{s}.parquet") for s in symbols], ignore_index=True)
    prices["date"] = pd.to_datetime(prices["date"])
    return prices.sort_values(["date", "symbol"], ignore_index=True)


def run_universe(prices: pd.DataFrame, n_slices: int) -> pd.DataFrame:
    """One row per strategy: final equity, total return, CAGR, max drawdown, Sharpe, trades."""
    rf = daily_risk_free(pd.DatetimeIndex(sorted(prices["date"].unique())))
    config = BacktestConfig(starting_capital=STARTING_CAPITAL, n_slices=n_slices, cost_multiplier=1, risk_free=rf)
    rows = {}
    for name, strategy in STRATEGIES.items():
        result = run_backtest(prices, strategy.signals(prices), config)
        equity = result.equity
        rows[name] = {
            "final_cr": equity["equity"].iloc[-1] / 1e7,
            "total_return": equity["equity"].iloc[-1] / STARTING_CAPITAL - 1,
            "cagr": cagr(equity),
            "max_drawdown": max_drawdown(equity),
            "sharpe": sharpe(equity, daily_risk_free(pd.DatetimeIndex(equity["date"]))),
            "trades": len(result.trades),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def main() -> None:
    membership = build_membership()
    start_day = load_config()["start_date"]
    start_symbols = members_on(membership, start_day)
    start_prices = load_prices(start_symbols)
    check_universe_dates(start_prices, start_symbols, may_end_early=MAY_END_EARLY)

    last_day = start_prices["date"].max()
    today_symbols = members_on(membership, last_day.date())
    today_prices = load_prices(today_symbols)
    span = check_universe_dates(today_prices, today_symbols, may_end_early=[], allow_late_start=True)

    first_day = today_prices["date"].min()
    late = span[span["first_date"] > first_day].sort_values("first_date")
    print(f"Start list: {len(start_symbols)} members on {start_day}. "
          f"Today's list: {len(today_symbols)} members on {last_day.date()}.")
    print(f"{len(set(today_symbols) - set(start_symbols))} of today's members were not in the start list.")
    print(f"{len(late)} of today's members first traded after {first_day.date()}:")
    print(late[["symbol", "first_date"]].to_string(index=False))

    start = run_universe(start_prices, len(start_symbols))
    today = run_universe(today_prices, len(today_symbols))
    table = pd.concat({"start": start, "today": today}).swaplevel().sort_index()
    print("\n" + table.to_string(formatters={
        "final_cr": "{:.2f}".format,
        "total_return": "{:+.1%}".format,
        "cagr": "{:+.2%}".format,
        "max_drawdown": "{:.1%}".format,
        "sharpe": "{:.3f}".format,
    }))

    gap = (today - start)[["total_return", "cagr", "max_drawdown", "sharpe"]]
    print("\nToday's list minus start list (percentage points; Sharpe in units):")
    print(gap.to_string(formatters={
        "total_return": lambda v: f"{v * 100:+.1f}",
        "cagr": lambda v: f"{v * 100:+.2f}",
        "max_drawdown": lambda v: f"{v * 100:+.1f}",
        "sharpe": "{:+.3f}".format,
    }))


if __name__ == "__main__":
    main()
