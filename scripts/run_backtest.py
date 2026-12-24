import pandas as pd
from pathlib import Path
from niftylens.backtest.engine import check_universe_dates, BacktestConfig, run_backtest
from niftylens.data.benchmark import daily_risk_free 
from niftylens.backtest.strategies.buy_and_hold import BuyAndHold
from niftylens.backtest.strategies.ma_crossover import MovingAverageCrossover
from niftylens.backtest.strategies.rsi import RSIStrategy
from niftylens.stats.metrics import cagr, max_drawdown, sharpe

REPO_ROOT = Path(__file__).resolve().parents[1]

symbols = pd.read_csv(REPO_ROOT / "configs/nifty50_start.csv")["symbol"].tolist()

adj = REPO_ROOT / "data/processed/nse_bhavcopy_adjusted"
prices = pd.concat([pd.read_parquet(adj / f"{s}.parquet") for s in symbols],
                   ignore_index=True)
prices["date"] = pd.to_datetime(prices["date"])
prices = prices.sort_values(["date", "symbol"], ignore_index=True)

check_universe_dates(prices, symbols, may_end_early=["CAIRN", "HDFC", "IDFC"])

sig1 = BuyAndHold().signals(prices)
sig2 = MovingAverageCrossover(50,200).signals(prices)
sig3 = RSIStrategy(window=14, lower=30, upper=70).signals(prices)

rf = daily_risk_free(pd.DatetimeIndex(sorted(prices["date"].unique())))
cfg = BacktestConfig(starting_capital=1_00_00_000, n_slices=50,
                     cost_multiplier=1, risk_free=rf)


result1 = run_backtest(prices, sig1, cfg)
result2 = run_backtest(prices, sig2, cfg)
result3 = run_backtest(prices, sig3, cfg)
print(result1.equity.tail())
print(result1.trades.groupby(["reason", "side"]).size())
print(result2.equity.tail())
print(result2.trades.groupby(["reason", "side"]).size())
print(result3.equity.tail())
print(result3.trades.groupby(["reason", "side"]).size())

for name, res in [("buy_and_hold", result1), ("ma_50_200", result2), ("rsi", result3)]:
    eq = res.equity
    rf = daily_risk_free(pd.DatetimeIndex(eq["date"]))
    print(f"{name:14s} CAGR {cagr(eq):+.2%}  maxDD {max_drawdown(eq):.1%}  "
          f"Sharpe {sharpe(eq, rf):.3f}  trades {len(res.trades)}  "
          f"costs {res.trades['cost'].sum():,.0f}  "
          f"cash {(eq['cash']/eq['equity']).mean():.0%}")