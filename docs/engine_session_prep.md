# Backtest engine: session prep

For the joint engine session. Settle part 1 first (10 minutes), then build,
then check the engine against part 2 by hand.

## 1. Decisions

Fixed by the plan: a signal uses data up to day t's close and trades at day
t+1's open; long only (no short selling); costs from `backtest/costs.py`;
prices are the adjusted ones in `data/processed/nse_bhavcopy_adjusted/`.

Settled between us before the session:

| # | Question | Decision | Why |
|---|---|---|---|
| 1 | What does a strategy return? | target 0/1 per (date, symbol) | simple, and easy to test for look-ahead; `Strategy.signals()` already does this |
| 2 | How is money split? | a fixed slice per stock, capital / N with N = 50 | equal weight across *held* stocks clashes with trading only on a change: each new entry would force a trim of every other holding |
| 3 | When do you trade? | only when a signal changes | daily rebalancing pays costs for nothing |
| 4 | Whole or fractional shares? | whole shares | realistic; size the starting capital so rounding stays small |
| 5 | What does spare cash earn? | the daily T-bill rate, via `daily_risk_free()` | Sharpe subtracts the T-bill rate, so cash earning nothing charges a strategy for waiting — the metric would contradict itself. It also gives buy-and-hold, which is always invested, a head start over MA and RSI |
| 6 | A held stock stops trading | sell at its last available close, normal sell costs, proceeds stay in cash and are never redeployed; log every event | only when the series ends for good, not on a gap, or we sell and rebuy around every suspension and pay costs twice |
| 7 | Output | equity table + trades table | turnover and trade count need the trades; see the contract below |
| 8 | Universe | all 50 Nifty 50 members on 1 Jan 2015, kept after they leave the index | needs no selection rule to defend, costs no extra download, and keeping the leavers is what makes it survivorship-free |

### Output contract

```
equity:  date, cash, holdings_value, dead_cash, equity, n_positions
trades:  date, symbol, side, shares, price, value, cost, reason
```

`dead_cash` is the money from slices whose stock stopped trading, so the
report can quote the number rather than describe it. `reason` separates a
normal signal exit from a delisting exit; without it the merger exits are
invisible in the turnover total.

### Data guards, to run before the first real backtest

- Every one of the 50 must have a price on the first trading day of 2015.
  No exceptions: these companies were in the index that day, so a late
  start is a missed rename, not a market fact. Raise, don't work around it.
- Only `CAIRN` (2017), `HDFC` (2023) and `IDFC` (2024) may end early.
  Any other early ending is a missed rename. `VEDL` is the one to watch:
  `symbol_changes.csv` marks its old symbol as unconfirmed.

### Still open, to settle in the session

- Does `dead_cash` also earn the T-bill rate? It is still cash in an
  account, but then "dead" only means un-redeployed.
- What happens if a slice cannot afford its buy after costs and rounding:
  buy what fits, or skip?
- Starting capital. Rs 1,00,000 over 50 slices is Rs 2,000 each, and any
  constituent trading in the thousands then buys one share or none, which
  makes whole-share rounding a dominant distortion rather than a detail.
  Check the highest-priced name in the 1 Jan 2015 list and size capital so
  even that slice buys a sensible number of shares.
- Is a dead slice redistributed among the survivors, or left in cash?
  Left in cash, and said so in the report, unless we decide otherwise.

## 2. Hand-checked backtests

Both: one stock, Rs 1,00,000 starting cash, whole shares, cash earns nothing.
These two cases deliberately run with the risk-free rate set to zero, so the
arithmetic stays checkable by hand. That is a test setting only: a real
backtest accrues the daily T-bill rate on cash, per decision 5 above.
Equity = cash + shares x close. The engine must match these exactly
(to the paisa, with a small tolerance for floating point).

### Case 1: buy and hold, no costs (cost multiplier 0)

| Day | Open | Close | Signal at close | What happens | Shares | Cash | Equity at close |
|---|---|---|---|---|---|---|---|
| 1 | 99 | 100 | 1 (buy) | nothing yet: the trade waits for day 2's open | 0 | 1,00,000 | 1,00,000 |
| 2 | 102 | 104 | 1 | buy at open 102: floor(1,00,000 / 102) = 980 shares, costing 99,960 | 980 | 40 | 1,01,960 |
| 3 | 103 | 101 | 1 | hold | 980 | 40 | 99,020 |
| 4 | 105 | 110 | 1 | hold | 980 | 40 | 1,07,840 |

Total return: **+7.84%**.

Why this case matters: on day 1 the engine must NOT buy at day 1's close (100),
even though that is the price the signal saw. Buying at 100 would give 1,000
shares and a final equity of 1,10,000: that is the look-ahead bug.

### Case 2: buy, then sell, with normal costs (multiplier 1)

Rates from `configs/costs.toml`: a buy costs 0.1187406% of its value, a sell
0.1037406% of its value plus a Rs 15.34 DP fee.

| Day | Open | Close | Signal at close | What happens | Shares | Cash | Equity at close |
|---|---|---|---|---|---|---|---|
| 1 | 198 | 200 | 1 (buy) | nothing yet | 0 | 1,00,000.00 | 1,00,000.00 |
| 2 | 200 | 210 | 0 (sell) | buy at open 200 | 499 | 81.50 | 1,04,871.50 |
| 3 | 205 | 207 | 0 | sell at open 205 | 0 | 1,02,255.04 | 1,02,255.04 |

Working:
- Day 2 buy: shares = floor(1,00,000 / (200 x 1.001187406)) = **499**
  (500 would need 1,00,118.74 with costs). Value 99,800.
  Cost = 99,800 x 0.001187406 = **118.50**. Cash = 1,00,000 - 99,800 - 118.50 = **81.50**.
- Day 2 close: 81.50 + 499 x 210 = **1,04,871.50**.
- Day 3 sell at open 205: value 1,02,295. Cost = 1,02,295 x 0.001037406 + 15.34 = **121.46**.
  Cash = 81.50 + 1,02,295 - 121.46 = **1,02,255.04**.

Total return: **+2.255%**. Number of trades: 2. Total costs paid: 239.96.

Checks this case covers: costs on both sides, the DP fee on the sell only,
whole-share rounding that leaves room for the buy cost, and that the day 2
close signal is acted on at day 3's open (not day 2's close at 210).

## 3. The no-look-ahead test

Run a strategy on the prices. Make a copy and replace every price after
some day d with random values, then run again. Every signal on or before
day d must be identical in both runs. If any differs, the strategy used
future data.

Replace, don't scale. Multiplying future prices by a constant leaves
future returns unchanged, so a strategy peeking at tomorrow's return
passes unchanged. A cheating strategy written to check this did pass the
scaling version.

Repeat with a few seeds and a few values of d, so one unlucky draw can't
let a leak through. Write it once so it works for any strategy.
