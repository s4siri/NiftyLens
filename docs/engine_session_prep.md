# Backtest engine: session prep

For the joint engine session. Settle part 1 first (10 minutes), then build,
then check the engine against part 2 by hand.

## 1. Decisions to make together

Fixed by the plan: a signal uses data up to day t's close and trades at day
t+1's open; long only (no short selling); costs from `backtest/costs.py`;
prices are the adjusted ones in `data/processed/nse_bhavcopy_adjusted/`.

| # | Question | Options | Suggestion |
|---|---|---|---|
| 1 | What does a strategy return? | a target position per stock per day (0 or 1), or buy/sell orders | target 0/1 per (date, symbol): simple, and easy to test for look-ahead |
| 2 | How is money split across stocks held? | equal weight across held stocks; fixed amount per stock | equal weight |
| 3 | When do you trade? | only when a signal changes; rebalance every day | only on a change (daily rebalancing pays costs for nothing) |
| 4 | Whole or fractional shares? | whole (realistic); fractional (simpler maths) | whole shares |
| 5 | What does spare cash earn? | nothing; the daily T-bill rate | nothing in v1; note it in the report |
| 6 | What if a stock has no price on a day (not trading, delisted)? | hold at last price; sell at last price | sell at its last available close, and log it |
| 7 | Output | equity per day only; also trades and positions | equity curve + list of trades (needed for turnover and number of trades) |
| 8 | Who types first? | | |

## 2. Hand-checked backtests

Both: one stock, Rs 1,00,000 starting cash, whole shares, cash earns nothing.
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
