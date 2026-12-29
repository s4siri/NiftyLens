# NiftyLens: results and limitations

Draft, 24 December 2026. Every number below comes from a run recorded in
this repository; gaps marked TODO are measurements not yet made.

## 1. What the system does

NiftyLens backtests simple trading rules on Indian equities and scores
sentiment models on Indian financial headlines.

The backtest takes daily NSE prices, adjusts them for corporate actions,
runs a strategy over them, and reports what a portfolio following that
strategy would have been worth each day, after realistic trading costs.
The sentiment side builds a hand-labelled 2025 test set and a company-
disjoint split of SEntFiN so that models can be compared on the same rows.

## 2. Data

**Prices.** NSE daily bhavcopy files (EQ series only) via `jugaad-data`,
cached and snapshotted under `data/snapshots/nse_bhavcopy/`. Angel One was
dropped early: it needs a static IP.

**Corporate actions.** 1,530 actions parsed from NSE announcements
(`data/corporate_actions.py`) and applied in `data/adjust.py`, so a split
or a bonus issue does not appear as a crash. Dividends are reinvested,
which matches the Total Return Index we compare against.

**Benchmark.** Nifty 50 Total Return Index (2,962 days) and the RBI 91-day
T-bill yield. The T-bill is converted to a daily rate with
`trading_days_per_year = 252` and no look-ahead: each day uses the latest
yield published on or before it.

**Headlines.** IN-FINews (Moneycontrol, CC BY 4.0) for the 2025 test set,
SEntFiN 1.1 for training, with Times of India and an RSS collector
available for later work.

After adjustment the price panel is 143,739 rows across 2,950 trading days,
1 January 2015 to 15 December 2026.

## 3. Method

**Universe.** The 50 Nifty 50 constituents as of 1 January 2015, held for
the whole run even after they leave the index. Selection uses only
information available on that date, so the result is free of survivorship
bias; section 4 measures how much today's list would have flattered it.
Choosing the index on day one also needs no ranking rule to defend.

**Position sizing.** Capital is divided into 50 fixed slices of equal size.
A slice is not resized when another stock enters or leaves. Equal weighting
across *currently held* stocks was rejected because it conflicts with
trading only on a signal change: each new entry would force a trim of every
other holding, inflating turnover and costs.

**Execution.** A signal uses data up to day t's close and is acted on at
day t+1's open. Whole shares only, with the buy cost included in what a
slice can afford. Long only.

**Costs.** About 0.22% per round trip, from `configs/costs.toml`:
brokerage, STT, stamp duty, exchange and SEBI charges, GST, and a flat DP
fee per sell.

**Idle cash** earns the daily T-bill rate. Paying nothing on cash would
have been inconsistent with our own Sharpe ratio, which subtracts the
T-bill rate: a strategy would be charged for waiting. It would also have
given buy-and-hold, which is always invested, an advantage over strategies
that sit in cash for part of the period.

**Stocks that stop trading** are sold at their last available close with
normal selling costs, and that slice's money stays in cash and is never
redeployed. Three of the 50 ended during the window: CAIRN (25 April 2017),
HDFC (12 July 2023) and IDFC (9 October 2024).

**Starting capital** is Rs 1 crore, so each slice is Rs 2 lakh - large
enough that whole-share rounding stays small even for the highest-priced
constituents.

## 4. Backtest results

Three strategies, same universe, same costs, same period. Parameters were
fixed in advance at their conventional values and were not tuned on these
results.

| Strategy | Final | Total return | CAGR | Max drawdown | Sharpe | Trades | Costs | Avg. cash |
|---|---|---|---|---|---|---|---|---|
| Buy and hold | Rs 3.78 cr | +278.3% | +11.77% | -38.2% | 0.429 | 53 | Rs 13,144 | 0% |
| MA crossover 50/200 | Rs 3.46 cr | +246.4% | +10.95% | -24.3% | 0.488 | 809 | Rs 3,20,501 | 39% |
| RSI 14/30/70 | Rs 2.66 cr | +166.2% | +8.54% | -30.3% | 0.324 | 1,034 | Rs 4,12,451 | 61% |
| Nifty 50 TRI | | +261.2% | +11.34% | | | | | |

TODO: annualised turnover.

**The two measures disagree, and that is the main result.** Buy-and-hold
earned the most. MA crossover earned 0.82 percentage points a year less but
cut the worst peak-to-trough fall from 38% to 24%, and on a risk-adjusted
basis it comes out ahead: Sharpe 0.488 against 0.429. Neither gap is
established as real - see limitations.

RSI is worse on both measures and is the one clear finding here.

Costs are not a rounding error. RSI paid Rs 4.1 lakh over twelve years,
about 3% of starting capital, against buy-and-hold's Rs 13,144.

RSI spent 61% of the period in cash and MA crossover 39%. This is why the
treatment of idle cash was a substantive decision rather than a detail: at
those proportions, paying nothing on cash would have penalised both timing
strategies for waiting and the comparison would partly have measured that
assumption.

Buy-and-hold beat the Nifty 50 TRI by 43 basis points a year. This is not
stock-picking skill: our portfolio is equally weighted and the index is
weighted by market capitalisation, which tilts us towards the smaller
constituents. See limitations.

### Survivorship check: today's list instead

A backtest on today's Nifty 50 members uses hindsight: the list was picked
after the fact, so it holds the companies that grew and leaves out those
that shrank or were dropped. `scripts/survivorship.py` reruns all three
strategies on the 50 members on 15 December 2026, with the same engine,
costs, capital and period. 20 of today's members were not in the 2015
list. A stock that listed later is bought the day after its first trading
day; until then its slice waits in cash.

| Strategy | CAGR, 2015 list | CAGR, today's list | Difference | Sharpe, 2015 → today | Final, 2015 → today |
|---|---|---|---|---|---|
| Buy and hold | +11.77% | +19.38% | +7.61 pp | 0.429 → 0.780 | Rs 3.78 cr → Rs 8.31 cr |
| MA crossover 50/200 | +10.95% | +15.31% | +4.35 pp | 0.488 → 0.771 | Rs 3.46 cr → Rs 5.49 cr |
| RSI 14/30/70 | +8.54% | +10.39% | +1.85 pp | 0.324 → 0.548 | Rs 2.66 cr → Rs 3.26 cr |

**Hindsight more than doubles buy-and-hold's final value** and adds 7.6
percentage points a year. On today's list, buy-and-hold would appear to
beat the TRI by 8 points a year instead of 0.43. Every Sharpe ratio rises,
by 0.22 to 0.35, so the flattery is not only in returns. The 2015-list rows
reproduce the table above, so both runs use the same data.

Two of today's members, Tata Consumer Products and Shriram Finance, start in
our data only on 27 February 2020 and 20 December 2022, around when they took
their current names. Their earlier history as Tata Global Beverages and
Shriram Transport Finance was never downloaded, because
`configs/symbol_changes.csv` lists neither rename, so in this comparison their
slices wait in cash until those dates. That is 2 of 50 slices, small next to
a 7.6-point gap, and it does not touch the 2015-list results. The other seven
late starters (IndiGo, BSE, SBI Life, HDFC Life, Max Healthcare, Eternal and
Jio Financial) did list after January 2015.

## 5. Sentiment: labelling agreement

Both of us independently labelled the same 300 IN-FINews headlines from
2025, following `docs/labelling_guide.md`, without discussion and without
seeing each other's file.

| | n | Cohen's kappa | Raw agreement |
|---|---|---|---|
| All rows | 295 | 0.713 | 82.4% |
| Excluding templated results lines | 272 | 0.703 | 81.2% |

Five rows were dropped because one of us marked them `skip`.

Kappa of 0.71 is substantial agreement. The more informative figure is the
second row: removing the 23 auto-generated "Net Sales at Rs ... Y-o-Y"
lines, which are mechanical to label, barely moves it. The agreement is not
propped up by easy rows.

The disagreements are concentrated in one place. Of 52 disagreements, 34
involve one labeller choosing `neutral` where the other chose a direction -
23 neutral against negative, 11 neutral against positive. Negative against
positive accounts for only 6. The guide is clear about what counts as good
or bad news and unclear about how much news is needed before a headline
stops being neutral. That is a defect in the guide, not in either labeller.

## 6. Limitations

**Demerger adjustment is estimated, and the estimate is poor.** NSE
publishes no ratio for demergers, so `adjust.py` infers one from the price
drop on the ex-date. For Reliance in 2023 this gives 9.2% against an
official cost-split ratio of 4.68% - roughly double. The effect is to
over-adjust history and overstate that stock's return across the event by
about 5%. Reliance is a large holding and buy-and-hold holds it throughout.
A lookup table of official ratios would fix this.

**Rights issues are not adjusted at all**, nor are buybacks or Britannia's
bonus debentures, and one dividend has no amount recorded. Of the ten price
jumps that survive adjustment, nine are genuine market moves; the tenth,
IDEA in March 2019, is an unadjusted rights issue.

**Dead slices accumulate.** Money from a stock that stops trading is never
redeployed, so the portfolio drifts towards cash. By the end of the run this
is Rs 15.4 lakh, 4.1% of final equity. It earns the T-bill rate, so the
effect is a mild drag towards the risk-free return in later years rather
than a loss.

**The exit rule uses information the strategy would not have had.** We sell
on the last day a stock trades, which is only knowable by looking at the
whole price history. Both mergers here were announced well in advance, so a
real investor would have acted on the announcement; keying off the announced
record date would be the correct fix.

**Equal weight against a cap-weighted benchmark.** Our 43 basis point margin
over the Nifty 50 TRI largely reflects this difference in construction, not
strategy.

**No confidence intervals.** Every figure in section 4 is a point estimate
from a single twelve-year history. The CAGR gap between buy-and-hold and MA
crossover is 0.82 percentage points and the Sharpe gap is 0.059 the other
way; both are small enough that we cannot say from this run whether either
is real. A paired block bootstrap - resampling blocks of consecutive days
and applying the same resampling to both strategies, so that shared market
movement cancels - would settle it, and is the first task of the next
phase. Until then we claim only that RSI underperformed both, and make no
claim about the ordering of buy-and-hold and MA crossover on either
measure.

**`skip` was used inconsistently in labelling.** The guide defines `skip` as
"the matched company is not really the subject". One of us also used it for
headlines that named the right company but were too thin to judge, which the
guide says should be `neutral` with a note. Three rows are affected.

**Templated headlines flatter sentiment scores.** The 2025 set contains 23
auto-generated results lines that any model will classify correctly.
Following `docs/sentfin_split.md`, all model scores are reported both with
and without them.

**One parameter set per strategy.** 50/200 and 14/30/70 are conventional
defaults chosen before seeing results, which avoids overfitting but means we
have not tested whether the conclusions hold at other settings.

## 7. Next

1. Paired block bootstrap for confidence intervals on the differences.
2. Annualised turnover.
3. Reconcile the 52 labelling disagreements into an agreed third file.
4. Score the sentiment models on the agreed split: word-count baseline,
   FinBERT, and an LLM adapter.
5. Official demerger ratios in place of the price-drop estimate.
