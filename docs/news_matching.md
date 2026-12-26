# Matching news headlines to companies

Coded in `src/niftylens/sentiment/matching.py`, with settings in `configs/news_study.toml` and aliases in `configs/company_aliases.csv`. Run it with `uv run python -m niftylens.sentiment.matching`. It writes `data/processed/news_matches/toi_matches.parquet` (one row per headline and company) and `coverage.csv` (matched headlines per stock and year).

## Rules

1. The universe is the 50 Nifty 50 members on 1 January 2015, as in the backtest. Headlines naming other companies are not kept.
2. A headline counts for a company if it names the company, or an unlisted subsidiary carrying its name: `Jio`, `Reliance Jio` and `Reliance Retail` count for RELIANCE, `ONGC Videsh` for ONGC, `HDFC Ergo` for HDFC. A separately listed company never counts for another one.
3. Names that start like an alias but belong to another, separately listed company (`ICICI Lombard`, `PNB Housing`, `HDFC MF`, `SBI Card`, `L&T Infotech`, `Zee Learn`) are `blocks` in `configs/news_study.toml`. A block uses up that part of the headline and counts for no company, so `PNB Housing` does not become PNB.
4. Some short names are deliberately not aliases, because in ToI headlines they often mean something else:
   - `Cairn`: "Cairn tax" headlines are mostly about Cairn Energy, the UK parent, not the listed Cairn India. Only `Cairn India` counts.
   - `Mahindra`: also "Anand Mahindra" (a person), "Mahindra World City" (a place) and Mahindra CIE (another listed company).
   - `Kotak`: also "Uday Kotak" and "Vikram Kotak". `Kotak Mahindra` and `Kotak Bank` count.
   - `Reliance`, `Bajaj`, `Hero`, `Bharti`: each also covers separately listed group companies.
5. Matching is case-sensitive and on whole words, and the longest alias is tried first (`companies_in` in `sampling.py`), so `HDFC Bank` is found before `HDFC`.
6. Window: 1 January 2015 to 30 June 2020, from the plan's "2015 to mid-2020".
7. Categories: every `business` category. `business.international-business` has about 29,000 extra headlines in 2017, but they rarely name our companies: that category adds 122 matches, mostly wire stories such as "Tata Steel to hold board meet today on UK sale".
8. A headline repeated on the same date counts once (2,543 such rows in the business categories). The same headline on different dates counts each time.

## Result (ToI snapshot, business categories)

65,412 distinct headlines; 3,718 name a universe company, giving 3,920 headline-company rows. 185 headlines name two or more of the 50.

Coverage is very uneven. 23 stocks have at least 50 matched headlines, 30 have at least 30, and 38 have at least 20. The 12 below 20 are ULTRACEMCO, TATAPOWER, JINDALSTEL, CAIRN, NMDC, HINDALCO, BHEL, GRASIM, ACC, AMBUJACEM, ASIANPAINT and POWERGRID. News also comes in bursts: INFY has 200 of its 386 headlines in 2017 (the CEO's resignation) and PNB 154 of its 188 in 2018 (the Nirav Modi fraud).

Adding the 16 companies of the 2015 list that were missing from `company_aliases.csv` does not move the SEntFiN split: no row changes side, and one entity, ZEEL, changes family name from `zeel` to `zee`.

## Open decisions

- The minimum number of headlines a stock needs to be in the news study.
- Whether `Jio` should count for RELIANCE. It does now: `Jio`, `Reliance Jio` and `Reliance Retail` add 204 of its 394 headlines.
- Whether to add non-business categories: `india` has 65,744 headlines in the window and the city pages more, and some company news (BHEL plants, DLF in Gurgaon) is there.
- Whether headlines naming two or more companies stay in the study.
