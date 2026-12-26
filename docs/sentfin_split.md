# SEntFiN split: how we train and test

Agreed in #12 (19 Dec): split by company, and train and test per (headline, company). Coded in `src/niftylens/sentiment/split.py`, with settings in `configs/sentfin_split.toml` and the hand-checked entity list in `configs/sentfin_entities.csv`. Run it with `uv run python -m niftylens.sentiment.split`.

## Why a special split

SEntFiN has no dates, so the plan's rule applies: split by company, so that test companies are never seen in training. A random split would let the model learn a company's name ("Infosys tends to be positive") and score well for the wrong reason.

## What we train on

One row per (headline, entity) from `load_annotations()`, with the entity given to the model next to the headline (for FinBERT, `headline [SEP] entity`). Our 2025 labels are for the named company only (labelling guide, rule 2), and the news study scores each stock, so the model has to judge a headline for a given company.

- Keep headlines whose entities disagree. "Wipro beats TCS on deal wins" is positive for one and negative for the other, and rows like these are what teach the model to use the entity.
- Repeated (title, entity) pairs: keep one copy if all copies agree, otherwise drop them all.
- `load_headlines()` (one agreed label per headline) is not used for training.

## How we split

1. Compare entity names in lower case (`Rupee` and `rupee` are one entity).
2. Market-wide entities stay in training: indices, sectors and market groups, exchanges and depositories, regulators and other public bodies, currencies, bonds, commodities, countries, and a few names that are not companies at all. They are the rows of `configs/sentfin_entities.csv` whose kind is not `company`. The list was built by running the split, checking every name that landed in test or validation, and every training name in a headline dropped as mixed, adding the non-companies and repeating until no new name appeared. Every other entity counts as a company.
3. Split by company family, not by exact name. SEntFiN writes one company many ways (`ACC` and `ACC Ltd`, `Syngene` and `Syngene International`, `RIL` and `Reliance Industries`); split by exact name, 65% of test rows shared a first word with a training entity, many of them the same company spelled differently. A family is the first word of the name, so `tata motors` and `tata steel` share the family `tata`. Two lists override the first word, and the longest name in them that the entity starts with wins:
   - `configs/company_aliases.csv`: every alias gets the first word of its company's first alias (`ril` and `reliance industries` -> `reliance`, `tcs` -> `tata`);
   - the `company` rows of `configs/sentfin_entities.csv`: abbreviations whose first word differs from the full name (`pnb` -> `punjab`, `rcom` -> `reliance`, `iob` -> `indian`), found by matching short names to the initials of longer ones.
   Grouping a business family together (all Tata or Reliance companies) is deliberate: it is the cautious choice, since the model could otherwise learn the group name. Abbreviations not in either list can still be split from their full name.
4. Order the families by the SHA-256 hash of `seed:name` and move them into the test set one at a time until it holds at least 20% of company rows. Family sizes are very unequal, so a fixed share of families would make the test size swing. A hash gives the same order on every machine and does not depend on the row order.
5. Each headline goes wholly to one side, so no headline text is in both:
   - a headline naming a test family and no training family is a test headline; only its test-family rows are scored;
   - a headline naming no test family is a training headline, market-wide rows included;
   - a headline naming both is dropped.
6. Validation: the same procedure inside training, about 10% of training company rows, for choosing epochs and the learning rate. The test set is used once, at the end.
7. Report rows, headlines and the label mix in each set. The script writes `data/processed/sentfin_split/split.parquet`, with a `family` and a `split` column on every kept row; the same snapshot and seed always rebuild it exactly.

## Scoring

- All four models are scored on the same SEntFiN test rows and the same 2025 set.
- Templated lines: scores are reported with and without them, as for kappa (the 2025 set has 23 "Net Sales at Rs ..." lines). The company split already keeps each company's lines on one side, so a template repeated across companies gives different examples, not leakage; reporting both shows how much the easy lines lift the score.
- One fixed seed for every model, since fine-tuning FinBERT several times is too slow. The baseline is cheap, so it is also run over five seeds to show how much the choice of test companies moves the score.

## Result (snapshot of 12 Dec, seed 20261223)

14,409 rows in, 12,366 kept. Test: 1,272 rows, 1,218 headlines, 256 families. Validation: 490 rows, 117 families. Training: 10,604 rows, 5,029 of them market-wide. 20% is enough: the test set is above the 1,000 rows we asked for.

The 20% is reached before mixed headlines are dropped: the test families hold 20.6% of company rows, and after the drops the test set is 17.3% of the kept company rows. Dropped: 87 rows as repeats; 509 headlines that mix test and training families (1,256 company rows); 161 headlines that mix validation and training families (374 company rows); and 326 market-wide rows, from test and validation headlines and from the dropped mixed headlines (87 + 1,256 + 374 + 326 = 2,043 = 14,409 - 12,366). Every training name left in a dropped headline was checked and is a company.

`Mecklai Financial` (60 rows) is listed as `other`, so it stays in training: every row is a dated report title ("July 1, 2014: Mecklai Financial report on Rupee"), all labelled neutral, where the firm is the author, not a company in the news.
