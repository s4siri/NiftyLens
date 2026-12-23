# SEntFiN split: how we train and test

Agreed in #12 (19 Dec): split by company, and train and test per (headline, company). Nothing here is coded yet.

## Why a special split

SEntFiN has no dates, so the plan's rule applies: split by company, so that test companies are never seen in training. A random split would let the model learn a company's name ("Infosys tends to be positive") and score well for the wrong reason.

## What we train on

One row per (headline, entity) from `load_annotations()`, with the entity given to the model next to the headline (for FinBERT, `headline [SEP] entity`). Our 2025 labels are for the named company only (labelling guide, rule 2), and the news study scores each stock, so the model has to judge a headline for a given company.

- Keep headlines whose entities disagree. "Wipro beats TCS on deal wins" is positive for one and negative for the other, and rows like these are what teach the model to use the entity.
- Repeated (title, entity) pairs: keep one copy if all copies agree, otherwise drop them all.
- `load_headlines()` (one agreed label per headline) is not used for training.

## How we split

1. Compare entity names in lower case (`Rupee` and `rupee` are one entity).
2. Market-wide entities stay in training: index names (Nifty, Sensex), exchanges and regulators (BSE, NSE, Sebi, RBI), currencies and commodities (rupee, dollar, gold, oil). They are listed in a small config file, written after checking the 100 most common entities. Every other entity counts as a company.
3. Shuffle the companies with a fixed seed and move them into the test set one at a time until it holds about 20% of company rows. Company sizes are very unequal, so a fixed share of companies would make the test size swing.
4. Each headline goes wholly to one side, so no headline text is in both:
   - a headline naming a test company and no training company is a test headline; only its test-company rows are scored;
   - a headline naming no test company is a training headline, market-wide rows included;
   - a headline naming both is dropped.
5. Validation: the same procedure inside training, about 10% of training company rows, for choosing epochs and the learning rate. The test set is used once, at the end.
6. Report rows, headlines and the label mix in each set, and save the test companies and test ids, so the split can be rebuilt exactly.

## Scoring

- All four models are scored on the same SEntFiN test rows and the same 2025 set.
- Templated lines: scores are reported with and without them, as for kappa (the 2025 set has 23 "Net Sales at Rs ..." lines). The company split already keeps each company's lines on one side, so a template repeated across companies gives different examples, not leakage; reporting both shows how much the easy lines lift the score.
- One fixed seed for every model, since fine-tuning FinBERT several times is too slow. The baseline is cheap, so it is also run over five seeds to show how much the choice of test companies moves the score.

## Open question

- Is about 20% enough? If the test set is under about 1,000 rows once we count, raise it.
