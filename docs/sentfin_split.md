# Proposal: splitting SEntFiN for training and testing

For discussion before the FinBERT session. Nothing here is coded yet.

## Why a special split

SEntFiN has no dates, so the plan's rule applies: split by company, so that test companies are never seen in training. A random split would let the model learn a company's name ("Infosys tends to be positive") and score well for the wrong reason.

## What we train on

One label per headline, because FinBERT classifies a whole headline and our 2025 labels are one company per headline too.

- Drop the 1,235 headlines whose entities disagree.
- Drop repeated titles first (67), keeping one copy only if all copies agree.
- That leaves about 9,500 headlines (`load_headlines()` in `sentfin.py`).

## How we split

1. Compare entity names in lower case (`Rupee` and `rupee` are one entity).
2. Market-wide entities stay in training: index names (Nifty, Sensex), exchanges and regulators (BSE, NSE, Sebi, RBI), currencies and commodities (rupee, dollar, gold, oil). We list them in a small config file so the choice is visible.
3. From the remaining (company) entities, pick about 20% at random with a fixed seed as test companies.
4. Test = headlines whose entities are all test companies. Train = headlines with no test company. Headlines that mix the two are dropped, so no test company ever appears in training.
5. Hold out 10% of the training headlines, split the same way by company, for validation (choosing the number of epochs and learning rate). The test set is used once, at the end.
6. Report how many headlines land in each set and each set's label mix, and save the lists of test companies and test ids, so the split can be rebuilt exactly.

## Open questions

- Is 20% enough test headlines? We'll know once we count; if it's under about 1,000, raise it.
- Should the word-count baseline use the same split? It should: every model is scored on the same test set.
- Who owns the split code? It belongs with the evaluation harness (Person 1), but either of us can write it.
