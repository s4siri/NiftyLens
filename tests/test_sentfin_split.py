"""Tests for niftylens.sentiment.split. No real snapshot needed."""

import numpy as np
import pandas as pd

from niftylens.sentiment.split import (
    LABELS,
    hash_order,
    hold_out,
    load_alias_keys,
    load_config,
    prepare,
    split_sentfin,
    summarize,
)

SEED = 7
MARKET_WIDE = {"nifty", "rupee", "gold"}


def make_annotations(rows):
    """A table like load_annotations() returns, from (id, headline, entity, label) tuples."""
    return pd.DataFrame(rows, columns=["id", "headline", "entity", "label"])


def random_annotations(n_headlines=400, n_companies=40, seed=0, one_company=False):
    """Headlines naming 1 to 3 companies of very unequal sizes, some with a market-wide entity.

    Every 10th headline is repeated under a new id, as SEntFiN repeats some titles.
    """
    rng = np.random.default_rng(seed)
    companies = [f"company {i}" for i in range(n_companies)]
    weights = 1 / np.arange(1, n_companies + 1)
    weights /= weights.sum()
    rows = []
    for i in range(n_headlines):
        n = 1 if one_company else int(rng.choice([1, 1, 1, 2, 3]))
        entities = [str(c) for c in rng.choice(companies, size=n, replace=False, p=weights)]
        if not one_company and rng.random() < 0.3:
            entities.append(str(rng.choice(sorted(MARKET_WIDE))))
        labels = [str(rng.choice(LABELS)) for _ in entities]
        copies = [i, 10_000 + i] if i % 10 == 0 else [i]
        for row_id in copies:
            rows += [(row_id, f"headline {i}", e, label) for e, label in zip(entities, labels)]
    return make_annotations(rows)


def run_split(annotations, seed=SEED):
    return split_sentfin(
        annotations, market_wide=MARKET_WIDE, aliases={}, seed=seed, test_share=0.2, val_share=0.1
    )


def companies_in(split, name):
    return set(split.loc[split["split"] == name, "company"].dropna())


def test_entities_compared_in_lower_case():
    rows = prepare(
        make_annotations(
            [
                (1, "Infosys up", "Infosys", "positive"),
                (2, "INFOSYS down", "INFOSYS", "negative"),
                (3, "Rupee falls", "Rupee", "negative"),
            ]
        ),
        MARKET_WIDE,
        {},
    )
    assert rows["company"].iloc[:2].tolist() == ["infosys", "infosys"]
    assert rows["company"].isna().iloc[2]


def test_aliases_merge_one_company():
    rows = prepare(
        make_annotations(
            [
                (1, "RIL up", "RIL", "positive"),
                (2, "Reliance Industries down", "Reliance Industries", "negative"),
            ]
        ),
        MARKET_WIDE,
        load_alias_keys(),
    )
    assert rows["company"].tolist() == ["RELIANCE", "RELIANCE"]


def test_repeated_pairs_kept_once_if_they_agree():
    rows = prepare(
        make_annotations(
            [
                (1, "Wipro beats TCS", "Wipro", "positive"),
                (1, "Wipro beats TCS", "TCS", "negative"),
                (2, "Wipro beats TCS", "Wipro", "positive"),
                (2, "Wipro beats TCS", "TCS", "positive"),
            ]
        ),
        MARKET_WIDE,
        {},
    )
    assert rows[["id", "company", "label"]].values.tolist() == [[1, "wipro", "positive"]]


def test_mixed_headlines_dropped_and_held_out_keeps_only_its_company_rows():
    rows = prepare(
        make_annotations(
            [
                (1, "Alpha wins order", "Alpha", "positive"),
                (2, "Alpha slips as rupee falls", "Alpha", "negative"),
                (2, "Alpha slips as rupee falls", "rupee", "negative"),
                (3, "Beta wins order", "Beta", "positive"),
                (4, "Beta slips as rupee falls", "Beta", "negative"),
                (4, "Beta slips as rupee falls", "rupee", "negative"),
                (5, "Alpha beats Beta", "Alpha", "positive"),
                (5, "Alpha beats Beta", "Beta", "negative"),
            ]
        ),
        MARKET_WIDE,
        {},
    )
    kept, held = hold_out(rows, share=0.5, seed=SEED)
    first = hash_order(["alpha", "beta"], SEED)[0]

    assert set(held["company"]) == {first}
    assert held["company"].notna().all()
    assert set(kept["company"].dropna()) == {"alpha", "beta"} - {first}
    assert kept["company"].isna().sum() == 1
    assert "Alpha beats Beta" not in set(kept["headline"]) | set(held["headline"])


def test_market_wide_rows_stay_in_training():
    split = run_split(random_annotations())
    assert set(split.loc[split["company"].isna(), "split"]) == {"train"}


def test_no_headline_on_two_sides():
    split = run_split(random_annotations())
    assert (split.groupby("headline")["split"].nunique() == 1).all()
    assert split.duplicated(["headline", "company"]).sum() == 0


def test_companies_on_one_side_only():
    split = run_split(random_annotations())
    train, val, test = (companies_in(split, name) for name in ["train", "val", "test"])
    assert test and val
    assert not train & val and not train & test and not val & test


def test_test_set_reaches_its_share_and_stops():
    annotations = random_annotations(one_company=True)
    split = run_split(annotations)
    test = split[split["split"] == "test"]
    target = 0.2 * len(annotations.drop_duplicates(["headline", "entity"]))
    last_added = hash_order(test["company"].unique(), SEED)[-1]

    assert len(test) >= target
    assert len(test) - (test["company"] == last_added).sum() < target


def test_hash_order_is_the_same_on_every_machine():
    assert hash_order(["alpha", "beta", "gamma", "delta", "epsilon"], 7) == [
        "alpha",
        "gamma",
        "delta",
        "beta",
        "epsilon",
    ]


def test_same_seed_same_split_whatever_the_row_order():
    annotations = random_annotations()
    shuffled = annotations.sample(frac=1, random_state=1)
    pd.testing.assert_frame_equal(run_split(annotations), run_split(shuffled))
    assert companies_in(run_split(annotations), "test") != companies_in(
        run_split(annotations, seed=8), "test"
    )


def test_summary_counts():
    split = pd.DataFrame(
        {
            "id": [1, 1, 2, 3],
            "headline": ["a", "a", "b", "c"],
            "entity": ["x", "nifty", "y", "z"],
            "label": ["positive", "neutral", "negative", "positive"],
            "company": ["x", pd.NA, "y", "z"],
            "split": ["train", "train", "train", "test"],
        }
    )
    table = summarize(split)
    assert table.index.tolist() == ["train", "val", "test"]
    assert table.loc["train"].tolist() == [3, 2, 2, 1, 1, 1]
    assert table.loc["val"].tolist() == [0, 0, 0, 0, 0, 0]
    assert table.loc["test"].tolist() == [1, 1, 1, 1, 0, 0]


def test_config_is_usable():
    config = load_config()
    market_wide = config["market_wide"]
    assert market_wide == [e.strip().lower() for e in market_wide]
    assert len(market_wide) == len(set(market_wide))
    assert 0 < config["test_share"] < 1 and 0 < config["val_share"] < 1
