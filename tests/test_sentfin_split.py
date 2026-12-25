"""Tests for niftylens.sentiment.split. No real snapshot needed."""

import numpy as np
import pandas as pd

from niftylens.sentiment.split import (
    ENTITIES_FILE,
    LABELS,
    family_of,
    hash_order,
    hold_out,
    load_config,
    load_entities,
    prepare,
    split_sentfin,
    summarize,
)

SEED = 7
MARKET_WIDE = {"nifty", "rupee", "gold"}
KINDS = {
    "index",
    "indicator",
    "market",
    "sector",
    "exchange",
    "regulator",
    "body",
    "currency",
    "bond",
    "commodity",
    "country",
    "other",
    "company",
}


def make_annotations(rows):
    """A table like load_annotations() returns, from (id, headline, entity, label) tuples."""
    return pd.DataFrame(rows, columns=["id", "headline", "entity", "label"])


def random_annotations(n_headlines=400, n_firms=40, seed=0, one_firm=False):
    """Headlines naming 1 to 3 firms of very unequal sizes, some with a market-wide entity.

    A firm is sometimes written "firmN Ltd", and every 10th headline is repeated
    under a new id, as SEntFiN does.
    """
    rng = np.random.default_rng(seed)
    firms = [f"Firm{i}" for i in range(n_firms)]
    weights = 1 / np.arange(1, n_firms + 1)
    weights /= weights.sum()
    rows = []
    for i in range(n_headlines):
        n = 1 if one_firm else int(rng.choice([1, 1, 1, 2, 3]))
        named = rng.choice(firms, size=n, replace=False, p=weights)
        entities = [f"{f} Ltd" if rng.random() < 0.3 else str(f) for f in named]
        if not one_firm and rng.random() < 0.3:
            entities.append(str(rng.choice(sorted(MARKET_WIDE))))
        labels = [str(rng.choice(LABELS)) for _ in entities]
        copies = [i, 10_000 + i] if i % 10 == 0 else [i]
        for row_id in copies:
            rows += [(row_id, f"headline {i}", e, label) for e, label in zip(entities, labels)]
    return make_annotations(rows)


def run_split(annotations, seed=SEED):
    return split_sentfin(
        annotations, market_wide=MARKET_WIDE, families={}, seed=seed, test_share=0.2, val_share=0.1
    )


def families_in(split, name):
    return set(split.loc[split["split"] == name, "family"].dropna())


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
    assert rows["family"].iloc[:2].tolist() == ["infosys", "infosys"]
    assert rows["family"].isna().iloc[2]


def test_family_of_uses_the_longest_known_name_then_the_first_word():
    known = {"sbi": "state", "sbi life": "sbi"}
    assert family_of("sbi", known) == "state"
    assert family_of("sbi life insurance", known) == "sbi"
    assert family_of("syngene international", known) == "syngene"


def test_real_names_grouped_into_families():
    _, families = load_entities()
    names = {
        "RIL": "reliance",
        "Reliance Industries Ltd": "reliance",
        "RCom": "reliance",
        "Tata Motors Ltd": "tata",
        "TCS": "tata",
        "PNB": "punjab",
        "Punjab National Bank": "punjab",
        "Syngene International": "syngene",
    }
    rows = prepare(
        make_annotations([(i, f"Headline {i}", name, "neutral") for i, name in enumerate(names)]),
        set(),
        families,
    )
    assert rows["family"].tolist() == list(names.values())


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
    assert rows[["id", "family", "label"]].values.tolist() == [[1, "wipro", "positive"]]


def test_two_companies_of_one_family_in_a_headline_are_both_kept():
    rows = prepare(
        make_annotations(
            [
                (1, "Tata Motors, Tata Steel fall", "Tata Motors", "negative"),
                (1, "Tata Motors, Tata Steel fall", "Tata Steel", "negative"),
            ]
        ),
        MARKET_WIDE,
        {},
    )
    assert rows["entity"].tolist() == ["Tata Motors", "Tata Steel"]
    assert rows["family"].tolist() == ["tata", "tata"]


def test_mixed_headlines_dropped_and_held_out_keeps_only_its_family_rows():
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

    assert set(held["family"]) == {first}
    assert held["family"].notna().all()
    assert set(kept["family"].dropna()) == {"alpha", "beta"} - {first}
    assert kept["family"].isna().sum() == 1
    assert "Alpha beats Beta" not in set(kept["headline"]) | set(held["headline"])


def test_market_wide_rows_stay_in_training():
    split = run_split(random_annotations())
    assert set(split.loc[split["family"].isna(), "split"]) == {"train"}


def test_no_headline_on_two_sides():
    split = run_split(random_annotations())
    assert (split.groupby("headline")["split"].nunique() == 1).all()


def test_families_on_one_side_only():
    split = run_split(random_annotations())
    train, val, test = (families_in(split, name) for name in ["train", "val", "test"])
    assert test and val
    assert not train & val and not train & test and not val & test


def test_test_set_reaches_its_share_and_stops():
    annotations = random_annotations(one_firm=True)
    split = run_split(annotations)
    test = split[split["split"] == "test"]
    deduped = annotations.assign(e=annotations["entity"].str.lower()).drop_duplicates(["headline", "e"])
    target = 0.2 * len(deduped)
    last_added = hash_order(test["family"].unique(), SEED)[-1]

    assert len(test) >= target
    assert len(test) - (test["family"] == last_added).sum() < target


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
    assert families_in(run_split(annotations), "test") != families_in(run_split(annotations, seed=8), "test")


def test_summary_counts():
    split = pd.DataFrame(
        {
            "id": [1, 1, 2, 3],
            "headline": ["a", "a", "b", "c"],
            "entity": ["x", "nifty", "y", "z"],
            "label": ["positive", "neutral", "negative", "positive"],
            "family": ["x", pd.NA, "y", "z"],
            "split": ["train", "train", "train", "test"],
        }
    )
    table = summarize(split)
    assert table.index.tolist() == ["train", "val", "test"]
    assert table.loc["train"].tolist() == [3, 2, 2, 1, 1, 1]
    assert table.loc["val"].tolist() == [0, 0, 0, 0, 0, 0]
    assert table.loc["test"].tolist() == [1, 1, 1, 1, 0, 0]


def test_entity_list_is_usable():
    entities = pd.read_csv(ENTITIES_FILE, dtype=str, keep_default_na=False)
    is_company = entities["kind"] == "company"
    assert entities["entity"].tolist() == [" ".join(e.split()).lower() for e in entities["entity"]]
    assert not entities["entity"].duplicated().any()
    assert set(entities["kind"]) <= KINDS
    assert (entities.loc[is_company, "family"].str.fullmatch(r"\S+")).all()
    assert (entities.loc[~is_company, "family"] == "").all()


def test_config_is_usable():
    config = load_config()
    assert 0 < config["test_share"] < 1 and 0 < config["val_share"] < 1
