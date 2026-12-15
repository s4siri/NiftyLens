from pathlib import Path

import pandas as pd
import pytest

# scikit-learn is added with `uv add scikit-learn`; these tests skip until then.
agreement_mod = pytest.importorskip(
    "niftylens.sentiment.agreement", exc_type=ImportError
)
wordcount = pytest.importorskip(
    "niftylens.sentiment.models.wordcount", exc_type=ImportError
)
agreement, read_labels = agreement_mod.agreement, agreement_mod.read_labels
WordCountBaseline = wordcount.WordCountBaseline
evaluate, explode_sentfin = wordcount.evaluate, wordcount.explode_sentfin
split_by_group = wordcount.split_by_group


def test_explode_sentfin_one_row_per_entity_with_target_token():
    df = pd.DataFrame(
        {
            "Title": ["Infosys beats TCS in Q2"],
            "Decisions": ["{'Infosys': 'positive', 'TCS': 'negative'}"],
        }
    )
    out = explode_sentfin(df)
    assert out["label"].tolist() == ["positive", "negative"]
    assert (
        "infosys" not in out.loc[0, "text"].lower()
        and "targetentity" in out.loc[0, "text"]
    )


def test_split_by_group_keeps_companies_on_one_side():
    df = pd.DataFrame(
        {"entity": list("AABBCCDDEE"), "text": ["x"] * 10, "label": ["neutral"] * 10}
    )
    train, test = split_by_group(df, "entity", test_frac=0.4)
    assert set(train["entity"]).isdisjoint(test["entity"])
    assert len(train) + len(test) == len(df)


def test_baseline_learns_obvious_words():
    pos = [f"targetentity profit jumps strongly {i}" for i in range(20)]
    neg = [f"targetentity loss widens sharply {i}" for i in range(20)]
    neu = [f"targetentity board meeting scheduled {i}" for i in range(20)]
    texts, labels = (
        pos + neg + neu,
        ["positive"] * 20 + ["negative"] * 20 + ["neutral"] * 20,
    )
    model = WordCountBaseline().fit(texts, labels)
    assert evaluate(labels, model.predict(texts))["macro_f1"] == 1.0
    assert list(model.predict_proba(["targetentity profit jumps"]).columns) == [
        "negative",
        "neutral",
        "positive",
    ]


REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE = REPO_ROOT / "labels" / "infinews_sample.csv"
TEMPLATED = (
    "Eicher Motors Standalone Dec 2024 Net Sales at Rs 4,908 crore, up 21% Y-o-Y"
)


def label_file(path, rows):
    """Write a small label CSV. rows: (id, headline, label) tuples."""
    pd.DataFrame(rows, columns=["id", "headline", "label"]).to_csv(path, index=False)
    return path


HEADLINES = {
    "1": "Rupee inches higher, forward premiums dip",
    "2": "India bonds slip ahead of RBI verdict",
    "3": "Gold little changed ahead of US payrolls data",
    "4": "Infosys shares rise after deal win",
}


def two_files(tmp_path, labels_a, labels_b, headlines=HEADLINES):
    a = label_file(
        tmp_path / "a.csv", [(i, headlines[i], lab) for i, lab in labels_a.items()]
    )
    b = label_file(
        tmp_path / "b.csv", [(i, headlines[i], lab) for i, lab in labels_b.items()]
    )
    return read_labels(a), read_labels(b)


def test_kappa_perfect_agreement_any_row_order(tmp_path):
    labels = {"1": "positive", "2": "negative", "3": "neutral", "4": "positive"}
    a, b = two_files(tmp_path, labels, dict(reversed(list(labels.items()))))
    r = agreement(a, b)
    assert r["kappa"] == pytest.approx(1.0)
    assert r["raw_agreement"] == 1.0
    assert r["n_used"] == 4 and r["n_skipped"] == 0


def test_id_mismatch_raises(tmp_path):
    a, _ = two_files(tmp_path, {"1": "positive", "2": "negative"}, {"1": "positive"})
    b = read_labels(label_file(tmp_path / "c.csv", [("1", HEADLINES["1"], "positive")]))
    with pytest.raises(ValueError, match="id mismatch"):
        agreement(a, b)


def test_skip_by_one_labeller_drops_the_row_for_both(tmp_path):
    a, b = two_files(
        tmp_path,
        {"1": "positive", "2": "skip", "3": "neutral", "4": "positive"},
        {"1": "positive", "2": "negative", "3": "neutral", "4": "negative"},
    )
    r = agreement(a, b)
    assert r["n_skipped"] == 1
    assert r["n_used"] == 3
    assert r["raw_agreement"] == pytest.approx(2 / 3)  # row 2 counts neither way
    assert r["confusion"].to_numpy().sum() == 3


def test_templated_rows_left_out_of_second_kappa(tmp_path):
    headlines = {**HEADLINES, "4": TEMPLATED}
    a, b = two_files(
        tmp_path,
        {"1": "positive", "2": "negative", "3": "neutral", "4": "positive"},
        {"1": "negative", "2": "negative", "3": "neutral", "4": "positive"},
        headlines,
    )
    r = agreement(a, b)
    assert r["n_used"] == 4 and r["n_used_no_templated"] == 3
    assert r["raw_agreement"] == pytest.approx(3 / 4)
    assert r["raw_agreement_no_templated"] == pytest.approx(2 / 3)


def test_read_labels_rejects_blank_typo_and_missing_headline(tmp_path):
    p = tmp_path / "x.csv"
    label_file(p, [("1", "Rupee inches higher", "positive"), ("2", "Bonds slip", "")])
    with pytest.raises(ValueError, match="unlabelled"):
        read_labels(p)
    label_file(p, [("1", "Rupee inches higher", "postive")])
    with pytest.raises(ValueError, match="unknown"):
        read_labels(p)
    p.write_text("id,label\n1,positive\n")
    with pytest.raises(ValueError, match="missing columns"):
        read_labels(p)


def test_skip_is_allowed_but_not_a_label():
    assert agreement_mod.SKIP not in agreement_mod.LABELS


def test_real_sample_has_23_templated_rows():
    if not SAMPLE.exists():
        pytest.skip("labels/infinews_sample.csv not on this branch yet")
    sample = pd.read_csv(SAMPLE)
    assert int(agreement_mod.is_templated(sample["headline"]).sum()) == 23
