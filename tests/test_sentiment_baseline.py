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


def test_kappa_perfect_and_mismatch(tmp_path):
    a = tmp_path / "a.csv"
    b = tmp_path / "b.csv"
    a.write_text("id,label\n1,positive\n2,negative\n3,neutral\n4,positive\n")
    b.write_text("id,label\n4,positive\n3,neutral\n2,negative\n1,positive\n")
    assert agreement(read_labels(a), read_labels(b))["kappa"] == pytest.approx(1.0)
    b.write_text("id,label\n1,positive\n2,negative\n")
    with pytest.raises(ValueError, match="id mismatch"):
        agreement(read_labels(a), read_labels(b))


def test_read_labels_rejects_blank_and_unknown(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text("id,label\n1,positive\n2,\n")
    with pytest.raises(ValueError, match="unlabelled"):
        read_labels(p)
    p.write_text("id,label\n1,bullish\n")
    with pytest.raises(ValueError, match="unknown"):
        read_labels(p)
