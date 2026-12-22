import pandas as pd
import pytest

from niftylens.sentiment.models.base import LABELS, SentimentModel


class KeywordModel(SentimentModel):
    name = "keyword"

    def _predict_proba(self, headlines, targets):
        rows = []
        for headline, target in zip(headlines, targets):
            text = headline.lower()
            if target.lower() in text and "rise" in text:
                rows.append([0.1, 0.2, 0.7])
            elif target.lower() in text and "fall" in text:
                rows.append([0.6, 0.3, 0.1])
            else:
                rows.append([0.2, 0.6, 0.2])
        return pd.DataFrame(rows, columns=LABELS)


class FixedModel(SentimentModel):
    name = "fixed"

    def __init__(self, probs):
        self.probs = probs

    def _predict_proba(self, headlines, targets):
        return self.probs


HEADLINES = ["TCS shares rise 3%", "Infosys shares fall 2%", "Markets end flat"]
TARGETS = ["TCS", "INFOSYS", "TCS"]


def test_probabilities_have_one_row_per_headline_in_label_order():
    probs = KeywordModel().predict_proba(HEADLINES, TARGETS)
    assert list(probs.columns) == LABELS
    assert probs.index.tolist() == [0, 1, 2]
    assert probs.loc[0, "positive"] == 0.7


def test_predict_picks_the_most_likely_label():
    labels = KeywordModel().predict(HEADLINES, TARGETS)
    assert labels.tolist() == ["positive", "negative", "neutral"]


def test_targets_reach_the_model():
    labels = KeywordModel().predict(["TCS shares rise 3%"] * 2, ["TCS", "WIPRO"])
    assert labels.tolist() == ["positive", "neutral"]


def test_empty_input_gives_an_empty_table():
    probs = KeywordModel().predict_proba([], [])
    assert list(probs.columns) == LABELS
    assert len(probs) == 0
    assert KeywordModel().predict([], []).tolist() == []
    never_called = FixedModel(pd.DataFrame([[0.2, 0.2, 0.6]], columns=LABELS))
    assert len(never_called.predict_proba([], [])) == 0


@pytest.mark.parametrize(
    "row, label",
    [
        ([0.4, 0.2, 0.4], "neutral"),
        ([1 / 3, 1 / 3, 1 / 3], "neutral"),
        ([0.1, 0.45, 0.45], "neutral"),
        ([0.4 + 1e-12, 0.2 - 1e-12, 0.4], "neutral"),
        ([0.5, 0.2, 0.3], "negative"),
        ([0.2, 0.3, 0.5], "positive"),
    ],
)
def test_ties_count_as_neutral(row, label):
    model = FixedModel(pd.DataFrame([row], columns=LABELS))
    assert model.predict(["Any headline"], ["TCS"]).tolist() == [label]


def test_lengths_must_match():
    with pytest.raises(ValueError, match="targets"):
        KeywordModel().predict_proba(HEADLINES, TARGETS[:2])


@pytest.mark.parametrize(
    "probs, message",
    [
        (pd.DataFrame([[0.2, 0.8]] * 3, columns=["negative", "positive"]), "columns"),
        (pd.DataFrame([[0.2, 0.2, 0.6]] * 3, columns=["positive", "neutral", "negative"]), "columns"),
        (pd.DataFrame([[0.2, 0.2, 0.6]] * 2, columns=LABELS), "rows"),
        (pd.DataFrame([[0.5, 0.5, 0.5]] * 3, columns=LABELS), "sum"),
        (pd.DataFrame([[-0.2, 0.6, 0.6]] * 3, columns=LABELS), "outside"),
        (pd.DataFrame([[float("nan"), 0.5, 0.5]] * 3, columns=LABELS), "outside"),
    ],
)
def test_bad_output_is_refused(probs, message):
    with pytest.raises(ValueError, match=message):
        FixedModel(probs).predict_proba(HEADLINES, TARGETS)


def test_a_model_must_implement_predict_proba():
    class Unfinished(SentimentModel):
        name = "unfinished"

    with pytest.raises(TypeError):
        Unfinished()
