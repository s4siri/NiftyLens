"""Word-count baseline: TF-IDF + logistic regression. The floor every model must beat.

SEntFiN labels sentiment per (headline, entity), so each pair becomes one row,
with the entity's name in the headline replaced by a <target> token. That lets a
bag-of-words model tell "X beats Y" apart for X and Y.

SEntFiN has no dates, so the split is by entity: test companies never appear in
training (the plan forbids random splits).

Run:  uv run python -m niftylens.sentiment.models.wordcount path/to/SEntFiN.csv
"""

import ast
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.pipeline import Pipeline

LABELS = ["negative", "neutral", "positive"]
TARGET = " targetentity "


def explode_sentfin(
    df: pd.DataFrame, title_col: str = "Title", decisions_col: str = "Decisions"
) -> pd.DataFrame:
    """SEntFiN rows -> one row per (headline, entity): text, entity, label."""
    rows = []
    for title, decisions in zip(df[title_col], df[decisions_col]):
        parsed = (
            decisions
            if isinstance(decisions, dict)
            else ast.literal_eval(str(decisions))
        )
        for entity, label in parsed.items():
            text = re.sub(re.escape(entity), TARGET, str(title), flags=re.IGNORECASE)
            rows.append(
                {"text": text, "entity": entity, "label": str(label).strip().lower()}
            )
    out = pd.DataFrame(rows, columns=["text", "entity", "label"])
    return out[out["label"].isin(LABELS)].reset_index(drop=True)


def split_by_group(
    df: pd.DataFrame, group_col: str, test_frac: float = 0.2, seed: int = 0
):
    """Train/test split where each group (company) lands entirely on one side."""
    groups = np.array(
        sorted(df[group_col].str.lower().unique()), dtype=object
    )  # sorted: same split every run
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    test_groups = set(groups[: max(1, round(len(groups) * test_frac))])
    is_test = df[group_col].str.lower().isin(test_groups)
    return df[~is_test].reset_index(drop=True), df[is_test].reset_index(drop=True)


class WordCountBaseline:
    """TF-IDF (word 1-2 grams) + class-balanced logistic regression."""

    name = "tfidf_logreg"

    def __init__(self, seed: int = 0):
        self.pipeline = Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        ngram_range=(1, 2), min_df=2, sublinear_tf=True, lowercase=True
                    ),
                ),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=2000, class_weight="balanced", random_state=seed
                    ),
                ),
            ]
        )

    def fit(self, texts: list[str], labels: list[str]) -> "WordCountBaseline":
        self.pipeline.fit(texts, labels)
        return self

    def predict(self, texts: list[str]) -> np.ndarray:
        return self.pipeline.predict(texts)

    def predict_proba(self, texts: list[str]) -> pd.DataFrame:
        """Class probabilities, one column per label (used for calibration checks)."""
        return pd.DataFrame(
            self.pipeline.predict_proba(texts), columns=self.pipeline.classes_
        )


def evaluate(y_true, y_pred) -> dict:
    """Macro-F1 (the plan's headline metric) plus a per-class report."""
    return {
        "macro_f1": f1_score(y_true, y_pred, labels=LABELS, average="macro"),
        "report": classification_report(
            y_true, y_pred, labels=LABELS, digits=3, zero_division=0
        ),
    }


def main(argv: list[str]) -> None:
    pairs = explode_sentfin(pd.read_csv(Path(argv[0])))
    train, test = split_by_group(pairs, "entity")
    model = WordCountBaseline().fit(train["text"].tolist(), train["label"].tolist())
    result = evaluate(test["label"], model.predict(test["text"].tolist()))
    print(
        f"train {len(train)} pairs, test {len(test)} pairs ({test['entity'].nunique()} unseen entities)"
    )
    print(f"macro-F1 = {result['macro_f1']:.3f}")
    print(result["report"])


if __name__ == "__main__":
    main(sys.argv[1:])
