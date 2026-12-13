"""Labeller agreement (Cohen's kappa) for the fresh 2025 headline set.

Each labeller fills their own copy of the labelling CSV (columns: id, label, ...).
Run:  uv run python -m niftylens.sentiment.agreement labels_p1.csv labels_p2.csv
"""

import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

LABELS = ["negative", "neutral", "positive"]


def read_labels(path: Path, id_col: str = "id", label_col: str = "label") -> pd.Series:
    """One labeller's file -> labels indexed by id. Fails on blanks or unknown labels."""
    df = pd.read_csv(path, dtype={id_col: str})
    labels = df.set_index(id_col)[label_col].astype("string").str.strip().str.lower()
    if labels.index.duplicated().any():
        raise ValueError(
            f"{path}: repeated ids {labels.index[labels.index.duplicated()].tolist()[:5]}"
        )
    blank = labels.isna() | (labels == "")
    if blank.any():
        raise ValueError(
            f"{path}: {blank.sum()} unlabelled rows, e.g. ids {labels.index[blank].tolist()[:5]}"
        )
    bad = ~labels.isin(LABELS)
    if bad.any():
        raise ValueError(
            f"{path}: unknown labels {sorted(labels[bad].unique())}; allowed {LABELS}"
        )
    return labels


def agreement(a: pd.Series, b: pd.Series) -> dict:
    """Cohen's kappa, raw agreement and confusion matrix on the shared ids."""
    if set(a.index) != set(b.index):
        only_a, only_b = set(a.index) - set(b.index), set(b.index) - set(a.index)
        raise ValueError(
            f"id mismatch: {len(only_a)} only in first, {len(only_b)} only in second"
        )
    b = b.reindex(a.index)
    return {
        "n": len(a),
        "kappa": cohen_kappa_score(a, b, labels=LABELS),
        "raw_agreement": float((a == b).mean()),
        "confusion": pd.DataFrame(
            confusion_matrix(a, b, labels=LABELS),
            index=[f"p1_{x}" for x in LABELS],
            columns=[f"p2_{x}" for x in LABELS],
        ),
    }


def main(argv: list[str]) -> None:
    result = agreement(read_labels(Path(argv[0])), read_labels(Path(argv[1])))
    print(
        f"n = {result['n']}, Cohen's kappa = {result['kappa']:.3f}, raw agreement = {result['raw_agreement']:.1%}"
    )
    print(result["confusion"].to_string())


if __name__ == "__main__":
    main(sys.argv[1:])
