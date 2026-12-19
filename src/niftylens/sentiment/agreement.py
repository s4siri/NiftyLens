"""Labeller agreement (Cohen's kappa) for the fresh 2025 headline set.

Each labeller fills their own copy of the labelling CSV
(columns: id, headline, company, label, notes, date, url).
Run:  uv run python -m niftylens.sentiment.agreement labels_p1.csv labels_p2.csv

Rules (docs/labelling_guide.md):
- `skip` means "wrong company": a row either of us skipped is dropped before scoring.
- Templated results lines ("... Net Sales at Rs ... Y-o-Y") are easy to agree on,
  so kappa is reported with and without them.
"""

import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

LABELS = ["negative", "neutral", "positive"]
SKIP = "skip"
ALLOWED = [*LABELS, SKIP]
TEMPLATED_PATTERN = "Net Sales at Rs"


def is_templated(headlines: pd.Series) -> pd.Series:
    """True for auto-generated results lines, which all contain TEMPLATED_PATTERN."""
    return headlines.astype("string").str.contains(
        TEMPLATED_PATTERN, case=False, regex=False, na=False
    )


def read_labels(
    path: Path, id_col: str = "id", label_col: str = "label"
) -> pd.DataFrame:
    """One labeller's file -> DataFrame indexed by id, columns label and templated.

    Fails on a missing column, repeated ids, blank labels or unknown labels.
    """
    df = pd.read_csv(path, dtype={id_col: str})
    missing = {id_col, "headline", label_col} - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    if df[id_col].duplicated().any():
        repeated = df.loc[df[id_col].duplicated(), id_col].tolist()[:5]
        raise ValueError(f"{path}: repeated ids {repeated}")

    out = pd.DataFrame(
        {
            "label": df[label_col].astype("string").str.strip().str.lower().to_numpy(),
            "templated": is_templated(df["headline"]).to_numpy(),
        },
        index=df[id_col].str.strip(),
    )
    blank = out["label"].isna() | (out["label"] == "")
    if blank.any():
        ids = out.index[blank].tolist()[:5]
        raise ValueError(f"{path}: {blank.sum()} unlabelled rows, e.g. ids {ids}")
    bad = ~out["label"].isin(ALLOWED)
    if bad.any():
        raise ValueError(
            f"{path}: unknown labels {sorted(out.loc[bad, 'label'].unique())}; "
            f"allowed {ALLOWED}"
        )
    return out


def _scores(a: pd.Series, b: pd.Series) -> dict:
    """Kappa and raw agreement for two aligned label series (NaN if empty)."""
    if len(a) == 0:
        return {"n": 0, "kappa": float("nan"), "raw_agreement": float("nan")}
    return {
        "n": len(a),
        "kappa": float(cohen_kappa_score(a, b, labels=LABELS)),
        "raw_agreement": float((a == b).mean()),
    }


def agreement(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    """Compare two read_labels() results.

    Drops rows that either labeller skipped, then reports kappa, raw agreement
    and a confusion matrix on all remaining rows, and kappa and raw agreement
    without the templated rows.
    """
    if set(a.index) != set(b.index):
        only_a, only_b = set(a.index) - set(b.index), set(b.index) - set(a.index)
        raise ValueError(
            f"id mismatch: {len(only_a)} only in first, {len(only_b)} only in second"
        )
    b = b.reindex(a.index)
    if not a["templated"].equals(b["templated"]):
        raise ValueError("the two files have different headlines for the same ids")

    keep = (a["label"] != SKIP) & (b["label"] != SKIP)
    keep_no_templated = keep & ~a["templated"]

    all_rows = _scores(a.loc[keep, "label"], b.loc[keep, "label"])
    no_tpl = _scores(
        a.loc[keep_no_templated, "label"], b.loc[keep_no_templated, "label"]
    )
    return {
        "n_total": len(a),
        "n_skipped": int((~keep).sum()),
        "n_used": all_rows["n"],
        "kappa": all_rows["kappa"],
        "raw_agreement": all_rows["raw_agreement"],
        "n_used_no_templated": no_tpl["n"],
        "kappa_no_templated": no_tpl["kappa"],
        "raw_agreement_no_templated": no_tpl["raw_agreement"],
        "confusion": pd.DataFrame(
            confusion_matrix(a.loc[keep, "label"], b.loc[keep, "label"], labels=LABELS),
            index=[f"p1_{x}" for x in LABELS],
            columns=[f"p2_{x}" for x in LABELS],
        ),
    }


def main(argv: list[str]) -> None:
    r = agreement(read_labels(Path(argv[0])), read_labels(Path(argv[1])))
    print(f"{r['n_total']} rows, {r['n_skipped']} dropped (skipped by either of us)")
    print(
        f"All rows      : n = {r['n_used']}, kappa = {r['kappa']:.3f}, "
        f"raw agreement = {r['raw_agreement']:.1%}"
    )
    print(
        f"No templated  : n = {r['n_used_no_templated']}, "
        f"kappa = {r['kappa_no_templated']:.3f}, "
        f"raw agreement = {r['raw_agreement_no_templated']:.1%}"
    )
    print(r["confusion"].to_string())


if __name__ == "__main__":
    main(sys.argv[1:])
