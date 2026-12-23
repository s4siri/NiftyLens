from abc import ABC, abstractmethod

import numpy as np
import pandas as pd

LABELS = ["negative", "neutral", "positive"]
TIE_TOLERANCE = 1e-9


class SentimentModel(ABC):
    """Scores headlines for the company each one is judged about (its target).

    A model implements _predict_proba; callers use predict_proba and predict,
    which check its output.
    """

    name: str

    @abstractmethod
    def _predict_proba(self, headlines: list[str], targets: list[str]) -> pd.DataFrame:
        """One row per headline, columns LABELS, each row summing to 1."""

    def predict_proba(self, headlines: list[str], targets: list[str]) -> pd.DataFrame:
        headlines, targets = list(headlines), list(targets)
        if len(headlines) != len(targets):
            raise ValueError(f"{len(headlines)} headlines but {len(targets)} targets")
        if not headlines:
            return pd.DataFrame(columns=LABELS, dtype=float)
        probs = self._predict_proba(headlines, targets)
        check_probabilities(probs, len(headlines), self.name)
        return probs.reset_index(drop=True)

    def predict(self, headlines: list[str], targets: list[str]) -> pd.Series:
        """The most likely label per headline; a tie for the top counts as neutral."""
        probs = self.predict_proba(headlines, targets)
        tied = probs.ge(probs.max(axis=1) - TIE_TOLERANCE, axis=0).sum(axis=1) > 1
        labels = probs.idxmax(axis=1).where(~tied, "neutral")
        return labels.rename("label").astype(object)


def check_probabilities(probs: pd.DataFrame, rows: int, name: str) -> None:
    if list(probs.columns) != LABELS:
        raise ValueError(f"{name} returned columns {list(probs.columns)}, expected {LABELS}")
    if len(probs) != rows:
        raise ValueError(f"{name} returned {len(probs)} rows for {rows} headlines")
    values = probs.to_numpy(dtype=float)
    if np.isnan(values).any() or (values < 0).any() or (values > 1).any():
        raise ValueError(f"{name} returned probabilities outside 0 to 1")
    if not np.allclose(values.sum(axis=1), 1, atol=1e-6):
        raise ValueError(f"{name} returned rows that don't sum to 1")
