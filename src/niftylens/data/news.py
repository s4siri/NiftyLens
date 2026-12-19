"""The interface every news loader follows (see CONVENTIONS.md, section 4)."""

from abc import ABC, abstractmethod
from datetime import date

import pandas as pd

REQUIRED_COLUMNS = ["date", "headline", "source", "category"]


class NewsSource(ABC):
    """A source of dated headlines, read from saved snapshots only.

    load() returns a DataFrame whose first columns are REQUIRED_COLUMNS:
    date (datetime64, the IST calendar date), headline, source (a source id
    from CONVENTIONS.md) and category. Extra columns such as url may follow.
    Rows are sorted by date, with a plain 0 to n-1 index.
    """

    @abstractmethod
    def load(self, start: date, end: date) -> pd.DataFrame:
        """Return the headlines dated from start to end, both days included."""
