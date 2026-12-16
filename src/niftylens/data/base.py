from abc import ABC, abstractmethod
from datetime import date

import pandas as pd


class DataSource(ABC):
    """
    A source of daily stock prices (e.g. NSE bhavcopy, Angel One).

    Every subclass must implement load(), which reads saved snapshots
    (never a live website) and returns a DataFrame with these columns,
    in this order:
        date, symbol, open, high, low, close, volume
    """

    @abstractmethod
    def load(self, start: date, end: date, *, symbols: list[str]) -> pd.DataFrame:
        """
        Return daily prices for the given symbols from start to end,
        both days included, sorted by date then symbol.
        """

        return ...
