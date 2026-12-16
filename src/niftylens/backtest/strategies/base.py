from abc import ABC, abstractmethod

import pandas as pd

SIGNAL_COLUMNS = ["date", "symbol", "signal"]


class Strategy(ABC):
    """Turns daily prices into a signal per stock per day: 1 hold, 0 stay out.

    The signal on day t may use only rows dated t or earlier; the engine
    trades on it at day t+1's open.
    """

    name: str

    @abstractmethod
    def signals(self, prices: pd.DataFrame) -> pd.DataFrame:
        """Return SIGNAL_COLUMNS, sorted by date then symbol, index 0..n-1."""


def check_columns(prices: pd.DataFrame, columns: list[str]) -> None:
    missing = set(columns) - set(prices.columns)
    if missing:
        raise ValueError(f"prices are missing columns: {sorted(missing)}")


def signal_frame(prices: pd.DataFrame, signal: pd.Series) -> pd.DataFrame:
    out = prices[["date", "symbol"]].copy()
    out["signal"] = signal.astype("int64")
    return out.sort_values(["date", "symbol"], ignore_index=True)
