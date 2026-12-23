from abc import ABC, abstractmethod

import pandas as pd

SIGNAL_COLUMNS = ["date", "symbol", "signal"]


class Strategy(ABC):
    """Turns daily prices into a signal per stock per day: 1 hold, 0 stay out.

    The signal on day t may use only rows dated t or earlier; the engine
    trades on it at day t+1's open. Prices must already be limited to the
    backtest's universe, because a strategy signals every stock it is given.
    """

    name: str

    @abstractmethod
    def signals(self, prices: pd.DataFrame) -> pd.DataFrame:
        """Return SIGNAL_COLUMNS, sorted by date then symbol, index 0..n-1."""


def check_prices(prices: pd.DataFrame, columns: list[str]) -> None:
    missing = ({"date", "symbol"} | set(columns)) - set(prices.columns)
    if missing:
        raise ValueError(f"prices are missing columns: {sorted(missing)}")
    repeated = prices.duplicated(["date", "symbol"])
    if repeated.any():
        first = prices.loc[repeated].iloc[0]
        raise ValueError(
            f"prices have {repeated.sum()} repeated (date, symbol) rows, "
            f"e.g. {first['symbol']} on {first['date']}"
        )


def signal_frame(prices: pd.DataFrame, signal: pd.Series) -> pd.DataFrame:
    out = prices[["date", "symbol"]].copy()
    out["signal"] = signal.astype("int64")
    return out.sort_values(["date", "symbol"], ignore_index=True)
