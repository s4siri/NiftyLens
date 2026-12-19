import numpy as np
import pandas as pd

from niftylens.backtest.strategies.base import Strategy, check_columns, signal_frame


def rsi(close: pd.Series, window: int) -> pd.Series:
    """Wilder's RSI of one stock's closes in date order: NaN for the first
    `window` days, 50 when prices haven't moved at all."""
    change = close.diff()
    gain = change.clip(lower=0)
    loss = -change.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    avg_loss = loss.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    value = 100 - 100 / (1 + avg_gain / avg_loss)
    return value.mask((avg_gain == 0) & (avg_loss == 0), 50.0)


class RSIStrategy(Strategy):
    """Buy when RSI falls below `lower`, hold until it rises above `upper`."""

    def __init__(self, window: int, lower: float, upper: float):
        if window < 1 or not 0 < lower < upper < 100:
            raise ValueError(
                f"need window >= 1 and 0 < lower < upper < 100, got {window}, {lower}, {upper}"
            )
        self.window = window
        self.lower = lower
        self.upper = upper
        self.name = f"rsi_{window}_{lower}_{upper}"

    def signals(self, prices: pd.DataFrame) -> pd.DataFrame:
        check_columns(prices, ["date", "symbol", "close"])
        prices = prices.sort_values(["symbol", "date"], ignore_index=True)
        value = prices.groupby("symbol")["close"].transform(lambda s: rsi(s, self.window))
        target = pd.Series(np.nan, index=prices.index)
        target = target.mask(value < self.lower, 1.0).mask(value > self.upper, 0.0)
        held = target.groupby(prices["symbol"]).ffill().fillna(0)
        return signal_frame(prices, held)
