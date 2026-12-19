import pandas as pd

from niftylens.backtest.strategies.base import Strategy, check_columns, signal_frame


class MovingAverageCrossover(Strategy):
    """Hold while the short moving average of close is above the long one."""

    def __init__(self, short: int, long: int):
        if not 1 <= short < long:
            raise ValueError(f"need 1 <= short < long, got short={short}, long={long}")
        self.short = short
        self.long = long
        self.name = f"ma_crossover_{short}_{long}"

    def signals(self, prices: pd.DataFrame) -> pd.DataFrame:
        check_columns(prices, ["date", "symbol", "close"])
        prices = prices.sort_values(["symbol", "date"], ignore_index=True)
        close = prices.groupby("symbol")["close"]
        short_ma = close.transform(lambda s: s.rolling(self.short).mean())
        long_ma = close.transform(lambda s: s.rolling(self.long).mean())
        return signal_frame(prices, short_ma > long_ma)
