import pandas as pd

from niftylens.backtest.strategies.base import Strategy, check_prices, signal_frame


class BuyAndHold(Strategy):
    name = "buy_and_hold"

    def signals(self, prices: pd.DataFrame) -> pd.DataFrame:
        check_prices(prices, ["date", "symbol"])
        return signal_frame(prices, pd.Series(1, index=prices.index))
