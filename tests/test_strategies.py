import numpy as np
import pandas as pd
import pytest

from niftylens.backtest.strategies.base import SIGNAL_COLUMNS, Strategy
from niftylens.backtest.strategies.buy_and_hold import BuyAndHold
from niftylens.backtest.strategies.ma_crossover import MovingAverageCrossover

PRICE_COLUMNS = ["open", "high", "low", "close"]


def make_prices(closes: dict[str, list[float]], start: str = "2024-01-01") -> pd.DataFrame:
    frames = []
    for symbol, values in closes.items():
        frame = pd.DataFrame(
            {"date": pd.bdate_range(start, periods=len(values)), "symbol": symbol, "close": values}
        )
        frames.append(frame)
    prices = pd.concat(frames, ignore_index=True)
    prices["open"] = prices["close"]
    prices["high"] = prices["close"]
    prices["low"] = prices["close"]
    prices["volume"] = 1000
    return prices[["date", "symbol", "open", "high", "low", "close", "volume"]]


def random_prices(symbols=("AAA", "BBB"), days=40, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    closes = {s: list(100 * np.cumprod(1 + rng.normal(0, 0.02, days))) for s in symbols}
    return make_prices(closes)


def signals_of(strategy, prices, symbol) -> list[int]:
    out = strategy.signals(prices)
    return out.loc[out["symbol"] == symbol, "signal"].tolist()


def assert_no_lookahead(strategy: Strategy, prices: pd.DataFrame, seed: int = 1) -> None:
    """For every cut-off day, scrambling all later prices must not change any
    signal up to and including that day."""
    rng = np.random.default_rng(seed)
    full = strategy.signals(prices)
    for cut in sorted(prices["date"].unique())[:-1]:
        edited = prices.copy()
        later = edited["date"] > cut
        edited.loc[later, PRICE_COLUMNS] = rng.uniform(1, 1000, size=(later.sum(), 4))
        again = strategy.signals(edited)
        pd.testing.assert_frame_equal(
            full[full["date"] <= cut].reset_index(drop=True),
            again[again["date"] <= cut].reset_index(drop=True),
        )


class PeeksAtTomorrow(Strategy):
    name = "cheat"

    def signals(self, prices):
        prices = prices.sort_values(["symbol", "date"], ignore_index=True)
        tomorrow = prices.groupby("symbol")["close"].shift(-1)
        out = prices[["date", "symbol"]].copy()
        out["signal"] = (tomorrow > prices["close"]).astype("int64")
        return out.sort_values(["date", "symbol"], ignore_index=True)


def test_ma_crossover_matches_hand_calculation():
    prices = make_prices({"AAA": [10, 12, 11, 15, 14, 9]})
    assert signals_of(MovingAverageCrossover(2, 3), prices, "AAA") == [0, 0, 1, 1, 1, 0]


def test_equal_averages_mean_stay_out():
    prices = make_prices({"AAA": [10, 10, 10, 10, 10]})
    assert signals_of(MovingAverageCrossover(2, 3), prices, "AAA") == [0, 0, 0, 0, 0]


def test_stocks_never_mix_even_when_rows_are_shuffled():
    prices = make_prices({"AAA": [10, 12, 11, 15, 14, 9], "BBB": [1, 2, 3, 4, 5, 6]})
    shuffled = prices.sample(frac=1, random_state=0)
    strategy = MovingAverageCrossover(2, 3)
    assert signals_of(strategy, shuffled, "AAA") == [0, 0, 1, 1, 1, 0]
    assert signals_of(strategy, shuffled, "BBB") == [0, 0, 1, 1, 1, 1]


def test_output_shape():
    prices = random_prices()
    for strategy in [BuyAndHold(), MovingAverageCrossover(3, 5)]:
        out = strategy.signals(prices.sample(frac=1, random_state=0))
        assert list(out.columns) == SIGNAL_COLUMNS
        assert len(out) == len(prices)
        assert out.index.tolist() == list(range(len(out)))
        assert out.equals(out.sort_values(["date", "symbol"], ignore_index=True))
        assert out["signal"].dtype == "int64"
        assert set(out["signal"]) <= {0, 1}


def test_buy_and_hold_always_holds():
    out = BuyAndHold().signals(random_prices())
    assert (out["signal"] == 1).all()


@pytest.mark.parametrize("short, long", [(3, 3), (5, 2), (0, 2)])
def test_bad_windows_raise(short, long):
    with pytest.raises(ValueError):
        MovingAverageCrossover(short, long)


def test_missing_close_raises():
    prices = random_prices().drop(columns="close")
    with pytest.raises(ValueError, match="close"):
        MovingAverageCrossover(3, 5).signals(prices)


@pytest.mark.parametrize("strategy", [BuyAndHold(), MovingAverageCrossover(3, 5)])
def test_no_lookahead(strategy):
    assert_no_lookahead(strategy, random_prices())


def test_lookahead_check_catches_a_cheat():
    with pytest.raises(AssertionError):
        assert_no_lookahead(PeeksAtTomorrow(), random_prices())
