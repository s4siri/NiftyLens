import numpy as np
import pandas as pd
import pytest

from niftylens.backtest.strategies.base import SIGNAL_COLUMNS, Strategy
from niftylens.backtest.strategies.buy_and_hold import BuyAndHold
from niftylens.backtest.strategies.ma_crossover import MovingAverageCrossover
from niftylens.backtest.strategies.rsi import RSIStrategy, rsi

SCRAMBLED_COLUMNS = ["open", "high", "low", "close", "volume"]


STRATEGIES = [BuyAndHold(), MovingAverageCrossover(3, 5), RSIStrategy(3, 30, 70)]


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
    prices = make_prices(closes)
    prices["volume"] = rng.integers(100, 10_000, size=len(prices))
    return prices


def signals_of(strategy, prices, symbol) -> list[int]:
    out = strategy.signals(prices)
    return out.loc[out["symbol"] == symbol, "signal"].tolist()


def assert_no_lookahead(strategy: Strategy, prices: pd.DataFrame, seed: int = 1) -> None:
    """For every cut-off day, scrambling all later prices and volumes must not
    change any signal up to and including that day."""
    rng = np.random.default_rng(seed)
    full = strategy.signals(prices)
    for cut in sorted(prices["date"].unique())[:-1]:
        edited = prices.astype({column: "float64" for column in SCRAMBLED_COLUMNS})
        later = edited["date"] > cut
        edited.loc[later, SCRAMBLED_COLUMNS] = rng.uniform(
            1, 1000, size=(later.sum(), len(SCRAMBLED_COLUMNS))
        )
        again = strategy.signals(edited)
        pd.testing.assert_frame_equal(
            full[full["date"] <= cut].reset_index(drop=True),
            again[again["date"] <= cut].reset_index(drop=True),
        )


class PeeksAtTomorrow(Strategy):
    def __init__(self, column: str):
        self.column = column
        self.name = f"cheat_{column}"

    def signals(self, prices):
        prices = prices.sort_values(["symbol", "date"], ignore_index=True)
        tomorrow = prices.groupby("symbol")[self.column].shift(-1)
        out = prices[["date", "symbol"]].copy()
        out["signal"] = (tomorrow > prices[self.column]).astype("int64")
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
    for strategy in STRATEGIES:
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


@pytest.mark.parametrize("strategy", STRATEGIES, ids=lambda s: s.name)
def test_repeated_rows_are_refused(strategy):
    prices = random_prices()
    doubled = pd.concat([prices, prices.iloc[[5]]], ignore_index=True)
    with pytest.raises(ValueError, match="repeated"):
        strategy.signals(doubled)


@pytest.mark.parametrize("strategy", STRATEGIES, ids=lambda s: s.name)
def test_no_lookahead(strategy):
    assert_no_lookahead(strategy, random_prices())


@pytest.mark.parametrize("column", ["close", "volume"])
def test_lookahead_check_catches_a_cheat(column):
    with pytest.raises(AssertionError):
        assert_no_lookahead(PeeksAtTomorrow(column), random_prices())


def test_rsi_matches_hand_calculation():
    values = rsi(pd.Series([10.0, 12, 11, 13, 13, 9]), 2)
    assert values[:2].isna().all()
    assert values[2:].round(3).tolist() == [66.667, 85.714, 85.714, 15.385]


def test_rsi_extremes():
    assert rsi(pd.Series([1.0, 2, 3, 4]), 2).tolist()[2:] == [100.0, 100.0]
    assert rsi(pd.Series([4.0, 3, 2, 1]), 2).tolist()[2:] == [0.0, 0.0]
    assert rsi(pd.Series([5.0, 5, 5, 5]), 2).tolist()[2:] == [50.0, 50.0]


def test_rsi_strategy_enters_holds_and_exits():
    prices = make_prices({"AAA": [10, 9, 8, 9, 10, 11, 12, 11]})
    assert signals_of(RSIStrategy(2, 30, 70), prices, "AAA") == [0, 0, 1, 1, 0, 0, 0, 0]


def test_rsi_flat_prices_never_trade():
    prices = make_prices({"AAA": [5, 5, 5, 5, 5, 5]})
    assert signals_of(RSIStrategy(2, 30, 70), prices, "AAA") == [0] * 6


def test_rsi_holding_never_leaks_into_the_next_stock():
    prices = make_prices({"AAA": [10, 9, 8, 9], "BBB": [5, 5, 5, 5]})
    strategy = RSIStrategy(2, 30, 70)
    shuffled = prices.sample(frac=1, random_state=0)
    assert signals_of(strategy, shuffled, "AAA") == [0, 0, 1, 1]
    assert signals_of(strategy, shuffled, "BBB") == [0, 0, 0, 0]


@pytest.mark.parametrize(
    "window, lower, upper", [(0, 30, 70), (14, 70, 30), (14, 0, 70), (14, 30, 100)]
)
def test_rsi_bad_parameters_raise(window, lower, upper):
    with pytest.raises(ValueError):
        RSIStrategy(window, lower, upper)
