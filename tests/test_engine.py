import pandas as pd
import pytest

from niftylens.backtest.engine import (
    BacktestConfig,
    check_universe_dates,
    run_backtest,
)

EQUITY_COLUMNS = [
    "date",
    "cash",
    "holdings_value",
    "dead_cash",
    "equity",
    "n_positions",
]

TRADE_COLUMNS = [
    "date",
    "symbol",
    "side",
    "shares",
    "price",
    "value",
    "cost",
    "reason",
]

def test_buy_signal_executes_at_next_day_open():
    prices = pd.DataFrame({
        "date": pd.to_datetime([
            "2025-01-01",
            "2025-01-02",
            "2025-01-03",
            "2025-01-04",
        ]),
        "symbol": ["ABC"] * 4,
        "open": [99, 102, 103, 105],
        "high": [100, 104, 103, 110],
        "low": [99, 102, 101, 105],
        "close": [100, 104, 101, 110],
        "volume": [10000] * 4,
    })

    signals = pd.DataFrame({
        "date": pd.to_datetime([
            "2025-01-01",
            "2025-01-02",
            "2025-01-03",
            "2025-01-04",
        ]),
        "symbol": ["ABC"] * 4,
        "signal": [1, 1, 1, 1],
    })

    config = BacktestConfig(
        starting_capital=100000,
        n_slices=1,
        cost_multiplier=0,
        risk_free=pd.Series(dtype=float),
    )

    result = run_backtest(prices, signals, config)

    expected_equity = [
        100000,
        101960,
        99020,
        107840,
    ]

    assert result.equity["equity"].tolist() == pytest.approx(
        expected_equity,
        abs=0.01,
    )

    assert result.equity.columns.tolist() == EQUITY_COLUMNS

    assert result.equity["cash"].tolist() == pytest.approx(
        [100000, 40, 40, 40],
        abs=0.01,
    )

    assert result.equity["holdings_value"].tolist() == pytest.approx(
        [0, 101920, 98980, 107800],
        abs=0.01,
    )

    print(result.equity["holdings_value"].tolist())
    print(result.trades)

    assert result.equity["n_positions"].tolist() == [0, 1, 1, 1]

    assert len(result.trades) == 1

    trade = result.trades.iloc[0]
    assert trade["side"] == "buy"
    assert trade["shares"] == 980
    assert trade["price"] == 102





def test_transaction_costs_and_next_day_execution():
    prices = pd.DataFrame({
        "date": pd.to_datetime([
            "2025-01-01",
            "2025-01-02",
            "2025-01-03",
        ]),
        "symbol": ["ABC"] * 3,
        "open": [198, 200, 205],
        "high": [200, 210, 207],
        "low": [198, 200, 205],
        "close": [200, 210, 207],
        "volume": [10000] * 3,
    })

    signals = pd.DataFrame({
        "date": pd.to_datetime([
            "2025-01-01",
            "2025-01-02",
            "2025-01-03",
        ]),
        "symbol": ["ABC"] * 3,
        "signal": [1, 0, 0],
    })

    config = BacktestConfig(
        starting_capital=100000,
        n_slices=1,
        cost_multiplier=1,
        risk_free=pd.Series(dtype=float),
    )

    result = run_backtest(prices, signals, config)

    expected_equity = [
        100000,
        104871.50,
        102255.04,
    ]

    assert result.equity["equity"].tolist() == pytest.approx(
        expected_equity,
        abs=0.01,
    )

    assert result.equity.columns.tolist() == EQUITY_COLUMNS
    assert result.trades.columns.tolist() == TRADE_COLUMNS

    assert len(result.trades) == 2

    buy = result.trades.iloc[0]
    sell = result.trades.iloc[1]

    assert buy["side"] == "buy"
    assert buy["shares"] == 499
    assert buy["price"] == 200

    assert sell["side"] == "sell"
    assert sell["shares"] == 499
    assert sell["price"] == 205

    assert result.trades["cost"].sum() == pytest.approx(
        239.96,
        abs=0.01,
    )


def _panel(rows):
    """rows: (date, symbol, open, close). Builds a price frame."""
    frame = pd.DataFrame(rows, columns=["date", "symbol", "open", "close"])
    frame["date"] = pd.to_datetime(frame["date"])
    frame["high"] = frame[["open", "close"]].max(axis=1)
    frame["low"] = frame[["open", "close"]].min(axis=1)
    frame["volume"] = 10000
    return frame


def _always_hold(prices):
    out = prices[["date", "symbol"]].copy()
    out["signal"] = 1
    return out


def test_a_series_ending_early_is_sold_at_its_last_close():
    prices = _panel(
        [("2025-01-01", "AAA", 100, 100), ("2025-01-01", "BBB", 100, 100),
         ("2025-01-02", "AAA", 100, 100), ("2025-01-02", "BBB", 100, 110),
         ("2025-01-03", "AAA", 100, 100),
         ("2025-01-04", "AAA", 100, 100)]
    )
    config = BacktestConfig(
        starting_capital=200000, n_slices=2, cost_multiplier=0,
        risk_free=pd.Series(dtype=float),
    )
    result = run_backtest(prices, _always_hold(prices), config)

    exits = result.trades[result.trades["reason"] == "delisted"]
    assert len(exits) == 1
    assert exits.iloc[0]["symbol"] == "BBB"
    assert exits.iloc[0]["price"] == 110  # its last close, not its open

    # BBB's slice is retired into dead_cash and never redeployed.
    assert result.equity["dead_cash"].tolist() == pytest.approx(
        [0, 110000, 110000, 110000], abs=0.01
    )
    assert result.equity["n_positions"].tolist() == [0, 1, 1, 1]
    assert result.equity["equity"].tolist() == pytest.approx(
        [200000, 210000, 210000, 210000], abs=0.01
    )


def test_the_panels_own_last_day_is_not_a_delisting():
    prices = _panel(
        [("2025-01-01", "AAA", 100, 100), ("2025-01-02", "AAA", 100, 100)]
    )
    config = BacktestConfig(
        starting_capital=100000, n_slices=1, cost_multiplier=0,
        risk_free=pd.Series(dtype=float),
    )
    result = run_backtest(prices, _always_hold(prices), config)
    assert (result.trades["reason"] == "delisted").sum() == 0
    assert result.equity["dead_cash"].tolist() == [0, 0]


def test_a_gap_is_held_through_and_valued_at_the_last_known_close():
    prices = _panel(
        [("2025-01-01", "AAA", 100, 100),
         ("2025-01-02", "AAA", 100, 120),
         ("2025-01-04", "AAA", 100, 130)]
    )
    config = BacktestConfig(
        starting_capital=100000, n_slices=1, cost_multiplier=0,
        risk_free=pd.Series(dtype=float),
    )
    signals = _always_hold(prices)
    # Day 3 exists for another stock but not for AAA.
    prices = pd.concat(
        [prices, _panel([("2025-01-03", "ZZZ", 50, 50)])], ignore_index=True
    )
    signals = pd.concat(
        [signals, pd.DataFrame({"date": pd.to_datetime(["2025-01-03"]),
                                "symbol": ["ZZZ"], "signal": [0]})],
        ignore_index=True,
    )
    result = run_backtest(prices, signals, config)

    # One buy only: no sell-and-rebuy around the gap.
    assert (result.trades["symbol"] == "AAA").sum() == 1
    held = result.equity.loc[2]
    assert held["n_positions"] == 1
    assert held["holdings_value"] == pytest.approx(1000 * 120, abs=0.01)


def test_cash_earns_the_daily_rate():
    prices = _panel(
        [("2025-01-01", "AAA", 100, 100),
         ("2025-01-02", "AAA", 100, 100),
         ("2025-01-03", "AAA", 100, 100)]
    )
    signals = _always_hold(prices)
    signals["signal"] = 0
    rate = pd.Series(0.001, index=pd.to_datetime(prices["date"].unique()))
    config = BacktestConfig(
        starting_capital=100000, n_slices=1, cost_multiplier=0, risk_free=rate
    )
    result = run_backtest(prices, signals, config)
    assert result.equity["equity"].iloc[-1] == pytest.approx(
        100000 * 1.001**3, abs=0.01
    )


def test_repeated_price_rows_are_refused():
    prices = _panel(
        [("2025-01-01", "AAA", 100, 100), ("2025-01-01", "AAA", 100, 100)]
    )
    config = BacktestConfig(starting_capital=100000, n_slices=1)
    with pytest.raises(ValueError, match="repeated"):
        run_backtest(prices, _always_hold(prices), config)


def test_universe_guard_catches_a_late_start():
    prices = _panel(
        [("2025-01-01", "AAA", 100, 100),
         ("2025-01-02", "AAA", 100, 100), ("2025-01-02", "BBB", 100, 100)]
    )
    with pytest.raises(ValueError, match="missed rename"):
        check_universe_dates(prices, ["AAA", "BBB"], may_end_early=[])


def test_universe_guard_allows_only_listed_early_endings():
    prices = _panel(
        [("2025-01-01", "AAA", 100, 100), ("2025-01-01", "BBB", 100, 100),
         ("2025-01-02", "AAA", 100, 100)]
    )
    with pytest.raises(ValueError, match="may_end_early"):
        check_universe_dates(prices, ["AAA", "BBB"], may_end_early=[])

    span = check_universe_dates(prices, ["AAA", "BBB"], may_end_early=["BBB"])
    assert span.columns.tolist() == ["symbol", "first_date", "last_date"]
    assert len(span) == 2


def test_universe_guard_allows_a_late_start_only_when_asked():
    prices = _panel(
        [("2025-01-01", "AAA", 100, 100),
         ("2025-01-02", "AAA", 100, 100), ("2025-01-02", "BBB", 100, 100)]
    )
    span = check_universe_dates(
        prices, ["AAA", "BBB"], may_end_early=[], allow_late_start=True
    )
    assert span.set_index("symbol")["first_date"].to_dict() == {
        "AAA": pd.Timestamp("2025-01-01"),
        "BBB": pd.Timestamp("2025-01-02"),
    }


def test_a_late_starter_waits_in_cash_then_is_bought_the_day_after_it_lists():
    prices = _panel(
        [("2025-01-01", "AAA", 100, 100),
         ("2025-01-02", "AAA", 100, 100),
         ("2025-01-03", "AAA", 100, 100), ("2025-01-03", "BBB", 50, 50),
         ("2025-01-04", "AAA", 100, 100), ("2025-01-04", "BBB", 40, 60)]
    )
    signals = _always_hold(prices)
    signals.loc[signals["symbol"] == "AAA", "signal"] = 0
    rate = pd.Series(0.001, index=pd.to_datetime(prices["date"].unique()))
    config = BacktestConfig(
        starting_capital=200000, n_slices=2, cost_multiplier=0, risk_free=rate
    )
    result = run_backtest(prices, signals, config)

    assert result.trades[["date", "symbol", "side", "price"]].values.tolist() == [
        [pd.Timestamp("2025-01-04"), "BBB", "buy", 40]
    ]
    # BBB's slice earned three days of interest while it waited:
    # 100000 * 1.001**3 buys 2507 shares at 40, not 2500.
    assert result.trades.iloc[0]["shares"] == 2507
    slice_ = 100000
    assert result.equity["equity"].tolist() == pytest.approx(
        [
            2 * slice_ * 1.001,
            2 * slice_ * 1.001**2,
            2 * slice_ * 1.001**3,
            slice_ * 1.001**4 + (slice_ * 1.001**3 - 2507 * 40) * 1.001 + 2507 * 60,
        ],
        abs=0.01,
    )


def test_a_signal_before_a_stock_lists_waits_for_its_first_open():
    prices = _panel(
        [("2025-01-01", "AAA", 100, 100),
         ("2025-01-02", "AAA", 100, 100),
         ("2025-01-03", "AAA", 100, 100), ("2025-01-03", "BBB", 50, 55)]
    )
    signals = pd.DataFrame(
        {
            "date": pd.to_datetime(["2025-01-01", "2025-01-02"]),
            "symbol": ["BBB", "BBB"],
            "signal": [1, 1],
        }
    )
    config = BacktestConfig(
        starting_capital=200000, n_slices=2, cost_multiplier=0,
        risk_free=pd.Series(dtype=float),
    )
    result = run_backtest(prices, signals, config)
    assert result.trades[["date", "symbol", "price", "shares"]].values.tolist() == [
        [pd.Timestamp("2025-01-03"), "BBB", 50, 2000]
    ]
