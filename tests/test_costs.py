import pytest

from niftylens.backtest.costs import COSTS_FILE, CostRates, trade_cost


@pytest.fixture
def rates():
    return CostRates.from_toml(COSTS_FILE)


def test_round_trip_is_about_0_22_percent_before_dp_fee(rates):
    value = 100_000
    total = trade_cost("buy", value, rates) + trade_cost("sell", value, rates)
    pct = (total - rates.dp_fee_per_sell) / value
    assert 0.0021 < pct < 0.0023


def test_stamp_duty_only_on_buy_and_dp_fee_only_on_sell(rates):
    value = 100_000
    buy, sell = trade_cost("buy", value, rates), trade_cost("sell", value, rates)
    assert buy - (sell - rates.dp_fee_per_sell) == pytest.approx(
        value * rates.stamp_duty_buy
    )


def test_multiplier_zero_and_double(rates):
    normal = trade_cost("sell", 50_000, rates)
    assert trade_cost("sell", 50_000, rates, multiplier=0) == 0
    assert trade_cost("sell", 50_000, rates, multiplier=2) == pytest.approx(2 * normal)


def test_zero_value_costs_nothing(rates):
    assert trade_cost("sell", 0, rates) == 0


def test_rejects_bad_input(rates):
    with pytest.raises(ValueError):
        trade_cost("hold", 100, rates)
    with pytest.raises(ValueError):
        trade_cost("buy", -1, rates)
