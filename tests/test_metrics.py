import pandas as pd
import pytest

from niftylens.stats.metrics import cagr, daily_returns, max_drawdown, sharpe


def test_doubling_over_one_year_is_100_percent_cagr():
    eq = pd.DataFrame({"date": pd.to_datetime(["2020-01-01", "2020-12-31"]),
                       "equity": [100.0, 200.0]})
    assert cagr(eq) == pytest.approx(1.0, abs=0.01)

def test_no_difference_in_initial_and_final_equity_is_0_cagr():
    eq = pd.DataFrame({"date": pd.to_datetime(["2020-01-01" ,"2020-12-31", "2020-11-13"]),
                       "equity": [100.0, 100.0, 50.0]})
    assert cagr(eq) == pytest.approx(0.0, abs=0.01)

def test_max_drawdown():
    eq = pd.DataFrame({"date": pd.to_datetime(["2020-01-01" ,"2020-12-31", "2020-11-13"]),
                        "equity": [100.0, 100.0, 50.0]})
    assert max_drawdown(eq) == pytest.approx(-0.5, abs=0.01)

def test_daily_returns_returns_one_row_less():
    eq = pd.DataFrame({"date": pd.to_datetime(["2020-01-01" ,"2020-12-31", "2020-11-13"]),
                        "equity": [100.0, 100.0, 50.0]})
    assert len(daily_returns(eq)) == 2

def test_sharpe_is_0_when_excess_avg_0():
    equity = pd.DataFrame({
        "date": pd.to_datetime(["2020-01-01", "2020-11-13", "2020-12-31"]),
        "equity": [100, 110, 121]
    })

    riskfree = pd.Series({
        pd.to_datetime("2020-11-13"): 0.09,
        pd.to_datetime("2020-12-31"): 0.11
    })
    assert sharpe(equity, riskfree) == pytest.approx(0)

def test_sharpe_excess_variance_zero():
    equity = pd.DataFrame({
        "date": pd.to_datetime(["2020-01-01", "2020-11-13", "2020-12-31"]),
        "equity": [100, 110, 121]
    })

    riskfree = pd.Series({
        pd.to_datetime("2020-11-13"): 0.09,
        pd.to_datetime("2020-12-31"): 0.09
    })

    with pytest.raises(ValueError):
        sharpe(equity, riskfree)
