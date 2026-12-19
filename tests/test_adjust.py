"""Hand-calculated adjustment cases."""

import pandas as pd
import pytest

from niftylens.data.adjust import adjust_symbol, find_jumps


def prices(closes, volumes=None):
    n = len(closes)
    return pd.DataFrame(
        {
            "date": pd.bdate_range("2020-01-01", periods=n),
            "symbol": "TEST",
            "open": closes,
            "high": closes,
            "low": closes,
            "close": closes,
            "volume": volumes or [1000] * n,
        }
    )


def actions(rows):
    return pd.DataFrame(
        rows,
        columns=["ex_date", "symbol", "action", "share_ratio", "dividend", "purpose"],
    )


def test_split_scales_earlier_prices_and_volume():
    p = prices([100.0, 100.0, 20.0, 20.0])
    a = actions([(p["date"][2], "TEST", "split", 5.0, None, "split 10 to 2")])
    adj, log = adjust_symbol(p, a)
    assert adj["close"].tolist() == pytest.approx([20.0, 20.0, 20.0, 20.0])
    assert adj["volume"].tolist() == [5000, 5000, 1000, 1000]
    assert log["action"].tolist() == ["split"]


def test_bonus_one_for_one_halves_earlier_prices():
    p = prices([200.0, 100.0])
    adj, _ = adjust_symbol(
        p, actions([(p["date"][1], "TEST", "bonus", 2.0, None, "Bonus 1:1")])
    )
    assert adj["close"].tolist() == pytest.approx([100.0, 100.0])


def test_dividend_makes_total_return_correct():
    # Close 100, Rs 5 dividend, stock opens ex-dividend at 95: holder lost nothing.
    p = prices([100.0, 95.0])
    adj, _ = adjust_symbol(
        p, actions([(p["date"][1], "TEST", "dividend", None, 5.0, "Dividend - Rs 5")])
    )
    assert adj["close"].tolist() == pytest.approx([95.0, 95.0])  # 100 * (1 - 5/100)
    assert adj["volume"].tolist() == [1000, 1000]


def test_actions_combine_and_latest_prices_unchanged():
    p = prices([200.0, 100.0, 95.0])
    a = actions(
        [
            (p["date"][1], "TEST", "bonus", 2.0, None, "Bonus 1:1"),
            (p["date"][2], "TEST", "dividend", None, 5.0, "Dividend"),
        ]
    )
    adj, _ = adjust_symbol(p, a)
    assert adj["close"].tolist() == pytest.approx([95.0, 95.0, 95.0])


def test_other_actions_are_logged_not_applied():
    p = prices([100.0, 60.0])
    adj, log = adjust_symbol(
        p, actions([(p["date"][1], "TEST", "other", None, None, "Demerger")])
    )
    assert adj["close"].tolist() == [100.0, 60.0]
    assert "not adjusted" in log.loc[0, "note"]


def test_actions_outside_history_are_ignored():
    p = prices([100.0, 100.0])
    a = actions(
        [
            (pd.Timestamp("2019-01-01"), "TEST", "split", 2.0, None, ""),
            (pd.Timestamp("2030-01-01"), "TEST", "split", 2.0, None, ""),
        ]
    )
    adj, log = adjust_symbol(p, a)
    assert adj["close"].tolist() == [100.0, 100.0] and log.empty


def test_find_jumps_flags_unexplained_split():
    jumps = find_jumps(prices([100.0, 100.0, 20.0]))
    assert len(jumps) == 1 and jumps.loc[0, "close"] == 20.0


def test_split_and_bonus_together():
    # 10 -> 2 split plus 1:1 bonus = 10 shares per old share
    p = prices([1000.0, 100.0])
    adj, _ = adjust_symbol(
        p, actions([(p["date"][1], "TEST", "split+bonus", 10.0, None, "")])
    )
    assert adj["close"].tolist() == pytest.approx([100.0, 100.0])
    assert adj["volume"].tolist() == [10000, 1000]


def test_demerger_factor_estimated_from_ex_date_open():
    # Close 100, the spun-off business is worth ~20, so the stock opens at 80.
    p = prices([100.0, 80.0])
    p.loc[1, "open"] = 80.0
    adj, log = adjust_symbol(
        p, actions([(p["date"][1], "TEST", "demerger", None, None, "Demerger")])
    )
    assert adj["close"].tolist() == pytest.approx([80.0, 80.0])
    assert log.loc[0, "factor"] == pytest.approx(0.8)
    assert "estimated" in log.loc[0, "note"]


def test_demerger_uses_close_when_open_shows_no_drop():
    # Like ADANIENT 2015: NSE's open shows no drop, but the day's close does.
    p = prices([100.0, 20.0])
    p.loc[1, "open"] = 100.0
    adj, log = adjust_symbol(
        p, actions([(p["date"][1], "TEST", "demerger", None, None, "Demerger")])
    )
    assert adj["close"].tolist() == pytest.approx([20.0, 20.0])
    assert "close" in log.loc[0, "note"]


def test_demerger_skipped_when_price_does_not_drop():
    p = prices([100.0, 105.0])
    p.loc[1, "open"] = 101.0
    adj, log = adjust_symbol(
        p, actions([(p["date"][1], "TEST", "demerger", None, None, "Demerger")])
    )
    assert adj["close"].tolist() == [100.0, 105.0]
    assert "skipped" in log.loc[0, "note"]


def test_demerger_uses_bigger_drop_when_open_understates_it():
    # Like ADANIENT 2015: opened 10% down, closed 80% down.
    p = prices([100.0, 20.0])
    p.loc[1, "open"] = 90.0
    adj, log = adjust_symbol(
        p, actions([(p["date"][1], "TEST", "demerger", None, None, "Demerger")])
    )
    assert adj["close"].tolist() == pytest.approx([20.0, 20.0])
    assert "close" in log.loc[0, "note"]
