from datetime import date

import pandas as pd
import pytest

from niftylens.data import benchmark


def test_parse_tri_records_sorts_and_parses():
    records = [
        {"Date": "05 Jan 2015", "TotalReturnsIndex": "11,000.50"},
        {"Date": "02 Jan 2015", "TotalReturnsIndex": "10,900.00"},
    ]
    df = benchmark.parse_tri_records(records)
    assert df["date"].tolist() == [
        pd.Timestamp("2015-01-02"),
        pd.Timestamp("2015-01-05"),
    ]
    assert df["close"].tolist() == [10900.0, 11000.5]


def test_daily_risk_free_falls_back_to_fixed_rate(tmp_path, monkeypatch):
    monkeypatch.setattr(benchmark, "SNAPSHOTS", tmp_path)
    rf = benchmark.daily_risk_free(pd.bdate_range("2020-01-01", periods=3))
    rate = benchmark._read_config()["risk_free"]["fixed_annual_rate"]
    assert rf.iloc[0] == pytest.approx((1 + rate) ** (1 / 252) - 1)


def test_daily_risk_free_uses_last_known_yield(tmp_path, monkeypatch):
    pytest.importorskip("pyarrow")
    monkeypatch.setattr(benchmark, "SNAPSHOTS", tmp_path)
    folder = tmp_path / "rbi" / "2026-12-11"
    folder.mkdir(parents=True)
    tb = pd.DataFrame(
        {"date": pd.to_datetime(["2020-01-01", "2020-01-08"]), "yield": [0.05, 0.04]}
    )
    tb.to_parquet(folder / "tbill_91d.parquet")
    rf = benchmark.daily_risk_free(pd.to_datetime(["2020-01-03", "2020-01-08"]))
    assert rf.iloc[0] == pytest.approx(
        1.05 ** (1 / 252) - 1
    )  # yield published before 3 Jan
    assert rf.iloc[1] == pytest.approx(1.04 ** (1 / 252) - 1)


def test_download_tri_uses_jugaad_records_and_saves(tmp_path, monkeypatch):
    pytest.importorskip("pyarrow")
    monkeypatch.setattr(benchmark, "SNAPSHOTS", tmp_path)
    records = [
        {
            "Index Name": "Nifty 50",
            "Date": "02 Jan 2015",
            "TotalReturnsIndex": "10,900",
        },
        {
            "Index Name": "Nifty 50",
            "Date": "01 Jan 2015",
            "TotalReturnsIndex": "10,850",
        },
    ]
    monkeypatch.setattr(benchmark, "_fetch_tri_records", lambda *a: records)
    path = benchmark.download_tri(date(2015, 1, 1), date(2015, 1, 2), "NIFTY 50")
    df = pd.read_parquet(path)
    assert df["close"].tolist() == [10850.0, 10900.0]


def test_parse_tri_records_unknown_fields_fail_clearly():
    with pytest.raises(ValueError, match="TRI fields"):
        benchmark.parse_tri_records([{"Day": "02 Jan 2015", "Level": "1"}])
