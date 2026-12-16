"""Tests for the NSE bhavcopy downloader pieces and the price loader.

All data is made up inside the tests: no internet and no real data/ folder,
so they run the same on a laptop and in CI.
"""

from datetime import date

import pandas as pd
import pytest

from niftylens.data import nse_bhavcopy
from niftylens.data.nse_bhavcopy import (
    COLUMNS,
    NseBhavcopySource,
    clean_day,
    fetch_day,
    newest_folder,
    rename_symbols,
)


def old_format(dates, symbols=("NTPC", "NTPC"), series=("EQ", "N5")):
    """A tiny bhavcopy in NSE's old format (used until July 2024)."""
    n = len(symbols)
    return pd.DataFrame(
        {
            "SYMBOL": list(symbols),
            "SERIES": list(series),
            "OPEN": [165.0, 1162.0][:n],
            "HIGH": [166.0, 1165.0][:n],
            "LOW": [164.0, 1160.0][:n],
            "CLOSE": [165.5, 1163.0][:n],
            "TOTTRDQTY": [100, 2][:n],
            "TIMESTAMP": list(dates),
        }
    )


# ---------- clean_day ----------


def test_clean_day_old_format_keeps_only_eq_and_renames():
    out = clean_day(old_format(["02-JAN-2017", "02-JAN-2017"]))
    assert list(out.columns) == COLUMNS
    assert len(out) == 1  # the N5 bond row is dropped
    assert out.loc[0, "symbol"] == "NTPC"
    assert out.loc[0, "close"] == 165.5
    assert out.loc[0, "volume"] == 100
    assert out.loc[0, "date"] == pd.Timestamp("2017-01-02")


def test_clean_day_old_format_two_digit_year():
    out = clean_day(old_format(["13-Jul-20", "13-Jul-20"]))
    assert out.loc[0, "date"] == pd.Timestamp("2020-07-13")


def test_clean_day_new_format():
    raw = pd.DataFrame(
        {
            "TradDt": ["2026-12-02", "2026-12-02"],
            "TckrSymb": ["NTPC", "NTPC"],
            "SctySrs": ["EQ", "N7"],
            "OpnPric": [327.45, 1300.0],
            "HghPric": [330.0, 1301.0],
            "LwPric": [324.0, 1299.0],
            "ClsPric": [325.0, 1300.5],
            "TtlTradgVol": [11905528, 5],
            "ISIN": ["INE733E01010", "INE733E07JP6"],
        }
    )
    out = clean_day(raw)
    assert list(out.columns) == COLUMNS
    assert len(out) == 1
    assert out.loc[0, "date"] == pd.Timestamp("2026-12-02")
    assert out.loc[0, "close"] == 325.0


def test_clean_day_strips_spaces_in_symbol_and_series():
    out = clean_day(old_format(["02-JAN-2017"], symbols=[" NTPC "], series=[" EQ"]))
    assert out["symbol"].tolist() == ["NTPC"]


def test_clean_day_bad_date_fails_loudly():
    with pytest.raises(ValueError):
        clean_day(old_format(["2017/01/02", "2017/01/02"]))


# ---------- rename_symbols ----------


def test_rename_symbols_changes_old_and_keeps_others():
    df = pd.DataFrame({"symbol": ["SSLT", "TCS", "VEDL"]})
    out = rename_symbols(df, {"SSLT": "VEDL"})
    assert out["symbol"].tolist() == ["VEDL", "TCS", "VEDL"]
    assert df["symbol"].tolist() == ["SSLT", "TCS", "VEDL"]  # input not modified


# ---------- fetch_day (cache behaviour, no internet) ----------


def test_fetch_day_reads_cache_without_downloading(tmp_path, monkeypatch):
    old_format(["02-JAN-2017", "02-JAN-2017"]).to_csv(
        tmp_path / "2017-01-02.csv", index=False
    )

    def no_download(*args, **kwargs):
        raise AssertionError("should not download a cached day")

    monkeypatch.setattr(nse_bhavcopy, "bhavcopy_save", no_download)
    raw = fetch_day(date(2017, 1, 2), tmp_path)
    assert len(raw) == 2


def test_fetch_day_failure_returns_none_and_caches_nothing(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise ConnectionError("offline")

    monkeypatch.setattr(nse_bhavcopy, "bhavcopy_save", fail)
    assert fetch_day(date(2019, 7, 3), tmp_path) is None
    assert not (tmp_path / "2019-07-03.csv").exists()


# ---------- loader ----------


def make_snapshot(folder, prices_by_symbol):
    """Write per-stock Parquet files plus a manifest, like download() does."""
    folder.mkdir(parents=True, exist_ok=True)
    for symbol, df in prices_by_symbol.items():
        df.to_parquet(folder / f"{symbol}.parquet", index=False)
    pd.DataFrame({"file": [f"{s}.parquet" for s in prices_by_symbol]}).to_csv(
        folder / "manifest.csv", index=False
    )
    return folder


def prices(symbol, dates, close=100.0):
    n = len(dates)
    return pd.DataFrame(
        {
            "date": pd.to_datetime(dates),
            "symbol": symbol,
            "open": [close] * n,
            "high": [close] * n,
            "low": [close] * n,
            "close": [close] * n,
            "volume": [1000] * n,
        }
    )


@pytest.fixture
def snapshot(tmp_path):
    days = ["2020-03-02", "2020-03-03", "2020-03-04", "2020-03-05", "2020-03-06"]
    return make_snapshot(
        tmp_path / "2026-12-10",
        {
            "RELIANCE": prices("RELIANCE", days, 1000.0),
            "NTPC": prices("NTPC", days, 90.0),
            "TCS": prices("TCS", days, 1800.0),
        },
    )


def test_load_includes_start_and_end_days(snapshot):
    out = NseBhavcopySource(snapshot).load(
        date(2020, 3, 3), date(2020, 3, 5), symbols=["NTPC"]
    )
    assert out["date"].tolist() == list(
        pd.to_datetime(["2020-03-03", "2020-03-04", "2020-03-05"])
    )


def test_load_returns_only_requested_symbols_sorted(snapshot):
    out = NseBhavcopySource(snapshot).load(
        date(2020, 3, 2), date(2020, 3, 3), symbols=["RELIANCE", "NTPC"]
    )
    assert list(out.columns) == COLUMNS
    assert set(out["symbol"]) == {"NTPC", "RELIANCE"}
    assert out["symbol"].tolist() == ["NTPC", "RELIANCE", "NTPC", "RELIANCE"]
    assert out.index.tolist() == [0, 1, 2, 3]


def test_load_missing_symbol_raises_with_its_name(snapshot):
    with pytest.raises(FileNotFoundError, match="RELIANC"):
        NseBhavcopySource(snapshot).load(
            date(2020, 3, 2), date(2020, 3, 6), symbols=["RELIANC"]
        )


def test_load_weekend_gives_empty_table_with_columns(snapshot):
    out = NseBhavcopySource(snapshot).load(
        date(2020, 3, 7), date(2020, 3, 8), symbols=["NTPC"]
    )
    assert out.empty
    assert list(out.columns) == COLUMNS


def test_load_no_symbols_gives_empty_table_with_columns(snapshot):
    out = NseBhavcopySource(snapshot).load(
        date(2020, 3, 2), date(2020, 3, 6), symbols=[]
    )
    assert out.empty
    assert list(out.columns) == COLUMNS


def test_load_is_repeatable(snapshot):
    source = NseBhavcopySource(snapshot)
    a = source.load(date(2020, 3, 2), date(2020, 3, 6), symbols=["TCS", "NTPC"])
    b = source.load(date(2020, 3, 2), date(2020, 3, 6), symbols=["TCS", "NTPC"])
    pd.testing.assert_frame_equal(a, b)


# ---------- choosing the snapshot folder ----------


def test_newest_folder_picks_latest_date_and_ignores_other_folders(
    tmp_path, monkeypatch
):
    for name in ["2026-12-03", "2026-12-10", "2026-12-04", "notes", "tmp"]:
        (tmp_path / name).mkdir()
    monkeypatch.setattr(nse_bhavcopy, "SNAPSHOT_ROOT", tmp_path)
    assert newest_folder() == tmp_path / "2026-12-10"


def test_source_without_snapshots_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(nse_bhavcopy, "SNAPSHOT_ROOT", tmp_path)
    with pytest.raises(FileNotFoundError):
        NseBhavcopySource()
