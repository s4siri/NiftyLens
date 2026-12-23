"""Tests for niftylens.data.infinews and niftylens.data.manifest. No network."""

import hashlib
import io
from datetime import date

import pandas as pd
import pytest

from niftylens.data.infinews import (
    InfinewsSource,
    build_snapshot,
    category_from_url,
    download,
    load_config,
)
from niftylens.data.manifest import MANIFEST_FILE, sha256_of
from niftylens.data.news import REQUIRED_COLUMNS

# A made-up CSV in IN-FINews' format. Rows are deliberately out of date order,
# one title contains a comma, one description is blank, and the URLs cover
# the shapes we found in the real file.
SAMPLE_CSV = (
    "Title,Date,Description,Author,Content,Keywords,URL\n"
    '"TCS, Infosys rise",2025-03-02,,A,"Body, with a comma",TCS,'
    "https://www.moneycontrol.com/news/business/stocks/tcs-1.html\n"
    "Nifty ends higher,2025-02-07,desc,B,body,Nifty,"
    "https://www.moneycontrol.com/news/business/markets/nifty-2.html\n"
    "BHEL wins order,2025-05-10,desc,C,body,BHEL,"
    "https://www.moneycontrol.com/news/business/bhel-order-3.html\n"
    "Yes Bank deposits,2025-08-21,desc,D,body,Yes Bank,"
    "https://www.moneycontrol.com/banking/yes-bank-4.html\n"
)
DOWNLOAD_DATE = date(2026, 12, 7)


def write_sample_csv(folder):
    """Write SAMPLE_CSV into folder and return its path."""
    path = folder / "IN-FINews Dataset.csv"
    path.write_text(SAMPLE_CSV, encoding="utf-8")
    return path


def sample_config(csv_path):
    """A config like the [infinews] table, pointing at the sample file."""
    return {
        "record": "https://example.org/record",
        "url": "https://example.org/never-used",
        "file": csv_path.name,
        "sha256": sha256_of(csv_path),
        "publisher": "Moneycontrol",
    }


def make_snapshot(tmp_path, day="2026-12-07"):
    """Build a snapshot from the sample CSV under tmp_path/snapshots/<day>/.

    Returns (snapshot_root, parquet_path, config).
    """
    csv_path = write_sample_csv(tmp_path)
    config = sample_config(csv_path)
    root = tmp_path / "snapshots"
    parquet_path = build_snapshot(csv_path, root / day, config, DOWNLOAD_DATE)
    return root, parquet_path, config


def download_config():
    """A config for a download whose correct contents are SAMPLE_CSV."""
    return {
        "record": "https://example.org/record",
        "url": "https://example.org/IN-FINews.csv",
        "file": "IN-FINews Dataset.csv",
        "sha256": hashlib.sha256(SAMPLE_CSV.encode("utf-8")).hexdigest(),
        "publisher": "Moneycontrol",
    }


def fake_urlopen(data):
    """A fake urllib.request.urlopen that returns data."""

    def opener(url, timeout=None):
        return io.BytesIO(data)

    return opener


def no_network(url, timeout=None):
    """A fake urlopen that fails the test if called."""
    pytest.fail(f"tried to download {url}")


def test_sha256_of_matches_hashlib(tmp_path):
    """sha256_of gives the same answer as hashing the whole file at once."""
    path = write_sample_csv(tmp_path)
    assert sha256_of(path) == hashlib.sha256(path.read_bytes()).hexdigest()


def test_category_from_url_handles_each_url_shape():
    """markets, business (story directly under /news/business/), india, banking, and NA."""
    urls = pd.Series(
        [
            "https://www.moneycontrol.com/news/business/markets/a-1.html",
            "https://www.moneycontrol.com/news/business/b-2.html",
            "https://www.moneycontrol.com/news/india/c-3.html",
            "https://www.moneycontrol.com/banking/d-4.html",
            "https://www.moneycontrol.com/story.html",
        ]
    )
    result = category_from_url(urls).tolist()
    assert result[:4] == ["markets", "business", "india", "banking"]
    assert pd.isna(result[4])


def test_config_is_valid():
    """configs/news_sources.toml has the keys the downloader needs and a 64-character sha256."""
    config = load_config()
    assert {"record", "url", "file", "sha256", "publisher"} <= set(config)
    assert len(config["sha256"]) == 64
    assert all(c in "0123456789abcdef" for c in config["sha256"])
    assert config["url"].startswith("https://")


def test_download_rejects_a_wrong_checksum(tmp_path, monkeypatch):
    """A bad cached file raises ValueError saying to delete it, and is kept."""
    monkeypatch.setattr("urllib.request.urlopen", no_network)
    csv_path = write_sample_csv(tmp_path)
    config = {**sample_config(csv_path), "sha256": "0" * 64}
    with pytest.raises(ValueError, match="Delete it"):
        download(config, cache_dir=tmp_path)
    assert csv_path.exists()


def test_download_accepts_a_matching_cached_file(tmp_path, monkeypatch):
    """A cached file with the right checksum is returned without downloading."""
    monkeypatch.setattr("urllib.request.urlopen", no_network)
    csv_path = write_sample_csv(tmp_path)
    assert download(sample_config(csv_path), cache_dir=tmp_path) == csv_path


def test_bad_download_leaves_nothing_behind(tmp_path, monkeypatch):
    """Wrong bytes raise ValueError, and neither the file nor a .part file is left."""
    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen(b"half a file"))
    cache = tmp_path / "cache"
    with pytest.raises(ValueError, match="sha256"):
        download(download_config(), cache_dir=cache)
    assert list(cache.iterdir()) == []


def test_good_download_is_saved_under_its_real_name(tmp_path, monkeypatch):
    """Right bytes are saved as the real file name, with no .part left over."""
    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen(SAMPLE_CSV.encode("utf-8")))
    cache = tmp_path / "cache"
    path = download(download_config(), cache_dir=cache)
    assert path == cache / "IN-FINews Dataset.csv"
    assert path.read_text(encoding="utf-8") == SAMPLE_CSV
    assert [p.name for p in cache.iterdir()] == ["IN-FINews Dataset.csv"]


def test_rerun_after_a_bad_download_recovers(tmp_path, monkeypatch):
    """The bug report's case: a bad download, then a rerun that works."""
    cache = tmp_path / "cache"
    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen(b"half a file"))
    with pytest.raises(ValueError):
        download(download_config(), cache_dir=cache)
    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen(SAMPLE_CSV.encode("utf-8")))
    assert download(download_config(), cache_dir=cache).read_text(encoding="utf-8") == SAMPLE_CSV


def test_snapshot_renames_columns_and_parses_dates(tmp_path):
    """The Parquet file has headline/date/url plus the lowercased extras, and real dates."""
    _, parquet_path, _ = make_snapshot(tmp_path)
    df = pd.read_parquet(parquet_path)
    assert set(df.columns) == {
        "headline", "date", "description", "author", "content", "keywords", "url",
    }
    assert pd.api.types.is_datetime64_any_dtype(df["date"])
    assert len(df) == 4
    assert "TCS, Infosys rise" in df["headline"].tolist()


def test_snapshot_refuses_to_overwrite(tmp_path):
    """Building the same dated snapshot twice raises FileExistsError."""
    root, _, config = make_snapshot(tmp_path)
    csv_path = tmp_path / config["file"]
    with pytest.raises(FileExistsError):
        build_snapshot(csv_path, root / "2026-12-07", config, DOWNLOAD_DATE)


def test_manifest_describes_the_snapshot(tmp_path):
    """manifest.csv: 4 rows, 2025-02-07 to 2025-08-21, the Parquet file's sha256,
    and the original file's sha256 in notes."""
    _, parquet_path, config = make_snapshot(tmp_path)
    manifest = pd.read_csv(parquet_path.parent / MANIFEST_FILE, dtype=str)
    assert len(manifest) == 1
    row = manifest.iloc[0]
    assert row["file"] == parquet_path.name
    assert row["source"] == "infinews"
    assert row["download_date"] == "2026-12-07"
    assert row["rows"] == "4"
    assert row["start_date"] == "2025-02-07"
    assert row["end_date"] == "2025-08-21"
    assert row["sha256"] == sha256_of(parquet_path)
    assert config["sha256"] in row["notes"]


def test_load_includes_both_end_dates(tmp_path):
    """load(2025-02-07, 2025-08-21) returns all 4 rows; one day narrower on each side returns 2."""
    root, _, _ = make_snapshot(tmp_path)
    source = InfinewsSource(root)
    assert len(source.load(date(2025, 2, 7), date(2025, 8, 21))) == 4
    assert len(source.load(date(2025, 2, 8), date(2025, 8, 20))) == 2


def test_load_columns_order_and_index(tmp_path):
    """Required columns first, then the extras; sorted by date; index 0..n-1."""
    root, _, _ = make_snapshot(tmp_path)
    df = InfinewsSource(root).load(date(2025, 1, 1), date(2025, 12, 31))
    assert list(df.columns[:4]) == REQUIRED_COLUMNS
    assert df["date"].is_monotonic_increasing
    assert list(df.index) == list(range(len(df)))
    assert (df["source"] == "infinews").all()
    assert (df["publisher"] == "Moneycontrol").all()
    assert df["category"].tolist() == ["markets", "stocks", "business", "banking"]


def test_load_uses_the_newest_snapshot(tmp_path):
    """With two dated folders, load reads the newer one."""
    make_snapshot(tmp_path, day="2026-12-01")
    root, _, _ = make_snapshot(tmp_path, day="2026-12-07")
    assert InfinewsSource(root).latest_snapshot().parent.name == "2026-12-07"


def test_load_without_a_snapshot_raises(tmp_path):
    """No snapshot folder at all raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        InfinewsSource(tmp_path / "missing").load(date(2025, 1, 1), date(2025, 12, 31))
