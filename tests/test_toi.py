"""Tests for niftylens.data.toi. No network, no real data needed."""

from datetime import date

import pandas as pd
import pytest

from niftylens.data.manifest import MANIFEST_FILE, sha256_of
from niftylens.data.news import REQUIRED_COLUMNS
from niftylens.data.toi import (
    TOISource,
    build_snapshot,
    check_download,
    latest_snapshot,
    load_config,
)

# A made-up file in the archive's format. Out of date order on purpose; two
# rows share 2015-03-27 (they must stay in this order), one title has a
# comma, and the last row falls just after the study window.
SAMPLE_CSV = (
    "publish_date,headline_category,headline_text\n"
    "20150327,business.india-business,Infosys wins large deal\n"
    "20150101,city.delhi,Delhi traffic update\n"
    '20150327,business.india-business,"TCS, Wipro rise"\n'
    "20200630,india,Monsoon arrives\n"
    "20200701,business.india-business,After the window\n"
)
DOWNLOAD_DATE = date(2026, 12, 12)



def write_csv(folder, text=SAMPLE_CSV):
    """Write an archive-style CSV into folder and return its path."""
    path = folder / "india-news-headlines.csv"
    path.write_text(text, encoding="utf-8")
    return path


def sample_config(csv_path):
    """A config like the [toi] table, pointing at the sample file."""
    return {
        "record": "https://doi.org/10.7910/DVN/DPQMQH",
        "file": csv_path.name,
        "sha256": sha256_of(csv_path),
        "version": "test",
    }


def make_snapshot(tmp_path, day="2026-12-12"):
    """Build a snapshot under tmp_path/snapshots/<day>/; return (root, parquet_path, config)."""
    csv_path = write_csv(tmp_path)
    config = sample_config(csv_path)
    root = tmp_path / "snapshots"
    parquet_path = build_snapshot(csv_path, root / day, config, DOWNLOAD_DATE)
    return root, parquet_path, config


def test_missing_file_says_where_to_get_it(tmp_path):
    """Missing CSV raises FileNotFoundError pointing to Harvard Dataverse."""
    config = sample_config(write_csv(tmp_path))
    with pytest.raises(FileNotFoundError, match="Dataverse"):
        check_download(config, cache_dir=tmp_path / "empty")


def test_wrong_checksum_raises(tmp_path):
    """Wrong sha256 raises ValueError."""
    csv_path = write_csv(tmp_path)
    config = {**sample_config(csv_path), "sha256": "0" * 64}
    with pytest.raises(ValueError, match="Checksum mismatch"):
        check_download(config, cache_dir=tmp_path)


def test_snapshot_renames_and_parses_dates(tmp_path):
    """Snapshot has renamed columns, datetime64 dates, and preserved commas."""
    _, parquet_path, _ = make_snapshot(tmp_path)
    df = pd.read_parquet(parquet_path)
    assert set(df.columns) == {"date", "category", "headline"}
    assert pd.api.types.is_datetime64_any_dtype(df["date"])
    assert df.loc[0, "date"] == pd.Timestamp("2015-03-27")
    assert "TCS, Wipro rise" in df["headline"].tolist()


def test_manifest_has_real_dates(tmp_path):
    """Manifest records row count, min/max dates, Parquet sha256, and original sha256 in notes."""
    _, parquet_path, config = make_snapshot(tmp_path)
    manifest = pd.read_csv(
        parquet_path.parent / MANIFEST_FILE, dtype=str, keep_default_na=False
    )
    row = manifest.iloc[0]
    assert row["rows"] == "5"
    assert row["start_date"] == "2015-01-01"
    assert row["end_date"] == "2020-07-01"
    assert row["sha256"] == sha256_of(parquet_path)
    assert config["sha256"] in row["notes"]


def test_snapshot_refuses_to_overwrite(tmp_path):
    """Building the same day twice raises FileExistsError."""
    root, _, config = make_snapshot(tmp_path)
    with pytest.raises(FileExistsError):
        build_snapshot(
            tmp_path / config["file"], root / "2026-12-12", config, DOWNLOAD_DATE
        )


def test_load_includes_both_end_dates(tmp_path):
    """TOISource.load includes both start and end dates."""
    root, _, _ = make_snapshot(tmp_path)
    source = TOISource(root)
    assert len(source.load(date(2015, 1, 1), date(2020, 6, 30))) == 4
    assert len(source.load(date(2015, 1, 2), date(2020, 6, 29))) == 2


def test_load_order_and_columns(tmp_path):
    """TOISource.load returns agreed columns, stable date sort, and plain index."""
    root, _, _ = make_snapshot(tmp_path)
    df = TOISource(root).load(date(2015, 1, 1), date(2020, 6, 30))
    assert list(df.columns) == REQUIRED_COLUMNS + ["publisher"]
    assert df["headline"].tolist() == [
        "Delhi traffic update",
        "Infosys wins large deal",
        "TCS, Wipro rise",
        "Monsoon arrives",
    ]
    assert df.index.tolist() == [0, 1, 2, 3]
    assert (df["source"] == "toi").all()
    assert (df["publisher"] == "The Times of India").all()


def test_latest_snapshot_picks_the_newest(tmp_path):
    """With two dated folders, latest_snapshot picks the newer one."""
    make_snapshot(tmp_path, day="2026-12-01")
    root, _, _ = make_snapshot(tmp_path, day="2026-12-12")
    assert latest_snapshot(root).parent.name == "2026-12-12"


def test_no_snapshot_raises(tmp_path):
    """No snapshot folder raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        latest_snapshot(tmp_path / "missing")


def test_config_is_complete():
    """The real [toi] config has the file name, 64-char sha256, DOI record, and CC0 licence."""
    config = load_config()
    assert config["file"] == "india-news-headlines.csv"
    assert len(config["sha256"]) == 64
    assert config["record"].startswith("https://doi.org/")
    assert "CC0" in config["licence"]