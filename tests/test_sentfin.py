"""Tests for niftylens.data.sentfin. No network, no real data needed."""

from datetime import date

import pandas as pd
import pytest

from niftylens.data.manifest import MANIFEST_FILE, sha256_of
from niftylens.data.sentfin import (
    build_snapshot,
    check_download,
    latest_snapshot,
    load_annotations,
    load_config,
    load_headlines,
)

SAMPLE_CSV = (
    "S No.,Title,Decisions,Words\n"
    '1,SpiceJet to issue warrants,"{""SpiceJet"": ""neutral""}",4\n'
    '2,"TCS up, Infosys down","{""TCS"": ""positive"", ""Infosys"": ""negative""}",4\n'
    '3,Nifty and Sensex rise,"{""Nifty"": ""positive"", ""Sensex"": ""positive""}",4\n'
    '4,SpiceJet to issue warrants,"{""SpiceJet"": ""neutral""}",4\n'
    '5,Gold falls,"{""Gold"": ""negative""}",2\n'
    '6,Gold falls,"{""Gold"": ""neutral""}",2\n'
)
DOWNLOAD_DATE = date(2026, 12, 12)




def write_csv(folder, text=SAMPLE_CSV):
    """Complete helper. Write a SEntFiN-style CSV into folder and return its path."""
    path = folder / "SEntFiN-v1.1.csv"
    path.write_text(text, encoding="utf-8")
    return path


def sample_config(csv_path):
    """A config like the [sentfin] table, pointing at the sample file."""
    return {
        "record": "https://www.kaggle.com/datasets/example",
        "file": csv_path.name,
        "sha256": sha256_of(csv_path),
        "version": "test",
    }


def make_snapshot(tmp_path, day="2026-12-12", text=SAMPLE_CSV):
    """Build a snapshot under tmp_path/snapshots/<day>/; return (root, parquet_path, config)."""
    csv_path = write_csv(tmp_path, text)
    config = sample_config(csv_path)
    root = tmp_path / "snapshots"
    parquet_path = build_snapshot(csv_path, root / day, config, DOWNLOAD_DATE)
    return root, parquet_path, config




def test_missing_file_says_where_to_get_it(tmp_path):
    """A missing CSV raises FileNotFoundError whose message points to Kaggle."""
    config = {
        "record": "https://www.kaggle.com/datasets/example",
        "file": "SEntFiN-v1.1.csv",
        "sha256": "0" * 64,
    }
    with pytest.raises(FileNotFoundError, match="kaggle"):
        check_download(config, cache_dir=tmp_path / "empty")


def test_wrong_checksum_raises(tmp_path):
    """A cached file with the wrong sha256 raises ValueError."""
    csv_path = write_csv(tmp_path)
    bad_config = {**sample_config(csv_path), "sha256": "0" * 64}
    with pytest.raises(ValueError, match="Checksum mismatch"):
        check_download(bad_config, cache_dir=tmp_path)


def test_snapshot_columns_and_manifest(tmp_path):
    """The Parquet file has id, headline, decisions, words and 6 rows; the manifest has 6 rows, blank dates, the Parquet sha256, and the original sha256 in notes."""
    root, parquet_path, config = make_snapshot(tmp_path)

    df = pd.read_parquet(parquet_path)
    assert list(df.columns) == ["id", "headline", "decisions", "words"]
    assert len(df) == 6

    manifest = pd.read_csv(
        root / "2026-12-12" / MANIFEST_FILE, dtype=str, keep_default_na=False
    )
    assert len(manifest) == 1
    row = manifest.iloc[0]
    assert row["rows"] == "6"
    assert row["start_date"] == ""
    assert row["end_date"] == ""
    assert row["sha256"] == sha256_of(parquet_path)
    assert config["sha256"] in row["notes"]


def test_bad_json_is_refused(tmp_path):
    """A row whose Decisions isn't JSON makes build_snapshot raise ValueError naming its id."""
    bad = SAMPLE_CSV + "7,Broken row,not json,2\n"
    with pytest.raises(ValueError, match="7"):
        make_snapshot(tmp_path, text=bad)


def test_snapshot_refuses_to_overwrite(tmp_path):
    """Building the same day twice raises FileExistsError."""
    root, _, config = make_snapshot(tmp_path)
    with pytest.raises(FileExistsError):
        build_snapshot(
            tmp_path / config["file"], root / "2026-12-12", config, DOWNLOAD_DATE
        )




def test_annotations_have_one_row_per_entity(tmp_path):
    """8 rows from the 6 headlines; headline 2 gives TCS then Infosys."""
    root, _, _ = make_snapshot(tmp_path)
    annotations = load_annotations(root)
    assert len(annotations) == 8
    assert annotations.loc[annotations["id"] == 2, "entity"].tolist() == [
        "TCS",
        "Infosys",
    ]


def test_unknown_label_raises(tmp_path):
    """A label like "bullish" makes load_annotations raise ValueError naming it."""
    bad = SAMPLE_CSV + '7,Odd label,"{""Wipro"": ""bullish""}",2\n'
    root, _, _ = make_snapshot(tmp_path, text=bad)
    with pytest.raises(ValueError, match="bullish"):
        load_annotations(root)


def test_headlines_keep_only_agreed_and_unrepeated(tmp_path):
    """Only ids 1 and 3 survive: 2 disagrees, 4 repeats 1, 5 and 6 repeat a title with different labels."""
    root, _, _ = make_snapshot(tmp_path)
    headlines = load_headlines(root)
    assert headlines["id"].tolist() == [1, 3]
    assert headlines["label"].tolist() == ["neutral", "positive"]
    assert headlines.loc[1, "entities"] == ["Nifty", "Sensex"]
    assert headlines.index.tolist() == [0, 1]


def test_latest_snapshot_picks_the_newest(tmp_path):
    """With folders 2026-12-01 and 2026-12-12, the newer one is used."""
    root, _, _ = make_snapshot(tmp_path, day="2026-12-01")
    make_snapshot(tmp_path, day="2026-12-12")
    assert latest_snapshot(root).parent.name == "2026-12-12"


def test_no_snapshot_raises(tmp_path):
    """No snapshot folder at all raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        latest_snapshot(tmp_path / "empty")



def test_config_is_complete():
    """The real [sentfin] config has the file name, a 64-character sha256, a Kaggle record, and a real licence."""
    config = load_config()
    assert config["file"] == "SEntFiN-v1.1.csv"
    assert len(config["sha256"]) == 64
    assert "kaggle.com" in config["record"]
    assert config["licence"]
    assert "see the Kaggle page" not in config["licence"]