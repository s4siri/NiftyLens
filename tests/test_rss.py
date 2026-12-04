"""Tests for niftylens.data.rss."""

import csv
import time
from datetime import datetime, timedelta

from niftylens.data.rss import (
    COLUMNS,
    CONFIG_FILE,
    IST,
    append_rows,
    collect,
    load_config,
    parse_feed,
    read_seen_urls,
    to_ist,
)

SAMPLE_XML = b"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>Sample Feed</title>
    <item>
      <title>  Infosys   wins   large   deal  </title>
      <link>https://example.com/news/1</link>
      <pubDate>Wed, 02 Dec 2026 18:45:00 +0000</pubDate>
    </item>
    <item>
      <title></title>
      <link>https://example.com/news/missing-title</link>
      <pubDate>Thu, 03 Dec 2026 04:00:00 +0000</pubDate>
    </item>
    <item>
      <title>Undated market note</title>
      <link>https://example.com/news/2</link>
    </item>
    <item>
      <title>TCS shares rise</title>
      <link>https://example.com/news/3</link>
      <pubDate>2026-12-03T09:15:00+05:30</pubDate>
    </item>
    <item>
      <title>HDFC Bank announces results</title>
      <link>https://example.com/news/4</link>
      <pubDate><![CDATA[Thu, 03 Dec 2026 11:00:00 +0530]]></pubDate>
    </item>
  </channel>
</rss>
"""

FEED_META = {
    "name": "test_feed",
    "publisher": "Test Paper",
    "category": "markets",
    "url": "https://example.com/rss.xml",
}


def test_to_ist_converts_utc_across_midnight():
    """18:45 UTC on 2 Dec becomes 00:15 IST on 3 Dec."""
    utc_struct = time.strptime("2026-12-02 18:45:00", "%Y-%m-%d %H:%M:%S")
    ist_dt = to_ist(utc_struct)
    assert ist_dt == datetime(2026, 12, 3, 0, 15, 0, tzinfo=IST)
    assert to_ist(None) is None


def test_parse_feed_normalizes_whitespace_dates_and_skips_incomplete():
    """parse_feed cleans whitespace, shifts UTC dates to IST, falls back to
    fetched_at when pubDate is missing, and drops entries without title or link."""
    fetched_at = datetime(2026, 12, 3, 10, 0, 0, tzinfo=IST)
    rows = parse_feed(SAMPLE_XML, FEED_META, fetched_at)

    assert len(rows) == 4
    assert list(rows[0].keys()) == COLUMNS

    assert rows[0]["date"] == "2026-12-03"
    assert rows[0]["headline"] == "Infosys wins large deal"
    assert rows[0]["source"] == "rss"
    assert rows[0]["category"] == "markets"
    assert rows[0]["publisher"] == "Test Paper"
    assert rows[0]["url"] == "https://example.com/news/1"
    assert rows[0]["published_at"] == "2026-12-03T00:15:00+05:30"

    assert rows[1]["date"] == "2026-12-03"
    assert rows[1]["headline"] == "Undated market note"
    assert rows[1]["published_at"] == ""
    assert rows[0]["fetched_at"] == "2026-12-03T10:00:00+05:30"

    assert rows[2]["headline"] == "TCS shares rise"
    assert rows[2]["published_at"] == "2026-12-03T09:15:00+05:30"

    assert rows[3]["headline"] == "HDFC Bank announces results"
    assert rows[3]["published_at"] == "2026-12-03T11:00:00+05:30"

def test_append_rows_and_read_seen_urls(tmp_path):
    """append_rows writes header once and read_seen_urls deduplicates across days."""
    day1_csv = tmp_path / "2026-12-02" / "headlines.csv"
    day2_csv = tmp_path / "2026-12-03" / "headlines.csv"

    row_a = {col: "" for col in COLUMNS}
    row_a.update({"date": "2026-12-02", "headline": "A", "url": "https://example.com/a"})
    row_b = {col: "" for col in COLUMNS}
    row_b.update({"date": "2026-12-03", "headline": "B", "url": "https://example.com/b"})

    append_rows(day1_csv, [row_a])
    append_rows(day1_csv, [row_a])
    append_rows(day2_csv, [row_b])

    with open(day1_csv, newline="", encoding="utf-8") as f:
        lines = list(csv.reader(f))
    assert lines[0] == COLUMNS
    assert len(lines) == 3

    seen = read_seen_urls(tmp_path)
    assert seen == {"https://example.com/a", "https://example.com/b"}


def test_collect_deduplicates_across_feeds_and_survives_failures(tmp_path):
    """collect isolates broken feeds, deduplicates overlapping URLs, and writes nothing on repeat runs."""
    config = {
        "user_agent": "TestAgent/1.0",
        "timeout_seconds": 10,
        "feeds": [
            {
                "name": "broken_feed",
                "publisher": "Broken",
                "category": "markets",
                "url": "https://example.com/broken.xml",
            },
            FEED_META,
            {
                "name": "mirror_feed",
                "publisher": "Mirror",
                "category": "stocks",
                "url": "https://example.com/mirror.xml",
            },
        ],
    }

    def fake_fetch(url: str, user_agent: str, timeout: int) -> bytes:
        if "broken" in url:
            raise RuntimeError("HTTP 503")
        return SAMPLE_XML

    now = datetime(2026, 12, 3, 12, 30, 0, tzinfo=IST)
    summary1 = collect(config, tmp_path, now, fetch=fake_fetch)

    assert "added 4" in summary1
    assert "broken_feed FAILED (HTTP 503)" in summary1
    assert "test_feed 4/4" in summary1
    assert "mirror_feed 0/4" in summary1

    saved_csv = tmp_path / "2026-12-03" / "headlines.csv"
    assert saved_csv.exists()

    summary2 = collect(config, tmp_path, now + timedelta(hours=1), fetch=fake_fetch)
    assert "added 0" in summary2


def test_real_rss_feeds_config_is_valid():
    """configs/rss_feeds.toml loads cleanly and defines non-empty feeds."""
    cfg = load_config(CONFIG_FILE)
    assert cfg["user_agent"]
    assert cfg["timeout_seconds"] > 0
    assert len(cfg["feeds"]) == 7
    for feed in cfg["feeds"]:
        assert feed["name"] and feed["publisher"] and feed["category"]
        assert feed["url"].startswith("https://")
    assert len({f["name"] for f in cfg["feeds"]}) == len(cfg["feeds"])