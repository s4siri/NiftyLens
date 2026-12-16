"""Collect headlines from RSS feeds into one CSV per IST day.

Each run reads configs/rss_feeds.toml, downloads every feed, keeps the items
whose link hasn't been saved before, and appends them to
data/snapshots/rss/<YYYY-MM-DD>/headlines.csv, where the date is today in IST.
A day's file is only appended to during that day (see CONVENTIONS.md).

Columns: date, headline, source, category, publisher, url, published_at, fetched_at
  date          IST date the headline was published (or fetched, if the feed gives no time)
  source        always "rss"
  published_at  publish time in IST, ISO 8601, blank if the feed gives none
  fetched_at    when this run downloaded the feed, IST, ISO 8601

Run once with:  uv run python -m niftylens.data.rss
"""

import csv
import tomllib
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import feedparser

REPO = Path(__file__).resolve().parents[3]
CONFIG_FILE = REPO / "configs" / "rss_feeds.toml"
RSS_DIR = REPO / "data" / "snapshots" / "rss"
DAY_FILE = "headlines.csv"
SOURCE = "rss"
IST = ZoneInfo("Asia/Kolkata")
COLUMNS = [
    "date",
    "headline",
    "source",
    "category",
    "publisher",
    "url",
    "published_at",
    "fetched_at",
]


def load_config(path: Path) -> dict:
    """Return the settings in rss_feeds.toml as a dict."""
    with open(path, "rb") as f:
        return tomllib.load(f)


def fetch(url: str, user_agent: str, timeout: float) -> bytes:
    """Download one feed and return its raw bytes.

    Sends our User-Agent and gives up after `timeout` seconds. Any network or
    HTTP error is raised to the caller.
    """
    request = urllib.request.Request(url, headers={"User-Agent": user_agent})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def to_ist(parsed_time) -> datetime | None:
    """Turn feedparser's UTC time (a time.struct_time) into an IST datetime.

    Return None if parsed_time is None (the item has no publish time).
    """
    if parsed_time is None:
        return None
    return datetime(*parsed_time[:6], tzinfo=UTC).astimezone(IST)


def parse_feed(content: bytes, feed: dict, fetched_at: datetime) -> list[dict]:
    """Parse raw RSS XML bytes into normalized headline dicts."""
    parsed = feedparser.parse(content)
    rows: list[dict] = []
    for entry in parsed.entries:
        headline = " ".join(entry.get("title", "").split())
        url = " ".join(entry.get("link", "").split())
        if not headline or not url:
            continue

        published = to_ist(entry.get("published_parsed"))
        rows.append(
            {
                "date": (published or fetched_at).date().isoformat(),
                "headline": headline,
                "source": SOURCE,
                "category": feed["category"],
                "publisher": feed["publisher"],
                "url": url,
                "published_at": published.isoformat() if published else "",
                "fetched_at": fetched_at.isoformat(timespec="seconds"),
            }
        )
    return rows


def read_seen_urls(rss_dir: Path) -> set[str]:
    """Collect every URL already saved across all daily headlines.csv files."""
    seen: set[str] = set()
    for path in rss_dir.glob(f"*/{DAY_FILE}"):
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row.get("url"):
                    seen.add(row["url"])
    return seen


def append_rows(path: Path, rows: list[dict]) -> None:
    """Append headline dicts to a daily CSV file, writing the header if new."""
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        if is_new:
            writer.writeheader()
        writer.writerows(rows)


def collect(config: dict, rss_dir: Path, now: datetime, fetch=fetch) -> str:
    """Fetch all configured feeds, deduplicate by URL, append new rows, and summarize."""
    seen = read_seen_urls(rss_dir)
    new_rows: list[dict] = []
    parts: list[str] = []

    user_agent = config["user_agent"]
    timeout = config["timeout_seconds"]

    for feed in config["feeds"]:
        name = feed["name"]
        try:
            content = fetch(feed["url"], user_agent, timeout)
        except Exception as error:  # noqa: BLE001 - one failing feed must not stop the others
            parts.append(f"{name} FAILED ({error})")
            continue

        parsed_rows = parse_feed(content, feed, now)
        added_count = 0
        for row in parsed_rows:
            if row["url"] not in seen:
                seen.add(row["url"])
                new_rows.append(row)
                added_count += 1

        parts.append(f"{name} {added_count}/{len(parsed_rows)}")

    if new_rows:
        out_path = rss_dir / now.date().isoformat() / DAY_FILE
        append_rows(out_path, new_rows)

    summary_head = f"{now.isoformat(timespec='seconds')} added {len(new_rows)}"
    return " | ".join([summary_head, *parts])


def main() -> None:
    summary = collect(load_config(CONFIG_FILE), RSS_DIR, datetime.now(IST))
    print(summary)


if __name__ == "__main__":
    main()
