"""Write the manifest.csv that every snapshot folder carries (CONVENTIONS.md, section 2)."""

import hashlib
from datetime import date
from pathlib import Path

import pandas as pd

MANIFEST_FILE = "manifest.csv"
MANIFEST_COLUMNS = [
    "file",
    "source",
    "url_or_api",
    "download_date",
    "rows",
    "start_date",
    "end_date",
    "sha256",
    "notes",
]
CHUNK_BYTES = 1024 * 1024


def sha256_of(path: Path) -> str:
    """Return the file's SHA-256 checksum as 64 hex characters.

    Reads the file in chunks, so a large file never has to fit in memory.
    """
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def manifest_row(
    path: Path,
    *,
    source: str,
    url_or_api: str,
    download_date: date,
    rows: int,
    start_date: date | None,
    end_date: date | None,
    notes: str = "",
) -> dict:
    """Return one manifest row (a dict with the MANIFEST_COLUMNS keys) for the file at path.

    `file` is just the file's name, not its full path. Dates are written as
    YYYY-MM-DD; a missing start_date or end_date stays blank.
    """
    return {
        "file": path.name,
        "source": source,
        "url_or_api": url_or_api,
        "download_date": download_date.isoformat(),
        "rows": rows,
        "start_date": start_date.isoformat() if start_date else "",
        "end_date": end_date.isoformat() if end_date else "",
        "sha256": sha256_of(path),
        "notes": notes,
    }


def write_manifest(folder: Path, rows: list[dict]) -> Path:
    """Write rows to folder/manifest.csv with exactly MANIFEST_COLUMNS, and return its path."""
    path = folder / MANIFEST_FILE
    pd.DataFrame(rows, columns=MANIFEST_COLUMNS).to_csv(path, index=False)
    return path
