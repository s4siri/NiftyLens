"""Skeleton checks that run on every push.

1. Every subpackage imports, so the package is installed and laid out as planned.
2. .gitignore keeps secrets and downloaded data out of this public repo,
   but never hides code or config files.
"""

import importlib
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

SUBPACKAGES = [
    "niftylens",
    "niftylens.data",
    "niftylens.backtest",
    "niftylens.backtest.strategies",
    "niftylens.sentiment",
    "niftylens.sentiment.models",
    "niftylens.stats",
    "niftylens.app",
]

# Secrets and data: must never be committed.
MUST_BE_IGNORED = [
    ".env",
    ".env.local",
    ".streamlit/secrets.toml",
    "data/raw/headlines.csv",
    "prices.parquet",
]

# Code, configs, the lockfile and the Python pin: must always be committable.
MUST_BE_TRACKED = [
    ".env.example",
    "src/niftylens/data/news.py",
    "configs/nifty50_membership.csv",
    "uv.lock",
    ".python-version",
]


def is_ignored(path: str) -> bool:
    """Ask Git whether a file at this path would be ignored.

    --no-index makes Git check the .gitignore rules even for files it
    already tracks. Exit code 0 means ignored, 1 means not ignored, and
    anything else (128) means Git itself failed.
    """
    result = subprocess.run(
        ["git", "check-ignore", "--quiet", "--no-index", path],
        check = False,
        cwd=REPO_ROOT,
    )
    if result.returncode not in (0, 1):
        raise RuntimeError(f"git check-ignore failed for {path}")
    return result.returncode == 0


@pytest.mark.parametrize("name", SUBPACKAGES)
def test_subpackage_imports(name):
    importlib.import_module(name)


@pytest.mark.parametrize("path", MUST_BE_IGNORED)
def test_secrets_and_data_are_ignored(path):
    assert is_ignored(path), f"{path} would be committed: add a rule to .gitignore"


@pytest.mark.parametrize("path", MUST_BE_TRACKED)
def test_code_and_configs_are_not_ignored(path):
    assert not is_ignored(path), f"{path} is ignored, so it would never be committed"
