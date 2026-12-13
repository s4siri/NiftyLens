"""Week 2 data steps, in order. Run from anywhere:

uv run python scripts/run_week2_data.py corp-actions   # NSE corporate actions snapshot
uv run python scripts/run_week2_data.py adjust         # adjusted prices -> data/processed
uv run python scripts/run_week2_data.py benchmark      # Nifty 50 TRI snapshot
"""

import sys
from datetime import date
from pathlib import Path

import pandas as pd

from niftylens.data import adjust, benchmark, corporate_actions
from niftylens.data.clock import today_ist

REPO_ROOT = Path(__file__).resolve().parents[1]
START = date(2015, 1, 1)


def newest_price_snapshot() -> Path:
    root = REPO_ROOT / "data" / "snapshots" / "nse_bhavcopy"
    dated = sorted(p for p in root.iterdir() if p.is_dir())
    if not dated:
        raise FileNotFoundError(f"no price snapshot in {root}")
    return dated[-1]


def main(step: str) -> None:
    if step == "corp-actions":
        symbols = (
            pd.read_csv(REPO_ROOT / "configs" / "nifty50_membership.csv")["symbol"]
            .unique()
            .tolist()
        )
        corporate_actions.download(symbols, START, today_ist())
    elif step == "adjust":
        raw = newest_price_snapshot()
        print(f"Adjusting {raw}")
        jumps = adjust.adjust_snapshot(raw, corporate_actions.load_actions())
        if len(jumps):
            print(jumps.to_string())
    elif step == "benchmark":
        benchmark.download_tri(START, today_ist())
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")
