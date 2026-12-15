"""Week 2 data steps, in order. Run from anywhere:

uv run python scripts/run_week2_data.py corp-actions   # NSE corporate actions snapshot
uv run python scripts/run_week2_data.py adjust         # adjusted prices -> data/processed
uv run python scripts/run_week2_data.py benchmark      # Nifty 50 TRI snapshot
uv run python scripts/run_week2_data.py tbill FILE.csv # RBI 91-day T-bill snapshot

For tbill, first download the RBI series (DBIE report 307, via Measure of India):
    curl -L -o tbill_91.csv https://measure.thisindianlife.today/data/rates-tbill-91.csv
"""

import sys
from datetime import date
from pathlib import Path

import pandas as pd

from niftylens.data import adjust, benchmark, corporate_actions
from niftylens.data.clock import today_ist

REPO_ROOT = Path(__file__).resolve().parents[1]
START = date(2015, 1, 1)
TBILL_DATE_COL = "date"
TBILL_YIELD_COL = "91-day T-bill: cut-off yield"
NEWS_STUDY_END = date(2020, 6, 30)


def newest_price_snapshot() -> Path:
    root = REPO_ROOT / "data" / "snapshots" / "nse_bhavcopy"
    dated = sorted(p for p in root.iterdir() if p.is_dir())
    if not dated:
        raise FileNotFoundError(f"no price snapshot in {root}")
    return dated[-1]


def main(step: str, arg: str | None = None) -> None:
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
    elif step == "tbill" and arg:
        path = benchmark.import_rbi_tbill_csv(
            Path(arg), TBILL_DATE_COL, TBILL_YIELD_COL, "%Y-%m-%d"
        )
        tb = pd.read_parquet(path).set_index("date")["yield"]
        for name, end in [("news study", NEWS_STUDY_END), ("full", today_ist())]:
            part = tb[str(START) : str(end)]
            label = f"{START} to {end} ({name})"
            print(f"Average 91-day yield, {label}: {part.mean():.4%}")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    args = sys.argv[1:] + ["", ""]
    main(args[0], args[1] or None)
