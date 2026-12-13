"""Today's date in India, used to name snapshot folders (conventions: IST calendar dates)."""

from datetime import date, datetime
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")


def today_ist() -> date:
    """Current calendar date in IST, whatever the computer's timezone."""
    return datetime.now(IST).date()
