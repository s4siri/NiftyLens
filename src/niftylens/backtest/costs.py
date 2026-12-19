"""Indian equity delivery trading costs, read from configs/costs.toml.

The engine calls trade_cost() once per trade. The multiplier gives the
honesty-checklist variants: 0 (no costs), 1 (normal), 2 (double).
"""

import tomllib
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
COSTS_FILE = REPO_ROOT / "configs" / "costs.toml"


@dataclass(frozen=True)
class CostRates:
    """Cost rates as fractions of trade value, plus a flat DP fee in rupees."""

    brokerage: float
    stt: float
    stamp_duty_buy: float
    exchange_txn: float
    sebi_fee: float
    gst: float
    dp_fee_per_sell: float
    slippage: float = 0.0

    @classmethod
    def from_toml(
        cls, path: Path = COSTS_FILE, section: str = "delivery"
    ) -> "CostRates":
        """Read one section of the costs config."""
        with open(path, "rb") as f:
            return cls(**tomllib.load(f)[section])


def trade_cost(
    side: str, value: float, rates: CostRates, multiplier: float = 1.0
) -> float:
    """Total cost in rupees of buying or selling `value` rupees of one stock.

    side is "buy" or "sell". GST applies to brokerage, the exchange charge and
    the SEBI fee, not to STT or stamp duty. The DP fee is charged once per sell.
    """
    if side not in ("buy", "sell"):
        raise ValueError(f"side must be 'buy' or 'sell', got {side!r}")
    if value < 0:
        raise ValueError("value must be non-negative")
    if multiplier < 0:
        raise ValueError("multiplier must be non-negative")
    if value == 0:
        return 0.0

    gst_base = rates.brokerage + rates.exchange_txn + rates.sebi_fee
    rate = rates.stt + gst_base * (1 + rates.gst) + rates.slippage
    if side == "buy":
        rate += rates.stamp_duty_buy
    cost = value * rate
    if side == "sell":
        cost += rates.dp_fee_per_sell
    return cost * multiplier
