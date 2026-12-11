"""Internal data models. MCP wire formats are defined outside this module."""

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from enum import StrEnum


class Side(StrEnum):
    BUY = "buy"
    SELL = "sell"


@dataclass(frozen=True, slots=True)
class Candle:
    market: str
    interval: str
    closed_at: datetime
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: Decimal | None = None


@dataclass(frozen=True, slots=True)
class Decision:
    strategy: str
    market: str
    side: Side | None
    rationale: str
    decided_at: datetime


@dataclass(frozen=True, slots=True)
class OrderIntent:
    market: str
    side: Side
    client_order_id: str
    quantity: Decimal | None = None
    krw_amount: Decimal | None = None
    limit_price: Decimal | None = None


@dataclass(frozen=True, slots=True)
class Fill:
    order_id: str
    market: str
    side: Side
    quantity: Decimal
    price: Decimal
    fee: Decimal
    filled_at: datetime
