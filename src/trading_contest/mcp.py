"""Boundary contracts for contest MCP data and simulated orders."""

from collections.abc import Mapping, Sequence
from decimal import Decimal
from itertools import pairwise
import re
from typing import Protocol

from .models import Candle, OrderIntent, Side

_INTERVALS = {"1m", "3m", "5m", "15m", "30m", "1h", "4h", "1d"}


class McpTransport(Protocol):
    async def call(self, tool: str, arguments: Mapping[str, object]) -> object:
        """Return the opaque result supplied by a future MCP client."""
        ...


class MarketPriceDecoder(Protocol):
    def decode(
        self, response: object, *, market: str, interval: str
    ) -> Sequence[Candle]:
        """Validate an observed response and map completed candles to Candle."""
        ...


class OrderExecutor(Protocol):
    async def submit(self, order: OrderIntent) -> object:
        """Submit via a future adapter. Keep the response opaque pending verification."""
        ...


class McpCandleSource:
    """Use an injected transport and a decoder verified against actual responses."""

    def __init__(self, transport: McpTransport, decoder: MarketPriceDecoder):
        self.transport = transport
        self.decoder = decoder

    async def fetch(self, market: str, interval: str, count: int) -> tuple[Candle, ...]:
        if not market.strip() or interval not in _INTERVALS or not 1 <= count <= 199:
            raise ValueError("invalid market_price arguments")
        response = await self.transport.call("market_price", {
            "market": market, "interval": interval, "count": count, "orderbook_depth": 0,
        })
        candles = tuple(self.decoder.decode(response, market=market, interval=interval))
        if (len(candles) > count
                or any(bar.market != market or bar.interval != interval for bar in candles)
                or any(a.closed_at >= b.closed_at for a, b in pairwise(candles))):
            raise ValueError("decoder must return a chronological series matching the request")
        return candles


def order_arguments(order: OrderIntent, *, note: str | None = None) -> dict[str, str]:
    """Build documented place_order arguments locally without submitting them."""
    if (not order.market.strip() or order.side not in (Side.BUY, Side.SELL)
            or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,64}", order.client_order_id)
            or note is not None and len(note) > 200):
        raise ValueError("invalid basic order fields")
    arguments = {
        "market": order.market, "side": str(order.side),
        "type": "limit" if order.limit_price is not None else "market",
        "client_order_id": order.client_order_id,
    }
    if note is not None:
        arguments["client_note"] = note
    if order.limit_price is not None:
        arguments["price"] = _positive_text(order.limit_price)
    if order.side == Side.BUY and order.limit_price is None:
        if order.quantity is not None:
            raise ValueError("market buy requires KRW amount, without quantity")
        arguments["krw_amount"] = _positive_text(order.krw_amount)
    else:
        if order.krw_amount is not None:
            raise ValueError("sell and limit orders require quantity, without KRW amount")
        quantity = _positive_text(order.quantity)
        if len(quantity.partition(".")[2].rstrip("0")) > 8:
            raise ValueError("quantity accepts up to eight fractional digits")
        arguments["quantity"] = quantity.rstrip("0").rstrip(".") if "." in quantity else quantity
    return arguments


def _positive_text(value: Decimal | None) -> str:
    if value is None or not value.is_finite() or value <= 0:
        raise ValueError("a positive finite order value is required")
    return format(value, "f")
