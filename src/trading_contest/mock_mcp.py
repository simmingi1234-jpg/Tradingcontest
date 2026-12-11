"""In-process synthetic MCP fixture, with no network or live order dispatch."""
import asyncio
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from math import isfinite

from ._sqlite import utc_text
from .execution import ExecutionMode
from .mcp import McpCandleSource
from .models import Candle, Fill, Side
from .portfolio import Allocation


@dataclass(frozen=True)
class _MockCandles:
    candles: tuple[Candle, ...]


class MockMcp:
    def __init__(self, series: Mapping[str, Sequence[Candle]], *, as_of: datetime,
                 latency: float = 0):
        utc_text(as_of)
        if not isfinite(latency) or latency < 0:
            raise ValueError("invalid mock latency")
        self.latency = latency
        self.as_of = as_of
        self.series = {market: tuple(bars) for market, bars in series.items()}
        if not self.series or any(
            not market.startswith("SYNTHETIC-") or not bars
            or any(bar.market != market or bar.interval != bars[0].interval
                   for bar in bars)
            or any(a.closed_at >= b.closed_at for a, b in zip(bars, bars[1:]))
            for market, bars in self.series.items()
        ):
            raise ValueError("ordered synthetic fixtures are required")

    async def call(self, tool: str, arguments: Mapping[str, object]) -> object:
        if tool != "market_price":
            raise ValueError("mock exposes only the market_price tool")
        if self.latency:
            await asyncio.sleep(self.latency)
        bars = self.series[arguments["market"]]
        if arguments["interval"] != bars[0].interval:
            raise ValueError("mock interval does not match")
        observed = tuple(bar for bar in bars if bar.closed_at <= self.as_of)
        return _MockCandles(observed[-arguments["count"]:])

    def decode(self, response: object, *, market: str, interval: str) -> tuple[Candle, ...]:
        if not isinstance(response, _MockCandles):
            raise ValueError("unknown mock response")
        return response.candles

    async def histories(self, count: int) -> dict[str, tuple[Candle, ...]]:
        source = McpCandleSource(self, self)
        results = await asyncio.gather(*(source.fetch(market, bars[0].interval, count)
                                         for market, bars in self.series.items()))
        return dict(zip(self.series, results, strict=True))

    def _simulate_fill(self, mode: ExecutionMode, allocation: Allocation) -> Fill:
        if mode != ExecutionMode.PAPER_TRADE:
            raise ValueError("mock settlement requires PAPER_TRADE mode")
        intent = allocation.order
        bars = self.series[intent.market]
        snapshot = next((bar for bar in reversed(bars) if bar.closed_at <= self.as_of), None)
        if (snapshot is None or snapshot.closed_at != self.as_of or snapshot.close != allocation.price
                or intent.quantity is None or not intent.quantity.is_finite() or intent.quantity <= 0
                or intent.side not in (Side.BUY, Side.SELL)
                or not allocation.fee.is_finite() or allocation.fee < 0):
            raise ValueError("invalid or stale mock fill")
        return Fill(intent.client_order_id, intent.market, intent.side, intent.quantity,
                    allocation.price, allocation.fee, self.as_of)
