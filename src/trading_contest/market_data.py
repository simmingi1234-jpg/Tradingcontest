"""Collection and persistence of completed candles."""
from collections.abc import Sequence
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Protocol

from ._sqlite import transaction, utc_text
from .models import Candle


class CandleSource(Protocol):
    async def fetch(self, market: str, interval: str, count: int) -> Sequence[Candle]: ...


class CandleStore(Protocol):
    def upsert(self, candles: Sequence[Candle]) -> None: ...
    def load(self, market: str, interval: str) -> Sequence[Candle]: ...


class SqliteCandleStore:
    """Keep Decimal values exact and use UTC for keys and range queries."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        with transaction(self.path) as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS candles (
                    market TEXT NOT NULL, interval TEXT NOT NULL, closed_at TEXT NOT NULL,
                    open TEXT NOT NULL, high TEXT NOT NULL, low TEXT NOT NULL,
                    close TEXT NOT NULL, volume TEXT,
                    PRIMARY KEY (market, interval, closed_at)
                )
            """)

    def upsert(self, candles: Sequence[Candle]) -> None:
        with transaction(self.path) as db:
            db.executemany("""
                INSERT INTO candles VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(market, interval, closed_at) DO UPDATE SET
                    open=excluded.open, high=excluded.high, low=excluded.low,
                    close=excluded.close, volume=excluded.volume
            """, (self._row(bar) for bar in candles))

    @staticmethod
    def _row(bar: Candle) -> tuple:
        prices = (bar.open, bar.high, bar.low, bar.close)
        if (not bar.market.strip() or not bar.interval.strip()
                or any(price is None or not price.is_finite() or price <= 0 for price in prices)
                or bar.low > min(bar.open, bar.close) or bar.high < max(bar.open, bar.close)
                or bar.volume is not None and (not bar.volume.is_finite() or bar.volume < 0)):
            raise ValueError("invalid candle")
        return (bar.market, bar.interval, utc_text(bar.closed_at), *map(str, prices),
                None if bar.volume is None else str(bar.volume))

    def load(
        self, market: str, interval: str, *,
        start: datetime | None = None, end: datetime | None = None,
    ) -> tuple[Candle, ...]:
        """Select by close time using inclusive start and exclusive end."""
        clauses = ["market = ?", "interval = ?"]
        values = [market, interval]
        if start is not None:
            clauses.append("closed_at >= ?")
            values.append(utc_text(start))
        if end is not None:
            clauses.append("closed_at < ?")
            values.append(utc_text(end))
        with transaction(self.path) as db:
            rows = db.execute(
                "SELECT * FROM candles WHERE " + " AND ".join(clauses) + " ORDER BY closed_at",
                values,
            ).fetchall()
        return tuple(Candle(
            market, interval, datetime.fromisoformat(closed_at),
            Decimal(opening), Decimal(high), Decimal(low), Decimal(close),
            None if volume is None else Decimal(volume),
        ) for market, interval, closed_at, opening, high, low, close, volume in rows)
