"""Deterministic OHLCV fixtures generated entirely in memory."""
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from random import Random

from trading_contest.models import Candle


def scenario(name: str, length: int = 1000) -> list[Candle]:
    rng = Random(4219)
    start = datetime(2000, 1, 1, tzinfo=timezone.utc)
    bars = []
    close = Decimal(10000)
    for index in range(length):
        opening = close
        noise = rng.randint(-25, 25)
        if name == "bull":
            change = 18 + noise
        elif name == "bear":
            change = -8 + noise
        elif name == "sideways":
            change = (10000 - opening) / 6 + noise
        elif name == "volatile":
            change = rng.randint(-180, 180) + (360 if index % 40 < 20 else -360)
        else:
            raise ValueError(name)
        close = max(Decimal(1000), opening + change)
        bars.append(Candle(
            f"SYNTHETIC-{name.upper()}", "1h", start + timedelta(hours=index + 1),
            opening, max(opening, close) + rng.randint(5, 35),
            min(opening, close) - rng.randint(5, 35), close,
            Decimal(rng.randint(100, 5000)),
        ))
    return bars
