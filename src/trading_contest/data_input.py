"""Local OHLCV imports with explicit provenance and validation."""
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from enum import StrEnum
from itertools import pairwise
import json
from pathlib import Path

from .models import Candle


class DataOrigin(StrEnum):
    SYNTHETIC = "synthetic"
    REAL = "real"


def bar_duration(interval: str) -> timedelta:
    units = {"m": "minutes", "h": "hours", "d": "days"}
    if len(interval) < 2 or interval[-1] not in units or not interval[:-1].isdecimal():
        raise ValueError("expected a positive minute, hour or day interval")
    duration = timedelta(**{units[interval[-1]]: int(interval[:-1])})
    if duration <= timedelta(0):
        raise ValueError("expected a positive interval")
    return duration


@dataclass(frozen=True)
class ValidationReport:
    market: str
    interval: str
    origin: DataOrigin
    rows: int
    accepted: int
    duplicates: int
    issues: tuple[str, ...]
    gaps: tuple[tuple[str, str, int], ...]
    minimum: int

    @property
    def valid(self) -> bool:
        return not self.issues and not self.gaps and self.accepted >= self.minimum

    def write(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({**asdict(self), "valid": self.valid},
                                        ensure_ascii=False, indent=2), encoding="utf-8")


def load_ohlcv(
    path: str | Path, *, market: str, interval: str, origin: DataOrigin,
    columns: dict[str, str] | None = None, naive_timezone: str = "UTC",
    minimum: int = 1, max_price_ratio: Decimal | None = None,
    max_volume: Decimal | None = None,
) -> tuple[tuple[Candle, ...], ValidationReport]:
    """Keep the first valid row per timestamp and report conflicting duplicates."""
    origin = DataOrigin(origin)
    if not market or market.startswith("SYNTHETIC-") != (origin == DataOrigin.SYNTHETIC):
        raise ValueError("market prefix and source provenance must agree")
    duration = bar_duration(interval)
    zones = {"UTC": timezone.utc, "KST": timezone(timedelta(hours=9))}
    if minimum < 1 or naive_timezone not in zones:
        raise ValueError("invalid minimum length or timezone")
    for bound, lower in ((max_price_ratio, 1), (max_volume, 0)):
        if bound is not None and (not bound.is_finite() or bound < lower):
            raise ValueError("invalid anomaly threshold")
    fields = ("closed_at", "open", "high", "low", "close", "volume")
    mapping = {name: name for name in fields} | (columns or {})
    if mapping.keys() != set(fields) or len(set(mapping.values())) != len(fields):
        raise ValueError("expected distinct source names for OHLCV fields")
    path = Path(path)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        if path.suffix.lower() == ".csv":
            rows = list(csv.DictReader(stream))
        elif path.suffix.lower() == ".json":
            rows = json.load(stream, parse_float=Decimal)
        else:
            raise ValueError("expected .csv or .json")
    if not isinstance(rows, list):
        raise ValueError("expected a JSON array")
    accepted = {}
    issues = []
    duplicates = 0
    for index, row in enumerate(rows, 1):
        try:
            if not isinstance(row, dict):
                raise ValueError("expected an object")
            for field, expected in (("market", market), ("interval", interval), ("origin", origin)):
                if field in row and field not in mapping.values() and row[field] != expected:
                    raise ValueError(f"input {field} does not match the declared series")
            stamp, *values = (row[mapping[name]] for name in fields)
            at = datetime.fromisoformat(stamp)
            if at.tzinfo is None:
                at = at.replace(tzinfo=zones[naive_timezone])
            at = at.astimezone(timezone.utc)
            o, h, l, c, v = (Decimal(str(value)) for value in values)
            if any(not price.is_finite() or price <= 0 for price in (o, h, l, c)):
                raise ValueError("non-positive or non-finite price")
            if not l <= min(o, c) <= max(o, c) <= h:
                raise ValueError("inconsistent OHLC")
            if not v.is_finite() or v < 0 or (max_volume is not None and v > max_volume):
                raise ValueError("abnormal volume")
            if max_price_ratio is not None and h / l > max_price_ratio:
                raise ValueError("abnormal intrabar price range")
            bar = Candle(market, interval, at, o, h, l, c, v)
            if at in accepted:
                duplicates += 1
                if accepted[at] != bar:
                    raise ValueError("conflicting duplicate")
            else:
                accepted[at] = bar
        except (ValueError, TypeError, KeyError, ArithmeticError) as error:
            issues.append(f"record {index}: {error}")
    candles = tuple(accepted[key] for key in sorted(accepted))
    gaps = []
    for previous, current in pairwise(candles):
        count, remainder = divmod(current.closed_at - previous.closed_at, duration)
        if remainder:
            issues.append(f"off-grid timestamp: {current.closed_at.isoformat()}")
        if count > 1:
            gaps.append((previous.closed_at.isoformat(), current.closed_at.isoformat(), count - 1))
        if max_price_ratio is not None and max(current.close, previous.close) / min(
            current.close, previous.close
        ) > max_price_ratio:
            issues.append(f"abnormal close change: {current.closed_at.isoformat()}")
    if len(candles) < minimum:
        issues.append(f"need {minimum} accepted candles")
    return candles, ValidationReport(market, interval, origin, len(rows), len(candles),
                                     duplicates, tuple(issues), tuple(gaps), minimum)
