"""Offline-only turning points and time-bounded supervision labels."""
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from itertools import pairwise

from .models import Candle


@dataclass(frozen=True)
class TargetConfig:
    smoothing: int = 3
    radius: int = 3
    min_log_move: Decimal = Decimal("0.005")
    min_separation: int = 4
    half_width: int = 4

    def __post_init__(self):
        if min(self.smoothing, self.radius, self.min_separation, self.half_width) < 1:
            raise ValueError("target windows must be positive")
        if not self.min_log_move.is_finite() or self.min_log_move < 0:
            raise ValueError("minimum log move must be finite and nonnegative")


@dataclass(frozen=True)
class TurningPoint:
    index: int
    confirmed_index: int
    direction: int  # +1 at a trough, -1 at a peak


@dataclass(frozen=True)
class TriangleTarget:
    index: int
    available_index: int
    value: Decimal


def _smoothed(candles: Sequence[Candle], period: int) -> list[Decimal | None]:
    if any(
        a.closed_at >= b.closed_at or a.market != b.market or a.interval != b.interval
        for a, b in pairwise(candles)
    ):
        raise ValueError("expected one chronological candle series")
    logs = [
        bar.close.ln()
        if bar.close is not None and bar.close.is_finite() and bar.close > 0 else None
        for bar in candles
    ]
    smooth = [None] * len(logs)
    for index in range(period - 1, len(logs)):
        window = logs[index - period + 1:index + 1]
        if None not in window:
            smooth[index] = sum(window) / period
    return smooth


def _turns(smooth: Sequence[Decimal | None], c: TargetConfig) -> tuple[TurningPoint, ...]:
    points = []
    for index in range(c.radius, len(smooth) - c.radius):
        if points and index - points[-1].index < c.min_separation:
            continue
        left = smooth[index - c.radius:index]
        right = smooth[index + 1:index + c.radius + 1]
        value = smooth[index]
        if value is None or None in left or None in right:
            continue
        if (value < min(left) and value < min(right)
                and min(max(left), max(right)) - value >= c.min_log_move):
            points.append(TurningPoint(index, index + c.radius, 1))
        elif (value > max(left) and value > max(right)
              and value - max(min(left), min(right)) >= c.min_log_move):
            points.append(TurningPoint(index, index + c.radius, -1))
    return tuple(points)


def turning_points(
    candles: Sequence[Candle], config: TargetConfig = TargetConfig()
) -> tuple[TurningPoint, ...]:
    return _turns(_smoothed(candles, config.smoothing), config)


def triangle_targets(
    training_candles: Sequence[Candle], config: TargetConfig = TargetConfig()
) -> tuple[TriangleTarget, ...]:
    """Emit labels only when their entire observation window is inside this slice."""
    c = config
    smooth = _smoothed(training_candles, c.smoothing)
    points = _turns(smooth, c)
    reach = c.half_width + c.radius
    labels = []
    nearest = 0
    for index in range(reach, len(smooth) - reach):
        available = index + reach
        if None in smooth[index - reach:available + 1]:
            continue
        while (nearest + 1 < len(points)
               and abs(points[nearest + 1].index - index) < abs(points[nearest].index - index)):
            nearest += 1
        value = Decimal(0)
        if points:
            point = points[nearest]
            distance = abs(point.index - index)
            if distance < c.half_width:
                value = point.direction * Decimal(c.half_width - distance) / c.half_width
        labels.append(TriangleTarget(index, available, value))
    return tuple(labels)
