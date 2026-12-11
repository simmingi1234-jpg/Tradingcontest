"""Seeded echo state network and a causal candle forecasting adapter."""
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from itertools import pairwise
from math import fsum, isfinite, sqrt, tanh
from random import Random
from statistics import fmean

from .candle_history import CandleHistory
from .indicators import log_return
from .models import Candle
from .targets import TargetConfig, triangle_targets

Vector = tuple[float, ...]
Matrix = tuple[Vector, ...]


@dataclass(frozen=True)
class EsnConfig:
    units: int = 24
    recurrent_bound: float = 0.85
    density: float = 0.15
    input_scale: float = 0.6
    leak: float = 0.5
    ridge: float = 0.01
    washout: int = 8
    seed: int = 4219

    def __post_init__(self):
        if not (self.units >= 1 and 0 <= self.recurrent_bound < 1
                and 0 < self.density <= 1 and isfinite(self.input_scale)
                and self.input_scale > 0 and 0 < self.leak <= 1
                and isfinite(self.ridge) and self.ridge > 0 and self.washout >= 0):
            raise ValueError("invalid ESN settings")


def _dot(a: Vector, b: Vector) -> float:
    return fsum(x * y for x, y in zip(a, b, strict=True))


def _ridge(rows: Sequence[Vector], targets: Sequence[float], penalty: float) -> Vector:
    """Solve the ridge normal equations by Cholesky factorization."""
    columns = tuple(zip(*rows, strict=True))
    size = len(columns)
    lower = [[0.0] * size for _ in range(size)]
    for i in range(size):
        for j in range(i + 1):
            value = _dot(columns[i], columns[j]) - fsum(
                lower[i][k] * lower[j][k] for k in range(j)
            )
            if i == j:
                lower[i][j] = sqrt(value + (penalty if i else 0.0))
            else:
                lower[i][j] = value / lower[j][j]

    observations = tuple(targets)
    rhs = [_dot(column, observations) for column in columns]
    intermediate = [0.0] * size
    for i in range(size):
        intermediate[i] = (rhs[i] - fsum(
            lower[i][j] * intermediate[j] for j in range(i)
        )) / lower[i][i]
    result = [0.0] * size
    for i in range(size - 1, -1, -1):
        result[i] = (intermediate[i] - fsum(
            lower[j][i] * result[j] for j in range(i + 1, size)
        )) / lower[i][i]
    return tuple(result)


def _vector(values: Sequence[float], dimension: int) -> Vector:
    vector = tuple(float(value) for value in values)
    if len(vector) != dimension or not all(map(isfinite, vector)):
        raise ValueError("feature dimensions must match and values must be finite")
    return vector


@dataclass(frozen=True)
class Reservoir:
    means: Vector
    scales: Vector
    incoming: Matrix
    recurrent: Matrix
    leak: float

    def step(self, row: Sequence[float], state: Vector) -> tuple[Vector, Vector]:
        values = _vector(row, len(self.means))
        x = tuple((value - mean) / scale for value, mean, scale
                  in zip(values, self.means, self.scales, strict=True))
        biased = (1.0, *x)
        next_state = tuple(
            (1 - self.leak) * prior + self.leak * tanh(_dot(w_in, biased) + _dot(w_rec, state))
            for prior, w_in, w_rec in zip(state, self.incoming, self.recurrent, strict=True)
        )
        return next_state, (*biased, *next_state)


@dataclass(frozen=True)
class FittedEsn:
    reservoir: Reservoir
    weights: Vector
    training_state: Vector

    def predict(self, features: Sequence[Sequence[float]], *, continue_training: bool = False) -> Vector:
        state = self.training_state if continue_training else (0.0,) * len(self.training_state)
        predictions = []
        for row in features:
            state, readout = self.reservoir.step(row, state)
            predictions.append(_dot(self.weights, readout))
        return tuple(predictions)


class EchoStateNetwork:
    def __init__(self, config: EsnConfig = EsnConfig()):
        self.config = config

    def fit(
        self, features: Sequence[Sequence[float]], targets: Sequence[float | None]
    ) -> FittedEsn:
        c = self.config
        if not features or not features[0] or len(features) != len(targets):
            raise ValueError("nonempty, aligned training features and targets are required")
        values = [_vector(row, len(features[0])) for row in features]
        columns = tuple(zip(*values, strict=True))
        means = tuple(fmean(column) for column in columns)
        scales = tuple(sqrt(fmean((x - mean) ** 2 for x in column)) or 1.0
                       for column, mean in zip(columns, means, strict=True))
        rng = Random(c.seed)
        incoming = tuple(tuple(rng.uniform(-c.input_scale, c.input_scale)
                               for _ in range(len(means) + 1)) for _ in range(c.units))
        raw = tuple(tuple(rng.uniform(-1, 1) if rng.random() < c.density else 0.0
                          for _ in range(c.units)) for _ in range(c.units))
        max_row_sum = max(fsum(map(abs, row)) for row in raw)
        scale = c.recurrent_bound / max_row_sum if max_row_sum else 0.0
        recurrent = tuple(tuple(value * scale for value in row) for row in raw)
        reservoir = Reservoir(means, scales, incoming, recurrent, c.leak)
        state = (0.0,) * c.units
        rows = []
        labels = []
        for i, (row, target) in enumerate(zip(values, targets, strict=True)):
            state, readout = reservoir.step(row, state)
            if target is not None and i >= c.washout:
                label = float(target)
                if not isfinite(label):
                    raise ValueError("training targets must be finite")
                rows.append(readout)
                labels.append(label)
        if len(labels) < 2:
            raise ValueError("at least two labeled samples are required after washout")
        return FittedEsn(reservoir, _ridge(rows, labels, c.ridge), state)


def candle_features(candles: Sequence[Candle], *, previous_close: Decimal | None = None) -> Matrix:
    """Use close-to-close return, close/open return and log high/low per completed bar."""
    if any(a.closed_at >= b.closed_at or a.market != b.market or a.interval != b.interval
           for a, b in pairwise(candles)):
        raise ValueError("expected one chronological candle series")
    features = []
    for candle in candles:
        change = log_return(candle.close, candle.close if previous_close is None else previous_close)
        body = log_return(candle.close, candle.open)
        span = log_return(candle.high, candle.low)
        if change is None or body is None or span is None:
            raise ValueError("features require positive finite OHLC")
        if candle.high < max(candle.open, candle.close) or candle.low > min(candle.open, candle.close):
            raise ValueError("features require consistent OHLC")
        features.append((float(change), float(body), float(span)))
        previous_close = candle.close
    return tuple(features)


@dataclass(frozen=True)
class CandleEsn:
    model: FittedEsn
    market: str
    interval: str
    trained_through: datetime
    last_close: Decimal

    @classmethod
    def fit(
        cls, training: Sequence[Candle], *, esn: EsnConfig = EsnConfig(),
        targets: TargetConfig = TargetConfig(),
    ) -> "CandleEsn":
        rows = candle_features(training)
        labels = [None] * len(rows)
        for label in triangle_targets(training, targets):
            labels[label.index] = float(label.value)
        model = EchoStateNetwork(esn).fit(rows, labels)
        last = training[-1]
        return cls(model, last.market, last.interval, last.closed_at, last.close)

    def predict(self, candles: Sequence[Candle]) -> Vector:
        if any(bar.closed_at <= self.trained_through or bar.market != self.market
               or bar.interval != self.interval for bar in candles):
            raise ValueError("prediction candles must follow training for the same series")
        rows = candle_features(candles, previous_close=self.last_close)
        return self.model.predict(rows, continue_training=True)

    def latest_prediction(self, candles: CandleHistory) -> float | None:
        def stream(bars):
            state = self.model.training_state
            previous_close = self.last_close
            previous_time = self.trained_through
            for bar in bars:
                if bar.closed_at <= self.trained_through:
                    yield None
                    continue
                if (bar.closed_at <= previous_time
                        or (bar.market, bar.interval) != (self.market, self.interval)):
                    raise ValueError("prediction candles must follow training for the same series")
                row, = candle_features((bar,), previous_close=previous_close)
                state, readout = self.model.reservoir.step(row, state)
                previous_close, previous_time = bar.close, bar.closed_at
                yield _dot(self.model.weights, readout)

        if not candles:
            return None
        return candles.series(("esn", id(self)), stream)[len(candles) - 1]
