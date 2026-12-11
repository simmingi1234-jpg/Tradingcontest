"""Versioned, typed JSON for synthetic research artifacts."""
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass
from datetime import datetime
from decimal import Decimal
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from ._sqlite import utc_text
from .backtest import BacktestConfig, BacktestResult
from .esn import CandleEsn, EsnConfig, FittedEsn, Reservoir
from .genetic import GeneticConfig
from .models import Candle, Decision, Fill, Side
from .optimization import OptimizationResult
from .portfolio_backtest import AccountMark, Performance, PortfolioResult
from .risk import RiskConfig
from .targets import TargetConfig


@dataclass(frozen=True)
class TrainingData:
    market: str
    interval: str
    start: datetime
    end: datetime
    count: int
    digest: str

    @classmethod
    def from_candles(cls, candles: Sequence[Candle]) -> "TrainingData":
        if not candles:
            raise ValueError("training data is empty")
        first, last = candles[0], candles[-1]
        if (not first.market.startswith("SYNTHETIC-")
                or any((bar.market, bar.interval) != (first.market, first.interval)
                       for bar in candles)
                or any(a.closed_at >= b.closed_at for a, b in zip(candles, candles[1:]))):
            raise ValueError("ordered synthetic training data required")
        digest = sha256(_json(_encode(tuple(candles))).encode()).hexdigest()
        return cls(first.market, first.interval, first.closed_at, last.closed_at, len(candles), digest)


@dataclass(frozen=True)
class Experiment:
    version: str
    training: TrainingData
    seeds: Mapping[str, int]
    settings: Mapping[str, object]
    strategy_parameters: Mapping[str, Mapping[str, object]]
    optimization: OptimizationResult | None = None
    model: CandleEsn | None = None
    results: Mapping[str, BacktestResult | PortfolioResult] | None = None

    def __post_init__(self):
        data = self.training
        if (not self.version.strip() or not data.market.startswith("SYNTHETIC-")
                or data.count < 1 or data.start > data.end
                or len(data.digest) != 64 or not self.seeds
                or any(type(seed) is not int for seed in self.seeds.values())):
            raise ValueError("invalid synthetic experiment metadata")
        if self.model is not None and (
            self.model.market, self.model.interval, self.model.trained_through
        ) != (data.market, data.interval, data.end):
            raise ValueError("model and training metadata do not match")


_TYPES = {cls.__name__: cls for cls in (
    Experiment, TrainingData, Candle, CandleEsn, FittedEsn, Reservoir, Decision, Fill,
    OptimizationResult, BacktestResult, EsnConfig, GeneticConfig, BacktestConfig,
    RiskConfig, TargetConfig, AccountMark, Performance, PortfolioResult,
)}


def _json(value: object) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)


def _encode(value):
    if isinstance(value, Decimal):
        return ["decimal", str(value)]
    if isinstance(value, datetime):
        return ["datetime", utc_text(value)]
    if isinstance(value, Side):
        return ["side", value.value]
    if is_dataclass(value) and type(value) in _TYPES.values():
        return [type(value).__name__, {f.name: _encode(getattr(value, f.name)) for f in fields(value)}]
    if isinstance(value, Mapping):
        if all(isinstance(key, str) for key in value):
            return ["mapping", {key: _encode(item) for key, item in value.items()}]
        return ["pairs", [[_encode(key), _encode(item)] for key, item in value.items()]]
    if isinstance(value, (tuple, list)):
        return [type(value).__name__, [_encode(item) for item in value]]
    if value is None or type(value) in (str, bool, int, float):
        return value
    raise TypeError(f"unsupported experiment value {type(value).__name__}")


def _decode(value):
    if not isinstance(value, list):
        if value is None or type(value) in (str, bool, int, float):
            return value
        raise ValueError("invalid experiment value")
    kind, payload = value
    if kind == "decimal":
        return Decimal(payload)
    if kind == "datetime":
        return datetime.fromisoformat(payload)
    if kind == "side":
        return Side(payload)
    if kind in ("list", "tuple"):
        items = [_decode(item) for item in payload]
        return tuple(items) if kind == "tuple" else items
    if kind == "pairs":
        return {_decode(key): _decode(item) for key, item in payload}
    if kind != "mapping" and kind not in _TYPES:
        raise ValueError(f"unknown experiment type {kind}")
    items = {key: _decode(item) for key, item in payload.items()}
    return items if kind == "mapping" else _TYPES[kind](**items)


def save_experiment(path: str | Path, experiment: Experiment) -> None:
    path = Path(path)
    content = _json({"schema": 1, "experiment": _encode(experiment)})
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False, encoding="utf-8", mode="w") as stream:
            temporary = Path(stream.name)
            stream.write(content)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def load_experiment(path: str | Path) -> Experiment:
    content = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(content, dict) or content.get("schema") != 1:
        raise ValueError("unsupported experiment schema")
    try:
        _json(content)
        experiment = _decode(content["experiment"])
    except (TypeError, KeyError, ArithmeticError, AttributeError) as error:
        raise ValueError("invalid experiment artifact") from error
    if not isinstance(experiment, Experiment):
        raise ValueError("expected experiment artifact")
    return experiment
