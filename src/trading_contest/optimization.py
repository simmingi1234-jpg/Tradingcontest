"""Deterministic search over candidates evaluated on pre-test segments."""
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from itertools import product
from types import MappingProxyType
from typing import Protocol, TypeAlias

from .backtest import BacktestResult

Parameter: TypeAlias = int | Decimal
Parameters: TypeAlias = Mapping[str, Parameter]
SearchSpace: TypeAlias = Mapping[str, Sequence[Parameter]]
Evaluator: TypeAlias = Callable[[Parameters], tuple[BacktestResult, BacktestResult]]


def parameter_grid(ranges: SearchSpace) -> Iterable[Parameters]:
    names = sorted(ranges)
    if any(not ranges[name] for name in names):
        raise ValueError("parameter ranges must be nonempty")
    for values in product(*(ranges[name] for name in names)):
        yield MappingProxyType(dict(zip(names, values)))


@dataclass(frozen=True)
class ReturnDrawdownFitness:
    drawdown_weight: Decimal = Decimal(1)

    def __post_init__(self):
        if not self.drawdown_weight.is_finite() or self.drawdown_weight < 0:
            raise ValueError("drawdown weight must be finite and nonnegative")

    def __call__(self, train: BacktestResult, validation: BacktestResult) -> Decimal:
        return (
            train.total_return + validation.total_return
            - self.drawdown_weight * (train.max_drawdown + validation.max_drawdown)
        ) / 2


@dataclass(frozen=True)
class OptimizationResult:
    parameters: Parameters
    score: Decimal
    train: BacktestResult
    validation: BacktestResult
    candidates_evaluated: int


class Optimizer(Protocol):
    def optimize(
        self, ranges: SearchSpace, evaluate: Evaluator
    ) -> OptimizationResult: ...


class GridSearch:
    def __init__(self, fitness: ReturnDrawdownFitness = ReturnDrawdownFitness()):
        self.fitness = fitness

    def optimize(
        self, ranges: SearchSpace, evaluate: Evaluator
    ) -> OptimizationResult:
        best = None
        count = 0
        for parameters in parameter_grid(ranges):
            train, validation = evaluate(parameters)
            score = self.fitness(train, validation)
            count += 1
            if best is None or score > best[1]:
                best = MappingProxyType(dict(parameters)), score, train, validation
        if best is None:
            raise ValueError("at least one candidate is required")
        return OptimizationResult(*best, count)
