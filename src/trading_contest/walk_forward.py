"""Rolling out-of-sample evaluation, with cost sensitivity on frozen settings."""
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal

from .backtest import BacktestConfig, BacktestResult, NextOpenBacktester
from .models import Candle
from .optimization import (
    GridSearch, OptimizationResult, Optimizer, Parameters, SearchSpace,
)
from .portfolio import PortfolioAllocator
from .portfolio_backtest import PortfolioBacktester, PortfolioResult
from .regime import RegimeClassifier, SixStateClassifier
from .risk import LongOnlyRiskManager, RiskConfig
from .simulated_fills import FillPolicy
from .strategies.base import Strategy
from .strategies.buy_and_hold import BuyAndHold
from .strategies.mean_reversion import MeanReversion
from .strategies.trend_following import TrendFollowing
from .strategies.volatility_breakout import VolatilityBreakout


@dataclass(frozen=True)
class WalkForwardConfig:
    train_bars: int
    validation_bars: int
    test_bars: int

    def __post_init__(self):
        if min(self.train_bars, self.validation_bars, self.test_bars) < 2:
            raise ValueError("each segment needs at least two bars")


@dataclass(frozen=True)
class Fold:
    train_start: int
    validation_start: int
    test_start: int
    end: int


@dataclass(frozen=True)
class StrategySearch:
    name: str
    create: Callable[..., Strategy]
    ranges: SearchSpace


def default_searches() -> tuple[StrategySearch, ...]:
    """Illustrative synthetic-test ranges; calibrate before using real data."""
    return (
        StrategySearch("trend_following", TrendFollowing, {
            "fast_period": (12, 20), "slow_period": (40, 50),
            "momentum_bars": (6, 10),
        }),
        StrategySearch("mean_reversion", MeanReversion, {
            "period": (10, 14, 20), "entry_rsi": (Decimal(25), Decimal(30), Decimal(35)),
        }),
        StrategySearch("volatility_breakout", VolatilityBreakout, {
            "atr_period": (10, 14), "range_bars": (8, 16),
            "entry_atr": (Decimal("0.05"), Decimal("0.15")),
        }),
    )


@dataclass(frozen=True)
class CostEvaluation:
    config: BacktestConfig
    optimized: Mapping[str, BacktestResult]
    baselines: Mapping[str, BacktestResult]


@dataclass(frozen=True)
class FoldEvaluation:
    split: Fold
    selected: Mapping[str, OptimizationResult]
    costs: tuple[CostEvaluation, ...]


@dataclass(frozen=True)
class ContinuousEvaluation:
    independent: tuple[FoldEvaluation, ...]
    independent_accounts: tuple[PortfolioResult, ...]
    continuous: PortfolioResult


class WalkForwardValidator:
    def __init__(
        self, windows: WalkForwardConfig, *,
        optimizer: Optimizer | None = None,
        costs: BacktestConfig = BacktestConfig(),
        risk: RiskConfig = RiskConfig(),
        classifier: RegimeClassifier | None = None,
    ):
        self.windows = windows
        self.optimizer = optimizer if optimizer is not None else GridSearch()
        self.costs = costs
        self.risk = risk
        self.classifier = classifier if classifier is not None else SixStateClassifier()

    def splits(self, count: int) -> tuple[Fold, ...]:
        train = self.windows.train_bars
        validation = self.windows.validation_bars
        test = self.windows.test_bars
        width = train + validation + test
        if count < width:
            raise ValueError("insufficient candles for one complete fold")
        return tuple(Fold(i, i + train, i + train + validation, i + width)
                     for i in range(0, count - width + 1, test))

    def run(
        self, candles: Sequence[Candle], *,
        searches: Sequence[StrategySearch] | None = None,
        baselines: Sequence[Callable[[], Strategy]] = (
            BuyAndHold, TrendFollowing, MeanReversion, VolatilityBreakout
        ),
        sensitivity: Sequence[BacktestConfig] = (),
    ) -> tuple[FoldEvaluation, ...]:
        searches = default_searches() if searches is None else tuple(searches)
        if len({search.name for search in searches}) != len(searches):
            raise ValueError("search names must be unique")
        costs = tuple(dict.fromkeys((self.costs, *sensitivity)))
        return tuple(self._evaluate_fold(candles, fold, searches, baselines, costs)
                     for fold in self.splits(len(candles)))

    def _engine(self, costs: BacktestConfig) -> NextOpenBacktester:
        return NextOpenBacktester(costs, LongOnlyRiskManager(self.risk), self.classifier)

    def run_continuous(
        self, candles: Sequence[Candle], search: StrategySearch, *,
        folds: Sequence[Fold] | None = None, fills: FillPolicy = FillPolicy(),
    ) -> ContinuousEvaluation:
        """Freeze settings per fold and give overlapping bars to the earliest test."""
        if not candles or not candles[0].market.startswith("SYNTHETIC-"):
            raise ValueError("synthetic candles required")
        folds = self.splits(len(candles)) if folds is None else tuple(folds)
        if not folds:
            raise ValueError("at least one fold required")
        timelines = {}
        comparisons = []
        accounts = []
        engine = PortfolioBacktester(
            allocator=PortfolioAllocator(self.risk, cash_reserve=Decimal(0)), costs=self.costs,
            fills=fills, classifier=self.classifier,
        )
        last_end = folds[0].test_start
        previous_start = -1
        for fold in folds:
            if not (0 <= fold.train_start < fold.validation_start < fold.test_start
                    < fold.end <= len(candles)
                    and previous_start < fold.test_start <= last_end):
                raise ValueError("ordered folds with contiguous or overlapping test windows required")
            evaluated = self._evaluate_fold(candles, fold, (search,), (), (self.costs,))
            comparisons.append(evaluated)
            parameters = evaluated.selected[search.name].parameters
            strategy = search.create(**parameters)
            market = candles[0].market
            accounts.append(engine.run(
                {market: candles[fold.train_start:fold.end]}, {market: search.create(**parameters)},
                trade_from=candles[fold.test_start].closed_at,
            ))
            for index in range(max(last_end, fold.test_start), fold.end):
                timelines[candles[index].closed_at] = strategy, fold.train_start
            previous_start = fold.test_start
            last_end = max(last_end, fold.end)

        continuous = engine._run(
            {candles[0].market: candles[:last_end]}, lambda _market, at: timelines.get(at),
            trade_from=candles[folds[0].test_start].closed_at,
        )
        return ContinuousEvaluation(tuple(comparisons), tuple(accounts), continuous)

    def _evaluate_fold(
        self, candles: Sequence[Candle], fold: Fold,
        searches: Sequence[StrategySearch], baselines: Sequence[Callable[[], Strategy]],
        costs: Sequence[BacktestConfig],
    ) -> FoldEvaluation:
        train = candles[fold.train_start:fold.validation_start]
        pretest = candles[fold.train_start:fold.test_start]
        engine = self._engine(self.costs)
        selected = {}
        for search in searches:
            def evaluate(parameters: Parameters, *, create=search.create):
                return (
                    engine.run(create(**parameters), train),
                    engine.run(create(**parameters), pretest, trade_start=len(train)),
                )

            selected[search.name] = self.optimizer.optimize(
                search.ranges, evaluate
            )

        test_history = candles[fold.train_start:fold.end]
        evaluations = []
        for cost in costs:
            engine = self._engine(cost)
            optimized = {
                search.name: engine.run(
                    search.create(**selected[search.name].parameters), test_history,
                    trade_start=len(pretest),
                )
                for search in searches
            }
            baseline_results = [
                engine.run(create(), test_history, trade_start=len(pretest))
                for create in baselines
            ]
            by_name = {result.strategy: result for result in baseline_results}
            if len(by_name) != len(baseline_results):
                raise ValueError("baseline names must be unique")
            evaluations.append(CostEvaluation(cost, optimized, by_name))
        return FoldEvaluation(fold, selected, tuple(evaluations))
