"""Local analysis modes; mock execution is handled separately."""
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from enum import StrEnum

from .backtest import BacktestResult, NextOpenBacktester
from .models import Candle, Decision
from .portfolio import Allocation, PortfolioAllocator
from .regime import SixStateClassifier
from .strategies.base import Strategy, StrategyContext
from .strategies.regime_fusion import RegimeFusion


class ExecutionMode(StrEnum):
    TEST = "TEST"
    BACKTEST = "BACKTEST"
    DRY_RUN = "DRY_RUN"
    PAPER_TRADE = "PAPER_TRADE"


@dataclass(frozen=True)
class Preview:
    decisions: tuple[Decision, ...]
    allocations: tuple[Allocation, ...]


class LocalRunner:
    def __init__(self, mode: ExecutionMode, allocator: PortfolioAllocator | None = None):
        self.mode = ExecutionMode(mode)
        self.allocator = PortfolioAllocator() if allocator is None else allocator

    def backtest(self, strategy: Strategy, candles: Sequence[Candle]) -> BacktestResult:
        if self.mode != ExecutionMode.BACKTEST:
            raise ValueError("historical simulation requires BACKTEST mode")
        return NextOpenBacktester(risk=self.allocator.risk).run(strategy, candles)

    def preview(
        self, histories: Mapping[str, Sequence[Candle]], cash: Decimal,
        holdings: Mapping[str, Decimal], *, fee_rate: Decimal = Decimal(0),
        entries_blocked: bool = False,
    ) -> Preview:
        if self.mode == ExecutionMode.BACKTEST:
            raise ValueError("BACKTEST uses the historical simulation entry point")
        classifier = SixStateClassifier()
        strategy = RegimeFusion()
        marks = {}
        decisions = []
        if any(not history for history in histories.values()):
            raise ValueError("nonempty candle histories required")
        if len({history[-1].closed_at for history in histories.values()}) > 1:
            raise ValueError("market marks must share an observation time")
        for market, history in sorted(histories.items()):
            if any(bar.market != market or bar.interval != history[-1].interval for bar in history):
                raise ValueError("history must match the market and interval")
            if any(a.closed_at >= b.closed_at for a, b in zip(history, history[1:])):
                raise ValueError("history must be strictly chronological")
            marks[market] = history[-1].close
            decisions.append(strategy.decide(StrategyContext(
                history, classifier.classify(history), holdings.get(market, 0) > 0,
            )))
        allocations = ()
        if self.mode != ExecutionMode.TEST:
            allocations = self.allocator.plan(
                decisions, cash, holdings, marks, fee_rate=fee_rate,
                entries_blocked=entries_blocked,
            )
        return Preview(tuple(decisions), allocations)
