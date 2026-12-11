"""Temporal GA selection for an offline candle ESN."""
from collections.abc import Sequence
from dataclasses import dataclass, replace

from .backtest import NextOpenBacktester
from .esn import CandleEsn, EsnConfig
from .genetic import GeneticSearch
from .models import Candle
from .optimization import OptimizationResult, Optimizer, Parameters, SearchSpace
from .strategies.esn_signal import EsnSignal
from .targets import TargetConfig


@dataclass(frozen=True)
class HybridFit:
    model: CandleEsn
    selection: OptimizationResult


class HybridGaEsn:
    def __init__(
        self, *, esn: EsnConfig = EsnConfig(), targets: TargetConfig = TargetConfig(),
        optimizer: Optimizer | None = None, engine: NextOpenBacktester | None = None,
    ):
        self.esn = esn
        self.targets = targets
        self.optimizer = GeneticSearch() if optimizer is None else optimizer
        self.engine = NextOpenBacktester() if engine is None else engine

    def fit(
        self, training: Sequence[Candle], validation: Sequence[Candle], *,
        inner_train_bars: int, ranges: SearchSpace,
    ) -> HybridFit:
        if not 0 < inner_train_bars < len(training) or len(validation) < 2:
            raise ValueError("train, inner holdout and validation are required")
        if training[-1].closed_at >= validation[0].closed_at:
            raise ValueError("validation must follow training")
        train = tuple(training)
        validation_history = (*train, *validation)

        def model_for(data: Sequence[Candle], parameters: Parameters) -> CandleEsn:
            return CandleEsn.fit(data, esn=replace(self.esn, **parameters), targets=self.targets)

        def evaluate(parameters: Parameters):
            inner = model_for(train[:inner_train_bars], parameters)
            outer = model_for(train, parameters)
            return (
                self.engine.run(EsnSignal(inner), train, trade_start=inner_train_bars),
                self.engine.run(EsnSignal(outer), validation_history, trade_start=len(train)),
            )

        selection = self.optimizer.optimize(ranges, evaluate)
        return HybridFit(model_for(train, selection.parameters), selection)
