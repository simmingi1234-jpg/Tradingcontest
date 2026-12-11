"""Bounded in-memory result caching and measurement for deterministic research."""
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from decimal import getcontext
from functools import lru_cache
from time import perf_counter
import tracemalloc

from .backtest import BacktestResult, NextOpenBacktester
from .models import Candle
from .regime import EmaAtrClassifier, SixStateClassifier
from .risk import LongOnlyRiskManager
from .strategies.base import Strategy
from .strategies.buy_and_hold import BuyAndHold
from .strategies.esn_signal import EsnSignal
from .strategies.mean_reversion import MeanReversion
from .strategies.trend_following import TrendFollowing
from .strategies.volatility_breakout import VolatilityBreakout


class BacktestCache:
    def __init__(self, max_results: int = 8):
        if max_results < 1:
            raise ValueError("cache capacity must be positive")
        self._cached = lru_cache(maxsize=max_results)(self._run)

    @staticmethod
    def _run(strategy, candles, trade_start, costs, risk, classifier, regime, decimal_context):
        engine = NextOpenBacktester(costs, LongOnlyRiskManager(risk), classifier(regime),
                                    incremental=True)
        return engine.run(strategy, candles, trade_start=trade_start)

    def run(self, engine: NextOpenBacktester, strategy: Strategy, candles: Sequence[Candle],
            *, trade_start: int = 0) -> BacktestResult:
        if (type(engine) is not NextOpenBacktester or not engine.incremental
                or type(engine.risk) is not LongOnlyRiskManager
                or type(engine.classifier) not in (EmaAtrClassifier, SixStateClassifier)
                or type(strategy) not in (BuyAndHold, EsnSignal, MeanReversion, TrendFollowing,
                                          VolatilityBreakout)):
            return engine.run(strategy, candles, trade_start=trade_start)
        context = getcontext()
        decimal_key = (context.prec, context.rounding, context.Emin, context.Emax,
                       context.clamp, tuple(context.traps.items()))
        return self._cached(strategy, tuple(candles), trade_start, engine.config,
                            engine.risk.config, type(engine.classifier), engine.classifier.config,
                            decimal_key)

    def info(self):
        return self._cached.cache_info()


@dataclass(frozen=True)
class Measurement:
    seconds: float
    peak_bytes: int


def measure_backtest(run: Callable[[], BacktestResult]) -> tuple[BacktestResult, Measurement]:
    if tracemalloc.is_tracing():
        raise RuntimeError("benchmark requires its own tracemalloc session")
    tracemalloc.start()
    started = perf_counter()
    try:
        result = run()
        elapsed = perf_counter() - started
        _, peak = tracemalloc.get_traced_memory()
        return result, Measurement(elapsed, peak)
    finally:
        tracemalloc.stop()
