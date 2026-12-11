"""Optional offline strategy for a pre-fitted candle ESN."""
from dataclasses import dataclass
from math import isfinite

from ..candle_history import CandleHistory
from ..esn import CandleEsn
from ..models import Decision, Side
from .base import StrategyContext


@dataclass(frozen=True)
class EsnSignal:
    model: CandleEsn
    buy_threshold: float = 0.30
    sell_threshold: float = -0.30
    name = "esn_signal"

    def __post_init__(self):
        if not (isfinite(self.buy_threshold) and isfinite(self.sell_threshold)
                and self.sell_threshold < self.buy_threshold):
            raise ValueError("invalid ESN signal thresholds")

    def decide(self, context: StrategyContext) -> Decision:
        last = context.candles[-1]
        if last.closed_at <= self.model.trained_through:
            return context.decision(self.name, None, "ESN training window")
        if isinstance(context.candles, CandleHistory):
            score = self.model.latest_prediction(context.candles)
        else:
            observed = tuple(bar for bar in context.candles
                             if bar.closed_at > self.model.trained_through)
            score = self.model.predict(observed)[-1]
        side = None
        if not context.has_position and score >= self.buy_threshold:
            side = Side.BUY
        elif context.has_position and score <= self.sell_threshold:
            side = Side.SELL
        return context.decision(self.name, side, f"ESN turning point score={score:.6f}")
