from dataclasses import dataclass

from ..models import Decision, Side
from .base import StrategyContext


@dataclass(frozen=True)
class BuyAndHold:
    entry_after_bars: int = 1
    name = "buy_and_hold"

    def __post_init__(self):
        if self.entry_after_bars < 1:
            raise ValueError("entry_after_bars must be positive")

    def decide(self, context: StrategyContext) -> Decision:
        if (not context.has_position and not context.has_entered
                and len(context.candles) >= self.entry_after_bars):
            return context.decision(self.name, Side.BUY, "One-time benchmark entry")
        return context.decision(self.name, None, "Hold benchmark or wait for entry window")
