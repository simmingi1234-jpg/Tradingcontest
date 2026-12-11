from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from ..models import Candle, Decision, Side
from ..regime import MarketState, Regime


@dataclass(frozen=True, slots=True)
class StrategyContext:
    candles: Sequence[Candle]
    regime: Regime | MarketState | None
    has_position: bool = False
    has_entered: bool = False

    def decision(self, strategy: str, side: Side | None, rationale: str) -> Decision:
        last = self.candles[-1]
        return Decision(strategy, last.market, side, rationale, last.closed_at)


class Strategy(Protocol):
    @property
    def name(self) -> str: ...

    def decide(self, context: StrategyContext) -> Decision:
        """Evaluate a nonempty sequence ending at the decision candle."""
        ...
