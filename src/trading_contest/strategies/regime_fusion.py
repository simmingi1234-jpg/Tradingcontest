"""Regime-based routing with explicit opt-in to offline model confirmation."""
from dataclasses import dataclass

from ..models import Decision, Side
from ..regime import MarketState, Regime
from .base import Strategy, StrategyContext
from .esn_signal import EsnSignal
from .mean_reversion import MeanReversion
from .trend_following import TrendFollowing
from .volatility_breakout import VolatilityBreakout


@dataclass(frozen=True)
class RegimeFusion:
    trend: Strategy = TrendFollowing()
    mean: Strategy = MeanReversion()
    breakout: Strategy = VolatilityBreakout()
    model: EsnSignal | None = None
    offline_model_enabled: bool = False
    name = "regime_fusion"

    def __post_init__(self):
        if self.offline_model_enabled and self.model is None:
            raise ValueError("offline model confirmation requires a fitted model strategy")

    def decide(self, context: StrategyContext) -> Decision:
        state = context.regime
        if state in (Regime.BEAR, MarketState.BEAR_LOW, MarketState.BEAR_HIGH):
            side = Side.SELL if context.has_position else None
            return context.decision(self.name, side, "Bear regime: reduce exposure")
        if state in (Regime.UNKNOWN, MarketState.UNKNOWN, None):
            return context.decision(self.name, None, "Regime unavailable")
        if state in (MarketState.BULL_HIGH, MarketState.SIDEWAYS_HIGH):
            strategy = self.breakout
        elif state in (Regime.BULL, MarketState.BULL_LOW):
            strategy = self.trend
        else:
            strategy = self.mean
        rule = strategy.decide(context)
        rationale = f"{state}/{strategy.name}: {rule.rationale}"
        side = rule.side
        if side == Side.BUY and self.offline_model_enabled:
            model = self.model.decide(context)
            if model.side != Side.BUY:
                side = None
            rationale += f"; model={model.rationale}"
        return context.decision(self.name, side, rationale)
