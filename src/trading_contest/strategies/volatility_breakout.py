from dataclasses import dataclass
from decimal import Decimal

from ..indicators import DecimalIndicators
from ..models import Decision, Side
from .base import StrategyContext


@dataclass(frozen=True)
class VolatilityBreakout:
    atr_period: int = 14
    range_bars: int = 10
    entry_atr: Decimal = Decimal("0.05")
    exit_atr: Decimal = Decimal("0.05")
    name = "volatility_breakout"

    def __post_init__(self):
        if not (self.atr_period > 0 and self.range_bars > 0
                and self.entry_atr >= 0 and self.exit_atr >= 0):
            raise ValueError("invalid breakout settings")

    def decide(self, context: StrategyContext) -> Decision:
        past = context.candles[:-1]
        atr = DecimalIndicators().atr(past, self.atr_period)
        window = past[-self.range_bars:]
        price = context.candles[-1].close
        if (atr is None or len(window) < self.range_bars or price is None
                or not price.is_finite() or any(
                    bar.high is None or bar.low is None or not bar.high.is_finite()
                    or not bar.low.is_finite() for bar in window
                )):
            return context.decision(self.name, None, "ATR or prior price range unavailable")
        upper = max(bar.high for bar in window) + self.entry_atr * atr
        lower = min(bar.low for bar in window) - self.exit_atr * atr
        details = f"close={price:.4f}, upper={upper:.4f}, lower={lower:.4f}"
        if not context.has_position and price > upper:
            return context.decision(self.name, Side.BUY, f"Upper breakout. {details}")
        if context.has_position and price < lower:
            return context.decision(self.name, Side.SELL, f"Lower breakout. {details}")
        return context.decision(self.name, None, f"No range breakout. {details}")
