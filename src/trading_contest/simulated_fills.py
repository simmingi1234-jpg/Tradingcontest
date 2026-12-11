"""Execution assumptions for local simulations only."""
from dataclasses import dataclass
from decimal import Decimal, ROUND_DOWN

from .backtest import BacktestConfig
from .models import OrderIntent, Side


@dataclass(frozen=True)
class FillPolicy:
    delay_bars: int = 0
    attempts: int = 1
    failed_attempts: int = 0
    max_quantity: Decimal | None = None
    quantity_places: int = 8
    min_notional: Decimal = Decimal(0)

    def __post_init__(self):
        if (self.delay_bars < 0 or self.attempts < 1 or self.failed_attempts < 0
                or not 0 <= self.quantity_places <= 8
                or not self.min_notional.is_finite() or self.min_notional < 0
                or (self.max_quantity is not None
                    and (not self.max_quantity.is_finite() or self.max_quantity < 0))):
            raise ValueError("invalid simulated fill settings")

    def price(self, side: Side, mark: Decimal, costs: BacktestConfig) -> Decimal:
        friction = costs.slippage + costs.spread / 2
        return mark * (1 + friction if side == Side.BUY else 1 - friction)

    def quantity(self, order: OrderIntent, available: Decimal, price: Decimal,
                 minimum: Decimal, attempt: int) -> Decimal:
        if attempt <= self.failed_attempts:
            return Decimal(0)
        quantity = min(order.quantity, available)
        if self.max_quantity is not None:
            quantity = min(quantity, self.max_quantity)
        quantity = quantity.quantize(Decimal(1).scaleb(-self.quantity_places), rounding=ROUND_DOWN)
        return quantity if quantity * price >= max(minimum, self.min_notional) else Decimal(0)
