"""Long-only sizing and portfolio loss controls."""
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal, ROUND_DOWN
from typing import Protocol

from .models import Decision, OrderIntent, Side


@dataclass(frozen=True, slots=True)
class Portfolio:
    available_cash: Decimal
    equity: Decimal
    positions: Mapping[str, Decimal]
    exposure: Decimal = Decimal(0)


class RiskManager(Protocol):
    def size(
        self, decision: Decision, portfolio: Portfolio, reference_price: Decimal
    ) -> OrderIntent | None: ...


@dataclass(frozen=True)
class RiskConfig:
    initial_cash: Decimal = Decimal("10000000")
    min_notional: Decimal = Decimal("5000")
    max_symbol_weight: Decimal = Decimal("0.50")
    max_total_weight: Decimal = Decimal("0.80")
    atr_period: int = 14
    stop_atr: Decimal = Decimal("3")
    max_cumulative_loss: Decimal = Decimal("0.20")

    def __post_init__(self):
        if not (self.initial_cash > 0 and self.min_notional > 0
                and 0 < self.max_symbol_weight <= self.max_total_weight <= 1
                and self.atr_period > 0 and self.stop_atr > 0
                and 0 < self.max_cumulative_loss < 1):
            raise ValueError("invalid risk settings")


class LongOnlyRiskManager:
    def __init__(self, config: RiskConfig = RiskConfig()):
        self.config = config

    def size(
        self, decision: Decision, portfolio: Portfolio, reference_price: Decimal,
        *, fee_rate: Decimal = Decimal(0), entries_blocked: bool = False,
        symbol_weight: Decimal | None = None,
    ) -> OrderIntent | None:
        if reference_price <= 0 or not 0 <= fee_rate < 1:
            raise ValueError("invalid execution price or fee")
        if decision.side is None:
            return None
        held = portfolio.positions.get(decision.market, Decimal(0))
        if decision.side == Side.SELL:
            quantity = held
        else:
            if entries_blocked:
                return None
            # Reserve cash for fees and size against equity after the fee.
            cash_room = portfolio.available_cash / (1 + fee_rate)
            symbol_weight = self.config.max_symbol_weight if symbol_weight is None else symbol_weight
            if not 0 < symbol_weight <= self.config.max_symbol_weight:
                raise ValueError("symbol cap exceeds the configured risk limit")
            total_weight = self.config.max_total_weight
            symbol_room = (portfolio.equity * symbol_weight - held * reference_price) / (
                1 + symbol_weight * fee_rate
            )
            exposure = max(portfolio.exposure, portfolio.equity - portfolio.available_cash,
                           held * reference_price)
            total_room = (portfolio.equity * total_weight - exposure) / (
                1 + total_weight * fee_rate
            )
            budget = min(cash_room, symbol_room, total_room)
            if budget < self.config.min_notional:
                return None
            quantity = (budget / reference_price).quantize(
                Decimal("0.00000001"), rounding=ROUND_DOWN
            )
        if quantity <= 0 or quantity * reference_price < self.config.min_notional:
            return None
        return OrderIntent(
            decision.market, decision.side,
            f"{decision.strategy}:{decision.market}:{decision.decided_at.isoformat()}",
            quantity=quantity,
        )

    def loss_limit_hit(self, equity: Decimal) -> bool:
        return equity <= self.config.initial_cash * (1 - self.config.max_cumulative_loss)

    def stop_price(self, entry_price: Decimal, entry_atr: Decimal | None) -> Decimal | None:
        if entry_atr is None or entry_atr <= 0:
            return None
        return entry_price - self.config.stop_atr * entry_atr
