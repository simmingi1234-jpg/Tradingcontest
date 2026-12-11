"""Conservative long-only allocation across a batch of market decisions."""
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from decimal import Decimal, ROUND_DOWN
from hashlib import sha256
from types import MappingProxyType

from ._sqlite import utc_text
from .models import Decision, OrderIntent, Side
from .risk import LongOnlyRiskManager, Portfolio, RiskConfig


@dataclass(frozen=True)
class Allocation:
    order: OrderIntent
    price: Decimal
    fee: Decimal


class PortfolioAllocator:
    def __init__(
        self, risk: RiskConfig = RiskConfig(), *,
        max_positions: int = 4, cash_reserve: Decimal = Decimal("0.10"),
        symbol_weights: Mapping[str, Decimal] | None = None,
    ):
        if max_positions < 1 or not 0 <= cash_reserve < 1:
            raise ValueError("invalid portfolio limits")
        self.risk = LongOnlyRiskManager(risk)
        self.max_positions = max_positions
        self.cash_reserve = cash_reserve
        weights = dict(symbol_weights or {})
        if any(not weight.is_finite() or not 0 < weight <= risk.max_symbol_weight
               for weight in weights.values()):
            raise ValueError("market caps must be positive and within the symbol risk limit")
        self.symbol_weights = MappingProxyType(weights)

    def plan(
        self, decisions: Sequence[Decision], cash: Decimal, holdings: Mapping[str, Decimal],
        marks: Mapping[str, Decimal], *, fee_rate: Decimal = Decimal(0),
        entries_blocked: bool = False,
    ) -> tuple[Allocation, ...]:
        positions = dict(holdings)
        if (not cash.is_finite() or cash < 0 or not 0 <= fee_rate < 1
                or any(not qty.is_finite() or qty < 0 for qty in positions.values())):
            raise ValueError("invalid portfolio balances or fees")
        markets = {market for market, qty in positions.items() if qty > 0}
        markets.update(d.market for d in decisions if d.side is not None)
        if any(market not in marks or not marks[market].is_finite() or marks[market] <= 0
               for market in markets):
            raise ValueError("positive finite marks are required for held and traded markets")

        allocations = []
        seen = set()
        for decision in sorted(decisions, key=lambda item: item.side != Side.SELL):
            market = decision.market
            if decision.side is None or market in seen:
                continue
            seen.add(market)
            exposure = sum((positions[m] * marks[m] for m in positions if positions[m]), Decimal(0))
            equity = cash + exposure
            available = max(Decimal(0), cash - equity * self.cash_reserve)
            has_room = (positions.get(market, Decimal(0)) > 0
                        or sum(qty > 0 for qty in positions.values()) < self.max_positions)
            price = marks[market]
            order = self.risk.size(
                decision, Portfolio(cash, equity, positions, exposure), price,
                fee_rate=fee_rate,
                entries_blocked=entries_blocked or self.risk.loss_limit_hit(equity) or not has_room,
                symbol_weight=self.symbol_weights.get(market),
            )
            if order is None:
                continue
            if order.side == Side.BUY:
                affordable = (available / (1 + fee_rate) / price).quantize(
                    Decimal("0.00000001"), rounding=ROUND_DOWN
                )
                quantity = min(order.quantity, affordable)
                if quantity * price < self.risk.config.min_notional:
                    continue
                order = replace(order, quantity=quantity)
            key = sha256(f"{market}\n{utc_text(decision.decided_at)}".encode()).hexdigest()
            notional = order.quantity * price
            fee = notional * fee_rate
            allocations.append(Allocation(replace(order, client_order_id=key), price, fee))
            if order.side == Side.BUY:
                cash -= notional + fee
                positions[market] = positions.get(market, Decimal(0)) + order.quantity
        return tuple(allocations)
