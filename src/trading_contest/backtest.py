"""Deterministic single-market, long-only next-open simulation."""
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import timedelta
from decimal import Decimal
from itertools import pairwise
from typing import Protocol

from .candle_history import CandleHistory
from .indicators import DecimalIndicators
from .models import Candle, Decision, Fill, Side
from .regime import EmaAtrClassifier, RegimeClassifier
from .risk import LongOnlyRiskManager, Portfolio
from .strategies.base import Strategy, StrategyContext

ZERO = Decimal(0)


@dataclass(frozen=True, slots=True)
class BacktestResult:
    strategy: str
    total_return: Decimal
    max_drawdown: Decimal
    fill_count: int
    trade_count: int = 0
    win_rate: Decimal | None = None
    profit_factor: Decimal | None = None
    final_equity: Decimal = ZERO
    fills: tuple[Fill, ...] = ()
    decisions: tuple[Decision, ...] = ()
    unfilled_count: int = 0


class Backtester(Protocol):
    def compare(
        self, strategies: Sequence[Strategy], candles: Sequence[Candle]
    ) -> Sequence[BacktestResult]: ...


@dataclass(frozen=True)
class BacktestConfig:
    fee_rate: Decimal = ZERO
    slippage: Decimal = ZERO
    spread: Decimal = ZERO

    def __post_init__(self):
        if not (0 <= self.fee_rate < 1 and self.slippage >= 0 and self.spread >= 0
                and self.slippage + self.spread / 2 < 1):
            raise ValueError("invalid backtest costs")


class NextOpenBacktester:
    def __init__(
        self, config: BacktestConfig = BacktestConfig(),
        risk: LongOnlyRiskManager | None = None,
        classifier: RegimeClassifier | None = None,
        *, incremental: bool = False,
    ):
        self.config = config
        self.risk = risk if risk is not None else LongOnlyRiskManager()
        self.classifier = classifier if classifier is not None else EmaAtrClassifier()
        self.indicators = DecimalIndicators()
        self.incremental = incremental

    def compare(
        self, strategies: Sequence[Strategy], candles: Sequence[Candle]
    ) -> tuple[BacktestResult, ...]:
        return tuple(self.run(strategy, candles) for strategy in strategies)

    def run(
        self, strategy: Strategy, candles: Sequence[Candle], *, trade_start: int = 0
    ) -> BacktestResult:
        """Use candles before trade_start only as indicator history."""
        if not 0 <= trade_start < len(candles):
            raise ValueError("at least one tradable candle is required")
        if any(a.closed_at >= b.closed_at for a, b in pairwise(candles)):
            raise ValueError("candles must be in strictly increasing time order")
        market, interval = candles[0].market, candles[0].interval
        interval_units = {"m": "minutes", "h": "hours", "d": "days"}
        if (len(interval) < 2 or interval[-1] not in interval_units
                or not interval[:-1].isdecimal() or int(interval[:-1]) < 1):
            raise ValueError("expected a positive minute, hour or day interval")
        duration = timedelta(**{interval_units[interval[-1]]: int(interval[:-1])})
        if any(b.closed_at - a.closed_at < duration for a, b in pairwise(candles)):
            raise ValueError("candles must not overlap")
        cash = equity = peak = self.risk.config.initial_cash
        held = cost_basis = drawdown = ZERO
        pending = entry_atr = stop = entry_price = None
        blocked = has_entered = False
        history = []
        prefixes = CandleHistory(tuple(candles)) if self.incremental else None
        fills = []
        decisions = []
        realized = []
        unfilled = 0
        fee_rate = self.config.fee_rate
        friction = self.config.slippage + self.config.spread / 2
        for index, candle in enumerate(candles):
            if (candle.market != market or candle.interval != interval
                    or any(value is None or not value.is_finite() or value <= 0
                           for value in (candle.open, candle.high, candle.low, candle.close))
                    or candle.low > min(candle.open, candle.close)
                    or candle.high < max(candle.open, candle.close)):
                raise ValueError("backtest needs consistent, valid single-market OHLC")
            if index < trade_start:
                if prefixes is None:
                    history.append(candle)
                continue
            blocked |= self.risk.loss_limit_hit(cash + held * candle.open)
            if pending is not None:
                price = candle.open * (1 + friction if pending.side == Side.BUY else 1 - friction)
                # Cap entries against open equity, valuing the purchased asset
                # at the adverse execution price for conservative exposure sizing.
                portfolio = Portfolio(cash, cash + held * price, {market: held}, held * price)
                order = self.risk.size(
                    pending, portfolio, price, fee_rate=fee_rate, entries_blocked=blocked
                )
                if order is None or order.quantity is None:
                    unfilled += 1
                else:
                    quantity = order.quantity
                    notional = quantity * price
                    fee = notional * fee_rate
                    if order.side == Side.BUY:
                        cash -= notional + fee
                        held += quantity
                        cost_basis += notional + fee
                        has_entered = True
                        entry_price = price
                        stop = self.risk.stop_price(price, entry_atr)
                    else:
                        cash += notional - fee
                        held -= quantity
                        realized.append(notional - fee - cost_basis)
                        cost_basis = ZERO
                        stop = None
                        entry_price = None
                    fills.append(Fill(
                        order.client_order_id, market, order.side, quantity,
                        price, fee, candle.closed_at - duration,
                    ))
            if prefixes is None:
                history.append(candle)
                observed = history
            else:
                observed = prefixes.prefix(index + 1)
            equity = cash + held * candle.close
            peak = max(peak, equity)
            drawdown = max(drawdown, (peak - equity) / peak)
            blocked |= self.risk.loss_limit_hit(equity)
            if entry_price is not None and stop is None:
                stop = self.risk.stop_price(
                    entry_price, self.indicators.atr(observed, self.risk.config.atr_period)
                )
            context = StrategyContext(tuple(history) if prefixes is None else observed,
                                      self.classifier.classify(observed),
                                      held > 0, has_entered)
            decision = strategy.decide(context)
            if decision.market != market or decision.decided_at != candle.closed_at:
                raise ValueError("strategy decision must match the current market and close time")
            if held > 0 and blocked:
                decision = context.decision(strategy.name, Side.SELL, "Cumulative loss limit")
            elif held > 0 and stop is not None and candle.close <= stop:
                decision = context.decision(strategy.name, Side.SELL, f"ATR stop at {stop}")
            elif blocked and decision.side == Side.BUY:
                decision = context.decision(strategy.name, None, "Cumulative loss entry lock")
            decisions.append(decision)
            pending = decision if decision.side is not None else None
            entry_atr = (
                self.indicators.atr(observed, self.risk.config.atr_period)
                if pending is not None and pending.side == Side.BUY else None
            )

        unfilled += int(pending is not None)
        gains = sum((pnl for pnl in realized if pnl > 0), ZERO)
        losses = -sum((pnl for pnl in realized if pnl < 0), ZERO)
        wins = sum(pnl > 0 for pnl in realized)
        profit_factor = gains / losses if losses else Decimal("Infinity") if gains else None
        return BacktestResult(
            strategy.name, equity / self.risk.config.initial_cash - 1, drawdown, len(fills),
            len(realized), Decimal(wins) / len(realized) if realized else None,
            profit_factor, equity, tuple(fills), tuple(decisions), unfilled,
        )
