"""Causal next-open simulation in a shared, long-only synthetic account."""
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from itertools import combinations, pairwise
from statistics import correlation, StatisticsError

from .backtest import BacktestConfig
from .data_input import bar_duration
from .models import Candle, Decision, Fill, Side
from .portfolio import PortfolioAllocator
from .regime import RegimeClassifier, SixStateClassifier
from .simulated_fills import FillPolicy
from .strategies.base import Strategy, StrategyContext

ZERO = Decimal(0)


@dataclass
class _Pending:
    decision: Decision
    delay: int
    attempts: int = 0
    remaining: Decimal | None = None


@dataclass(frozen=True)
class AccountMark:
    at: datetime
    cash: Decimal
    equity: Decimal
    holdings: dict[str, Decimal]
    weights: dict[str, Decimal]

    @property
    def cash_weight(self):
        return self.cash / self.equity


@dataclass(frozen=True)
class Performance:
    total_return: Decimal
    max_drawdown: Decimal


@dataclass(frozen=True)
class PortfolioResult:
    performance: Performance
    markets: dict[str, Performance]
    correlations: dict[tuple[str, str], float | None]
    marks: tuple[AccountMark, ...]
    fills: tuple[Fill, ...]
    expired_orders: int
    open_orders: int


def _performance(initial: Decimal, values: Sequence[Decimal]) -> Performance:
    peak = initial
    drawdown = ZERO
    for value in values:
        peak = max(peak, value)
        drawdown = max(drawdown, (peak - value) / peak)
    return Performance(values[-1] / initial - 1, drawdown)


def _correlations(returns):
    result = {}
    for left, right in combinations(sorted(returns), 2):
        shared = sorted(returns[left].keys() & returns[right].keys())
        try:
            result[left, right] = correlation([float(returns[left][at]) for at in shared],
                                              [float(returns[right][at]) for at in shared])
        except StatisticsError:
            result[left, right] = None
    return result


class PortfolioBacktester:
    def __init__(self, *, allocator: PortfolioAllocator | None = None,
                 costs: BacktestConfig = BacktestConfig(), fills: FillPolicy = FillPolicy(),
                 classifier: RegimeClassifier | None = None):
        self.allocator = allocator if allocator is not None else PortfolioAllocator()
        self.costs, self.fills = costs, fills
        self.classifier = classifier if classifier is not None else SixStateClassifier()

    def run(
        self, series: Mapping[str, Sequence[Candle]], strategies: Mapping[str, Strategy], *,
        trade_from: datetime | None = None,
    ) -> PortfolioResult:
        if set(series) != set(strategies):
            raise ValueError("one strategy per market is required")
        return self._run(series, lambda market, at: (strategies[market], 0),
                         trade_from=trade_from)

    def _run(
        self, series: Mapping[str, Sequence[Candle]],
        select: Callable[[str, datetime], tuple[Strategy, int] | None], *,
        trade_from: datetime | None,
    ) -> PortfolioResult:
        if not series or any(not bars for bars in series.values()):
            raise ValueError("nonempty market histories are required")
        if (any(bar.closed_at.utcoffset() is None for bars in series.values() for bar in bars)
                or trade_from is not None and trade_from.utcoffset() is None):
            raise ValueError("timezone-aware timestamps required")
        durations = {bar_duration(bars[0].interval) for bars in series.values()}
        if len(durations) != 1:
            raise ValueError("portfolio histories must use one interval duration")
        duration = durations.pop()
        anchor = min(bars[0].closed_at for bars in series.values())
        timeline = defaultdict(dict)
        for market, bars in sorted(series.items()):
            if not market.startswith("SYNTHETIC-"):
                raise ValueError("synthetic markets required")
            if any(a.closed_at >= b.closed_at for a, b in pairwise(bars)):
                raise ValueError("strictly chronological series required")
            for bar in bars:
                prices = (bar.open, bar.high, bar.low, bar.close)
                if (bar.market != market or bar_duration(bar.interval) != duration
                        or (bar.closed_at - anchor) % duration
                        or any(price is None or not price.is_finite() or price <= 0 for price in prices)
                        or not bar.low <= min(bar.open, bar.close) <= max(bar.open, bar.close) <= bar.high):
                    raise ValueError("invalid or misaligned portfolio candle")
                timeline[bar.closed_at][market] = bar
        initial = cash = self.allocator.risk.config.initial_cash
        holdings, closes, pending = {}, {}, {}
        histories = {market: [] for market in series}
        returns = {market: {} for market in series}
        flows = dict.fromkeys(series, ZERO)
        sleeves = {market: [] for market in series}
        entered, marks, executions = set(), [], []
        expired = 0
        locked = False
        for at, batch in sorted(timeline.items()):
            if trade_from is not None and at < trade_from:
                for market, bar in batch.items():
                    histories[market].append(bar)
                    closes[market] = bar.close
                continue
            opening = closes | {market: bar.open for market, bar in batch.items()}
            locked |= self.allocator.risk.loss_limit_hit(
                cash + sum((qty * opening[m] for m, qty in holdings.items()), ZERO)
            )
            ready = []
            for market in batch.keys() & pending.keys():
                item = pending[market]
                if locked and item.decision.side == Side.BUY:
                    del pending[market]
                    expired += 1
                elif item.delay:
                    item.delay -= 1
                else:
                    ready.append(item.decision)
            ready.sort(key=lambda d: (d.side != Side.SELL, d.decided_at, d.market))
            priced = opening | {d.market: self.fills.price(d.side, opening[d.market], self.costs)
                                for d in ready}
            for decision in ready:
                market = decision.market
                item = pending[market]
                item.attempts += 1
                allocations = self.allocator.plan(
                    (decision,), cash, holdings, priced, fee_rate=self.costs.fee_rate,
                    entries_blocked=locked,
                )
                if allocations:
                    allocation = allocations[0]
                    order, price = allocation.order, allocation.price
                    if item.remaining is None:
                        item.remaining = order.quantity
                    quantity = self.fills.quantity(order, item.remaining, price,
                                                   self.allocator.risk.config.min_notional,
                                                   item.attempts)
                    if quantity:
                        fee = quantity * price * self.costs.fee_rate
                        delta = quantity if order.side == Side.BUY else -quantity
                        movement = -delta * price - fee
                        cash += movement
                        flows[market] += movement
                        holdings[market] = holdings.get(market, ZERO) + delta
                        item.remaining -= quantity
                        entered.add(market)
                        executions.append(Fill(f"{order.client_order_id}:{item.attempts}", market,
                                               order.side, quantity, price, fee, at - duration))
                if item.remaining == 0 or item.attempts >= self.fills.attempts:
                    expired += int(item.remaining != 0)
                    del pending[market]

            for market, bar in batch.items():
                history = histories[market]
                if history:
                    previous = history[-1]
                    returns[market][previous.closed_at, at] = bar.close / previous.close - 1
                history.append(bar)
                closes[market] = bar.close
            values = {market: qty * closes[market] for market, qty in holdings.items() if qty}
            equity = cash + sum(values.values(), ZERO)
            locked |= self.allocator.risk.loss_limit_hit(equity)
            marks.append(AccountMark(at, cash, equity, dict(holdings),
                                     {m: value / equity for m, value in values.items()}))
            for market, flow in flows.items():
                sleeves[market].append(initial + flow + values.get(market, ZERO))
            for market in batch:
                selected = select(market, at)
                if selected is None or market in pending:
                    continue
                strategy, start = selected
                history = tuple(histories[market][start:])
                held = holdings.get(market, ZERO) > 0
                context = StrategyContext(history, self.classifier.classify(history),
                                          held, market in entered)
                decision = strategy.decide(context)
                if (decision.market, decision.decided_at) != (market, at):
                    raise ValueError("strategy decision does not match the current candle")
                if locked:
                    decision = context.decision(strategy.name, Side.SELL if held else None,
                                                "Cumulative loss lock")
                if decision.side is not None:
                    pending[market] = _Pending(decision, self.fills.delay_bars)
        if not marks:
            raise ValueError("no tradable candles")
        return PortfolioResult(_performance(initial, [mark.equity for mark in marks]),
                               {m: _performance(initial, v) for m, v in sleeves.items()},
                               _correlations(returns), tuple(marks), tuple(executions),
                               expired, len(pending))
