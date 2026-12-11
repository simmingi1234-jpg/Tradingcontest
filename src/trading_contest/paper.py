"""Atomic, restartable local paper execution against synthetic MCP fixtures."""
import asyncio
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from decimal import Decimal, ROUND_DOWN
import json
from math import isfinite
from pathlib import Path
import sqlite3

from ._sqlite import transaction, utc_text
from .execution import ExecutionMode, LocalRunner, Preview
from .mock_mcp import MockMcp
from .models import Decision, Fill, Side

ZERO = Decimal(0)


@dataclass(frozen=True)
class PaperState:
    cash: Decimal
    holdings: dict[str, Decimal]
    stopped: bool
    loss_locked: bool
    last_tick: datetime | None


@dataclass(frozen=True)
class PaperTick:
    status: str
    preview: Preview | None = None
    fills: tuple[Fill, ...] = ()


class PaperTrader:
    def __init__(
        self, path: str | Path, run_id: str, runner: LocalRunner, mock: MockMcp,
        *, fee_rate: Decimal = ZERO, timeout: float | None = None,
        max_fill_quantity: Decimal | None = None,
    ):
        if (type(runner) is not LocalRunner or runner.mode != ExecutionMode.PAPER_TRADE
                or type(mock) is not MockMcp
                or not run_id.strip() or not fee_rate.is_finite() or not 0 <= fee_rate < 1):
            raise ValueError("paper trading requires local mock, PAPER_TRADE and valid settings")
        self.path, self.run_id, self.runner, self.mock = Path(path), run_id, runner, mock
        self.fee_rate = fee_rate
        if timeout is not None and (not isfinite(timeout) or timeout <= 0):
            raise ValueError("invalid mock timeout")
        if max_fill_quantity is not None and (
            not max_fill_quantity.is_finite() or max_fill_quantity <= 0
        ):
            raise ValueError("invalid mock fill cap")
        self.timeout = timeout
        self.max_fill_quantity = max_fill_quantity
        allocator = runner.allocator
        self.initial_cash = allocator.risk.config.initial_cash
        settings = json.dumps(
            {**asdict(allocator.risk.config), "fee_rate": fee_rate,
             "max_positions": allocator.max_positions, "cash_reserve": allocator.cash_reserve,
             **({"symbol_weights": dict(allocator.symbol_weights)} if allocator.symbol_weights else {}),
             **({"max_fill_quantity": max_fill_quantity} if max_fill_quantity is not None else {})},
            default=lambda value: str(value.normalize()), sort_keys=True,
        )
        with transaction(self.path) as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS paper_accounts (
                    run_id TEXT PRIMARY KEY, initial_cash TEXT NOT NULL, cash TEXT NOT NULL,
                    stopped INTEGER NOT NULL DEFAULT 0, loss_locked INTEGER NOT NULL DEFAULT 0,
                    last_tick TEXT
                );
                CREATE TABLE IF NOT EXISTS paper_positions (
                    run_id TEXT, market TEXT, quantity TEXT NOT NULL, PRIMARY KEY (run_id,market)
                );
                CREATE TABLE IF NOT EXISTS paper_fills (
                    run_id TEXT, order_id TEXT, market TEXT, side TEXT, quantity TEXT,
                    price TEXT, fee TEXT, at TEXT, PRIMARY KEY (run_id,order_id)
                );
                CREATE TABLE IF NOT EXISTS paper_events (
                    id INTEGER PRIMARY KEY, run_id TEXT, kind TEXT, details TEXT
                );
                CREATE TABLE IF NOT EXISTS paper_settings (
                    run_id TEXT PRIMARY KEY, configuration TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS paper_pending (
                    run_id TEXT, market TEXT, side TEXT NOT NULL, remaining TEXT NOT NULL,
                    PRIMARY KEY (run_id,market)
                );
            """)
            db.execute("INSERT OR IGNORE INTO paper_accounts(run_id,initial_cash,cash) VALUES(?,?,?)",
                       (run_id, str(self.initial_cash), str(self.initial_cash)))
            initial, = db.execute(
                "SELECT initial_cash FROM paper_accounts WHERE run_id=?", (run_id,)
            ).fetchone()
            if Decimal(initial) != self.initial_cash:
                raise ValueError("existing run uses different initial cash")
            db.execute("INSERT OR IGNORE INTO paper_settings VALUES(?,?)", (run_id, settings))
            saved, = db.execute(
                "SELECT configuration FROM paper_settings WHERE run_id=?", (run_id,)
            ).fetchone()
            if saved != settings:
                raise ValueError("existing run uses different paper settings")

    def _state(self, db: sqlite3.Connection) -> PaperState:
        cash, stopped, locked, tick = db.execute(
            "SELECT cash,stopped,loss_locked,last_tick FROM paper_accounts WHERE run_id=?",
            (self.run_id,),
        ).fetchone()
        holdings = {market: Decimal(qty) for market, qty in db.execute(
            "SELECT market,quantity FROM paper_positions WHERE run_id=?", (self.run_id,),
        )}
        return PaperState(Decimal(cash), holdings, bool(stopped), bool(locked),
                          datetime.fromisoformat(tick) if tick is not None else None)

    def state(self) -> PaperState:
        with transaction(self.path) as db:
            db.execute("BEGIN")
            return self._state(db)

    def fills(self) -> tuple[Fill, ...]:
        with transaction(self.path) as db:
            rows = db.execute("""
                SELECT order_id,market,side,quantity,price,fee,at FROM paper_fills
                WHERE run_id=? ORDER BY at,rowid
            """, (self.run_id,)).fetchall()
        return tuple(Fill(key, market, Side(side), Decimal(qty), Decimal(price),
                          Decimal(fee), datetime.fromisoformat(at))
                     for key, market, side, qty, price, fee, at in rows)

    def events(self) -> tuple[tuple[str, str], ...]:
        with transaction(self.path) as db:
            return tuple(db.execute("SELECT kind,details FROM paper_events WHERE run_id=? ORDER BY id",
                                    (self.run_id,)))

    def _set_stopped(self, stopped: bool, kind: str, reason: str) -> None:
        if not reason.strip():
            raise ValueError("a reason is required")
        with transaction(self.path) as db:
            db.execute("UPDATE paper_accounts SET stopped=? WHERE run_id=?", (stopped, self.run_id))
            db.execute("INSERT INTO paper_events(run_id,kind,details) VALUES(?,?,?)",
                       (self.run_id, kind, reason))

    def emergency_stop(self, reason: str) -> None:
        self._set_stopped(True, "stop", reason)

    def resume(self, reason: str) -> None:
        """Clear an operator/error stop; never clear a cumulative loss lock."""
        self._set_stopped(False, "resume", reason)

    def reconcile(self) -> bool:
        """Compare persisted balances against local simulated fills in one snapshot."""
        with transaction(self.path) as db:
            db.execute("BEGIN")
            return self._reconciles(db, self._state(db))

    def _reconciles(self, db, state: PaperState) -> bool:
        cash = self.initial_cash
        positions = {}
        for market, side, quantity, price, fee, at in db.execute(
            """SELECT market,side,quantity,price,fee,at FROM paper_fills
               WHERE run_id=? ORDER BY rowid""", (self.run_id,)
        ):
            qty, mark, cost = map(Decimal, (quantity, price, fee))
            if (side not in (Side.BUY, Side.SELL) or not all(v.is_finite() for v in (qty, mark, cost))
                    or qty <= 0 or mark <= 0 or cost < 0 or state.last_tick is None
                    or datetime.fromisoformat(at) > state.last_tick):
                return False
            notional = qty * mark
            delta = qty if side == Side.BUY else -qty
            if side == Side.BUY:
                cash -= notional + cost
            else:
                cash += notional - cost
            positions[market] = positions.get(market, ZERO) + delta
            if cash < 0 or positions[market] < 0:
                return False
        return cash == state.cash and {m: q for m, q in positions.items() if q} == state.holdings

    async def tick(self, count: int = 100) -> PaperTick:
        at = self.mock.as_of
        try:
            if self.state().stopped:
                return PaperTick("stopped")
            utc_text(at)
            histories = await asyncio.wait_for(self.mock.histories(count), timeout=self.timeout)
            if (self.mock.as_of != at or not histories
                    or any(not bars or bars[-1].closed_at != at for bars in histories.values())):
                raise ValueError("all paper quotes must match the current mock clock")
            with transaction(self.path) as db:
                db.execute("BEGIN IMMEDIATE")
                return self._settle(db, histories, at)
        except (ValueError, KeyError, ArithmeticError, sqlite3.Error, OSError) as error:
            # The failed tick has already rolled back. Stop is a separate durable event.
            try:
                self._set_stopped(True, "error", f"{type(error).__name__}: {error}")
            except sqlite3.Error as stop_error:
                error.add_note(f"Could not persist the stop: {stop_error}")
            raise

    def _settle(self, db, histories, at: datetime) -> PaperTick:
        state = self._state(db)
        if state.stopped:
            return PaperTick("stopped")
        if not self._reconciles(db, state):
            raise ValueError("paper account disagrees with its local fill ledger")
        if state.last_tick is not None and at <= state.last_tick:
            return PaperTick("duplicate" if at == state.last_tick else "stale")
        marks = {market: bars[-1].close for market, bars in histories.items()}
        if any(price is None or not price.is_finite() or price <= 0 for price in marks.values()):
            raise ValueError("paper marks must be positive and finite")
        equity = state.cash + sum((qty * marks[market] for market, qty in state.holdings.items()), ZERO)
        locked = state.loss_locked or self.runner.allocator.risk.loss_limit_hit(equity)
        if locked:
            decisions = tuple(Decision("risk", market, Side.SELL, "Cumulative loss lock", at)
                              for market, qty in sorted(state.holdings.items()) if qty > 0)
            preview = Preview(decisions, self.runner.allocator.plan(
                decisions, state.cash, state.holdings, marks, fee_rate=self.fee_rate,
                entries_blocked=True,
            ))
        else:
            preview = self.runner.preview(histories, state.cash, state.holdings, fee_rate=self.fee_rate)
        remaining = {}
        if self.max_fill_quantity is not None:
            remaining = {market: (Side(side), Decimal(qty)) for market, side, qty in db.execute(
                "SELECT market,side,remaining FROM paper_pending WHERE run_id=?", (self.run_id,)
            ) if not locked or side == Side.SELL}
            decisions = tuple(
                replace(decision, side=remaining[decision.market][0])
                if decision.market in remaining else decision for decision in preview.decisions
            )
            preview = Preview(decisions, self.runner.allocator.plan(
                decisions, state.cash, state.holdings, marks, fee_rate=self.fee_rate,
                entries_blocked=locked,
            ))
        cash = state.cash
        positions = state.holdings
        fills = []
        for allocation in preview.allocations:
            if self.max_fill_quantity is not None:
                order, mark = allocation.order, allocation.price
                target = remaining.get(order.market, (order.side, order.quantity))[1]
                qty = min(target, order.quantity, self.max_fill_quantity).quantize(
                    Decimal("0.00000001"), rounding=ROUND_DOWN
                )
                remaining[order.market] = order.side, target
                if qty * mark < self.runner.allocator.risk.config.min_notional:
                    continue
                remaining[order.market] = order.side, target - qty
                allocation = replace(allocation, order=replace(order, quantity=qty),
                                     fee=qty * mark * self.fee_rate)
            fill = self.mock._simulate_fill(self.runner.mode, allocation)
            notional = fill.quantity * fill.price
            quantity = positions.get(fill.market, ZERO)
            if fill.side == Side.BUY:
                cash -= notional + fill.fee
                quantity += fill.quantity
            else:
                cash += notional - fill.fee
                quantity -= fill.quantity
            if cash < 0 or quantity < 0:
                raise ValueError("paper settlement exceeds balance or holdings")
            positions[fill.market] = quantity
            db.execute("INSERT INTO paper_fills VALUES(?,?,?,?,?,?,?,?)",
                       (self.run_id, fill.order_id, fill.market, str(fill.side), str(fill.quantity),
                        str(fill.price), str(fill.fee), utc_text(fill.filled_at)))
            fills.append(fill)
        if self.max_fill_quantity is not None:
            db.execute("DELETE FROM paper_pending WHERE run_id=?", (self.run_id,))
            db.executemany("INSERT INTO paper_pending VALUES(?,?,?,?)", (
                (self.run_id, market, str(side), str(qty))
                for market, (side, qty) in remaining.items()
                if qty * marks[market] >= self.runner.allocator.risk.config.min_notional
            ))
        for market, quantity in positions.items():
            if quantity > 0:
                db.execute("INSERT OR REPLACE INTO paper_positions VALUES(?,?,?)",
                           (self.run_id, market, str(quantity)))
            else:
                db.execute("DELETE FROM paper_positions WHERE run_id=? AND market=?",
                           (self.run_id, market))
        db.execute("UPDATE paper_accounts SET cash=?,loss_locked=?,last_tick=? WHERE run_id=?",
                   (str(cash), locked, utc_text(at), self.run_id))
        if locked and not state.loss_locked:
            db.execute("INSERT INTO paper_events(run_id,kind,details) VALUES(?,?,?)",
                       (self.run_id, "loss_lock", utc_text(at)))
        return PaperTick("loss_locked" if locked else "processed", preview, tuple(fills))
