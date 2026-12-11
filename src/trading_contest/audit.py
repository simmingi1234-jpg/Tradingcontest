"""Append-only local research, decision and simulated fill audit trail."""
import json
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Protocol

from ._sqlite import transaction, utc_text
from .backtest import BacktestResult
from .models import Decision, Fill


class AuditLog(Protocol):
    def record_decision(self, decision: Decision) -> None: ...
    def record_fill(self, fill: Fill) -> None: ...


@dataclass(frozen=True)
class AuditEntry:
    id: int
    run_id: str
    kind: str
    at: datetime
    details: dict[str, object]


def _encode(value: object) -> object:
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, datetime):
        return utc_text(value)
    if isinstance(value, Mapping):
        return dict(value)
    raise TypeError(f"unsupported audit value: {type(value).__name__}")


class SqliteAuditLog:
    def __init__(self, path: str | Path, run_id: str):
        if not run_id.strip():
            raise ValueError("run_id must be nonempty")
        self.path = Path(path)
        self.run_id = run_id
        with transaction(self.path) as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS audit_events (
                    id INTEGER PRIMARY KEY, run_id TEXT NOT NULL,
                    kind TEXT NOT NULL, at TEXT NOT NULL, details TEXT NOT NULL
                )
            """)
            db.execute("CREATE INDEX IF NOT EXISTS audit_run ON audit_events(run_id, id)")

    def _write(self, entries: Iterable[tuple[str, datetime, dict[str, object]]]) -> None:
        with transaction(self.path) as db:
            db.executemany("""
                INSERT INTO audit_events(run_id, kind, at, details) VALUES (?, ?, ?, ?)
            """, ((self.run_id, kind, utc_text(at),
                   json.dumps(details, default=_encode, ensure_ascii=False, allow_nan=False))
                  for kind, at, details in entries))

    def record_research(
        self, event: str, details: Mapping[str, object], *, recorded_at: datetime
    ) -> None:
        if not event.strip():
            raise ValueError("research event must be nonempty")
        self._write((("research", recorded_at, {"event": event, "data": dict(details)}),))

    def record_decision(self, decision: Decision) -> None:
        self._write((("decision", decision.decided_at, asdict(decision)),))

    def record_fill(self, fill: Fill) -> None:
        self._write((("fill", fill.filled_at, asdict(fill)),))

    def record_backtest(self, result: BacktestResult, *, recorded_at: datetime) -> None:
        """Store one result, its decisions and simulated fills in one transaction."""
        entries = [("decision", d.decided_at, asdict(d)) for d in result.decisions]
        entries.extend(("fill", f.filled_at, asdict(f)) for f in result.fills)
        entries.sort(key=lambda entry: (entry[1], entry[0]))
        summary = {
            "strategy": result.strategy, "total_return": result.total_return,
            "max_drawdown": result.max_drawdown, "win_rate": result.win_rate,
            "profit_factor": result.profit_factor, "trade_count": result.trade_count,
            "fill_count": result.fill_count, "final_equity": result.final_equity,
            "unfilled_count": result.unfilled_count,
        }
        entries.append(("backtest", recorded_at, summary))
        self._write(entries)

    def read(self) -> tuple[AuditEntry, ...]:
        with transaction(self.path) as db:
            rows = db.execute("""
                SELECT id, run_id, kind, at, details FROM audit_events
                WHERE run_id = ? ORDER BY id
            """, (self.run_id,)).fetchall()
        return tuple(AuditEntry(id_, run, kind, datetime.fromisoformat(at), json.loads(data))
                     for id_, run, kind, at, data in rows)
