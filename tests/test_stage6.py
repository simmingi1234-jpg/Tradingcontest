from dataclasses import replace
from decimal import Decimal as D
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from synthetic_scenarios import scenario
from trading_contest.execution import ExecutionMode, LocalRunner
from trading_contest.mock_mcp import MockMcp
from trading_contest.paper import PaperTrader


class PaperTest(unittest.IsolatedAsyncioTestCase):
    async def test_second_fill_failure_rolls_back_first_fill(self):
        bars = scenario("bull", 100)
        other = [replace(bar, market="SYNTHETIC-OTHER") for bar in bars]
        mock = MockMcp({bars[0].market: bars, other[0].market: other},
                       as_of=bars[-1].closed_at)
        runner = LocalRunner(ExecutionMode.PAPER_TRADE)
        confirm = MockMcp._simulate_fill
        with TemporaryDirectory(dir=Path(__file__).parent) as directory:
            paper = PaperTrader(Path(directory) / "atomic.sqlite", "atomic", runner, mock)
            attempted = []

            def fail_second(instance, mode, allocation):
                attempted.append(allocation.order.market)
                if len(attempted) == 2:
                    raise ValueError("injected fill error")
                return confirm(instance, mode, allocation)

            with patch.object(MockMcp, "_simulate_fill", fail_second):
                with self.assertRaisesRegex(ValueError, "injected fill error"):
                    await paper.tick()
            self.assertEqual(len(attempted), 2)
            self.assertEqual(paper.fills(), ())
            self.assertIsNone(paper.state().last_tick)
            self.assertTrue(paper.state().stopped)
            paper.resume("mock failure resolved")
            self.assertEqual(len((await paper.tick()).fills), 2)

    async def test_duplicate_stop_failure_and_reopen(self):
        bars = scenario("bull", 105)
        mock = MockMcp({bars[0].market: bars}, as_of=bars[99].closed_at)
        runner = LocalRunner(ExecutionMode.PAPER_TRADE)
        with TemporaryDirectory(dir=Path(__file__).parent) as directory:
            path = Path(directory) / "paper.sqlite"
            paper = PaperTrader(path, "synthetic", runner, mock)
            result = await paper.tick()
            self.assertEqual(len(result.fills), 1)
            reopened = PaperTrader(path, "synthetic", runner, mock)
            with self.assertRaisesRegex(ValueError, "different paper settings"):
                PaperTrader(path, "synthetic", runner, mock, fee_rate=D(".01"))
            self.assertEqual(reopened.state(), paper.state())
            self.assertEqual(reopened.fills(), result.fills)
            self.assertEqual((await reopened.tick()).status, "duplicate")
            mock.as_of = bars[98].closed_at
            self.assertEqual((await reopened.tick()).status, "stale")
            mock.as_of = bars[100].closed_at
            reopened.emergency_stop("operator test")
            self.assertEqual((await paper.tick()).status, "stopped")
            paper.resume("operator reviewed")
            self.assertEqual((await reopened.tick()).status, "processed")
            with self.assertRaises(ValueError):
                await paper.tick(count=200)
            self.assertTrue(reopened.state().stopped)
            self.assertEqual(reopened.state().last_tick, bars[100].closed_at)
            self.assertEqual([kind for kind, _ in reopened.events()], ["stop", "resume", "error"])

    async def test_loss_lock_persists_and_exits(self):
        bars = scenario("bull", 101)
        bars[-1] = replace(bars[-1], open=D(100), high=D(100), low=D(100), close=D(100))
        mock = MockMcp({bars[0].market: bars}, as_of=bars[99].closed_at)
        runner = LocalRunner(ExecutionMode.PAPER_TRADE)
        with TemporaryDirectory(dir=Path(__file__).parent) as directory:
            path = Path(directory) / "loss.sqlite"
            paper = PaperTrader(path, "loss", runner, mock)
            self.assertEqual(len((await paper.tick()).fills), 1)
            mock.as_of = bars[100].closed_at
            result = await paper.tick()
            self.assertEqual(result.status, "loss_locked")
            self.assertEqual(len(result.fills), 1)
            self.assertEqual(paper.state().holdings, {})
            paper.emergency_stop("test")
            paper.resume("test")
            self.assertTrue(PaperTrader(path, "loss", runner, mock).state().loss_locked)
