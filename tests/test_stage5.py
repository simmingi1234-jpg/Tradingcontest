from decimal import Decimal as D
import unittest

from synthetic_scenarios import scenario
from trading_contest.execution import ExecutionMode, LocalRunner
from trading_contest.mock_mcp import MockMcp


class MockTest(unittest.IsolatedAsyncioTestCase):
    async def test_quotes_preview_and_mock_confirmation(self):
        bars = scenario("bull", 110)
        mock = MockMcp({bars[0].market: bars}, as_of=bars[99].closed_at)
        histories = await mock.histories(100)
        self.assertEqual(histories[bars[0].market], tuple(bars[:100]))
        runner = LocalRunner(ExecutionMode.PAPER_TRADE)
        preview = runner.preview(histories, D(10000000), {})
        candidate, = preview.allocations
        fill = mock._simulate_fill(runner.mode, candidate)
        self.assertEqual(fill.price, bars[99].close)
        self.assertEqual(fill.filled_at, bars[99].closed_at)
        self.assertEqual(fill.order_id, candidate.order.client_order_id)
        with self.assertRaises(ValueError):
            mock._simulate_fill(ExecutionMode.DRY_RUN, candidate)
        with self.assertRaises(ValueError):
            await mock.call("place_order", {})
