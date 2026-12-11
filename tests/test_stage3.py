from dataclasses import replace
from decimal import Decimal as D
import unittest

from synthetic_scenarios import scenario
from trading_contest.models import Decision, Side
from trading_contest.portfolio import PortfolioAllocator


class PortfolioTest(unittest.TestCase):
    def test_reservations_limits_and_duplicate_markets(self):
        bar = scenario("bull", 1)[0]
        decision = Decision("test", "SYNTHETIC-A", Side.BUY, "test", bar.closed_at)
        other = replace(decision, market="SYNTHETIC-B")
        marks = {decision.market: D(100), other.market: D(200)}
        allocator = PortfolioAllocator(max_positions=2, cash_reserve=D("0.30"))
        result = allocator.plan([decision, decision, other], D(10000000), {}, marks)
        self.assertEqual(len(result), 2)
        self.assertLessEqual(sum(r.order.quantity * r.price for r in result), D(7000000))
        self.assertEqual(len(result[0].order.client_order_id), 64)
        capped = PortfolioAllocator(max_positions=1).plan(
            [decision, other], D(10000000), {}, marks
        )
        self.assertEqual(len(capped), 1)
        self.assertEqual(allocator.plan([decision], D(1000000), {}, marks), ())
        with self.assertRaises(ValueError):
            allocator.plan([], D(10000000), {other.market: D(1)}, {})
