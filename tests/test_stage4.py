from decimal import Decimal as D
import unittest

from synthetic_scenarios import scenario
from trading_contest.execution import ExecutionMode, LocalRunner
from trading_contest.strategies.buy_and_hold import BuyAndHold


class ModeTest(unittest.TestCase):
    def test_local_modes_have_separate_effects(self):
        bars = scenario("bull", 100)
        args = ({bars[0].market: bars}, D(10000000), {})
        test = LocalRunner(ExecutionMode.TEST).preview(*args)
        dry = LocalRunner(ExecutionMode.DRY_RUN).preview(*args)
        self.assertEqual(test.decisions, dry.decisions)
        self.assertEqual(test.allocations, ())
        self.assertTrue(dry.allocations)
        self.assertEqual(dry, LocalRunner(ExecutionMode.PAPER_TRADE).preview(*args))
        with self.assertRaises(ValueError):
            LocalRunner(ExecutionMode.DRY_RUN).backtest(BuyAndHold(), bars)
        historical = LocalRunner(ExecutionMode.BACKTEST).backtest(BuyAndHold(), bars[:3])
        self.assertGreater(historical.fill_count, 0)
        with self.assertRaises(ValueError):
            LocalRunner(ExecutionMode.BACKTEST).preview(*args)
