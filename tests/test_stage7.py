from decimal import Decimal as D
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from trading_contest.backtest import BacktestResult
from trading_contest.reporting import write_comparison


class ReportTest(unittest.TestCase):
    def test_signed_bars_and_readable_metrics(self):
        rows = [BacktestResult("<up>", D(".1"), D(".02"), 2, 1, D(1), D("Infinity")),
                BacktestResult("down", D("-.04"), D(".08"), 1)]
        with TemporaryDirectory(dir=Path(__file__).parent) as directory:
            document = Path(directory) / "comparison.html"
            write_comparison(document, {"synthetic": rows})
            html = document.read_text(encoding="utf-8")
        self.assertIn("&lt;up&gt;", html)
        self.assertIn("10.00%", html)
        self.assertIn("-4.00%", html)
        self.assertIn("8.00%", html)
        self.assertIn("∞", html)
        self.assertIn("—", html)
