import csv
import importlib
import pkgutil
import unittest
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path

import trading_contest
from trading_contest.models import Candle


class ProjectSmokeTest(unittest.TestCase):
    def test_all_modules_import(self):
        modules = list(pkgutil.walk_packages(
            trading_contest.__path__, trading_contest.__name__ + "."
        ))
        self.assertTrue(modules)
        for module in modules:
            with self.subTest(module=module.name):
                importlib.import_module(module.name)

    def test_synthetic_ohlcv_fixture(self):
        fixture = Path(__file__).parent / "fixtures" / "synthetic_ohlcv.csv"
        with fixture.open(encoding="utf-8", newline="") as handle:
            candles = [
                Candle(
                    row["market"], row["interval"],
                    datetime.fromisoformat(row["closed_at"]),
                    Decimal(row["open"]), Decimal(row["high"]),
                    Decimal(row["low"]), Decimal(row["close"]),
                    Decimal(row["volume"]),
                )
                for row in csv.DictReader(handle)
            ]

        self.assertEqual(len(candles), 60)
        for index, candle in enumerate(candles):
            with self.subTest(index=index):
                self.assertEqual(candle.market, "SYNTHETIC-OHLCV")
                self.assertEqual(candle.interval, "1h")
                self.assertIsNotNone(candle.closed_at.utcoffset())
                self.assertLessEqual(candle.low, min(candle.open, candle.close))
                self.assertGreaterEqual(candle.high, max(candle.open, candle.close))
                self.assertGreater(candle.volume, 0)
                if index:
                    self.assertEqual(
                        candle.closed_at - candles[index - 1].closed_at,
                        timedelta(hours=1),
                    )
