import asyncio
from dataclasses import asdict, replace
from datetime import timedelta, timezone
from decimal import Decimal
import json
from pathlib import Path
from contextlib import closing
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import patch

from synthetic_scenarios import scenario
from trading_contest.backtest import BacktestConfig, NextOpenBacktester
from trading_contest.benchmark import BacktestCache, measure_backtest
from trading_contest.candle_history import CandleHistory
from trading_contest.data_input import DataOrigin, load_ohlcv
from trading_contest.esn import CandleEsn, EsnConfig
from trading_contest.execution import ExecutionMode, LocalRunner
from trading_contest.experiments import Experiment, TrainingData, load_experiment, save_experiment
from trading_contest.genetic import GeneticConfig, GeneticSearch
from trading_contest.indicators import DecimalIndicators
from trading_contest.mock_mcp import MockMcp
from trading_contest.paper import PaperTrader
from trading_contest.portfolio import PortfolioAllocator
from trading_contest.portfolio_backtest import PortfolioBacktester
from trading_contest.simulated_fills import FillPolicy
from trading_contest.strategies.buy_and_hold import BuyAndHold
from trading_contest.strategies.esn_signal import EsnSignal
from trading_contest.strategies.mean_reversion import MeanReversion
from trading_contest.strategies.trend_following import TrendFollowing
from trading_contest.strategies.volatility_breakout import VolatilityBreakout
from trading_contest.walk_forward import Fold, StrategySearch, WalkForwardConfig, WalkForwardValidator


class InputTest(TestCase):
    def test_csv_json_and_validation_report(self):
        with TemporaryDirectory(dir=Path(__file__).parent) as directory:
            root = Path(directory)
            csv_path = root / "candles.csv"
            csv_path.write_text(
                "time,open,high,low,close,volume\n"
                "2000-01-01T12:00:00,10,11,9,10,5\n"
                "2000-01-01T10:00:00,10,11,9,10,5\n"
                "2000-01-01T01:00:00Z,10,11,9,10,5\n"
                "2000-01-01T01:00:00Z,10,11,9,11,5\n"
                "2000-01-01T13:00:00,10,11,9,10,-1\n"
                "2000-01-01T14:00:00,10,11,9,10,200\n"
                "2000-01-01T15:00:00,10,1000,9,10,5\n"
                "2000-01-01T16:00:00,10,9,8,10,5\n", encoding="utf-8"
            )
            options = dict(market="SYNTHETIC-INPUT", interval="1h", origin=DataOrigin.SYNTHETIC)
            bars, report = load_ohlcv(csv_path, **options, columns={"closed_at": "time"},
                                     naive_timezone="KST", minimum=3, max_volume=Decimal(100),
                                     max_price_ratio=Decimal(5))
            self.assertEqual([1, 3], [bar.closed_at.hour for bar in bars])
            self.assertEqual(bars[0].closed_at.tzinfo, timezone.utc)
            self.assertEqual((report.duplicates, report.gaps[0][2], len(report.issues)), (2, 1, 6))
            report.write(root / "validation.json")
            self.assertFalse(report.valid)
            self.assertIn('"valid": false', (root / "validation.json").read_text(encoding="utf-8"))
            json_path = root / "candles.json"
            json_path.write_text(
                '[{"closed_at":"2000-01-01T10:00:00+09:00","open":10.1234567890123456789,'
                '"high":11,"low":9,"close":10,"volume":5}]', encoding="utf-8"
            )
            bars, report = load_ohlcv(json_path, **options)
            self.assertTrue(report.valid)
            self.assertEqual(bars[0].open, Decimal("10.1234567890123456789"))
            with self.assertRaises(ValueError):
                load_ohlcv(json_path, **(options | {"origin": DataOrigin.REAL}))


class ExperimentTest(TestCase):
    def test_local_import_to_model_and_portfolio_artifact(self):
        source = scenario("volatile", 120)
        with TemporaryDirectory(dir=Path(__file__).parent) as directory:
            root = Path(directory)
            observations = root / "synthetic.json"
            observations.write_text(json.dumps([asdict(bar) for bar in source], default=str),
                                    encoding="utf-8")
            bars, report = load_ohlcv(observations, market=source[0].market, interval="1h",
                                     origin=DataOrigin.SYNTHETIC, minimum=110)
            self.assertTrue(report.valid)
            self.assertEqual(bars, tuple(source))
            config = EsnConfig(units=4)
            model = CandleEsn.fit(bars[:100], esn=config)
            peer = tuple(replace(bar, market="SYNTHETIC-PEER") for bar in bars)
            simulator = PortfolioBacktester()
            result = simulator.run({model.market: bars, peer[0].market: peer},
                                   {model.market: EsnSignal(model), peer[0].market: BuyAndHold()},
                                   trade_from=bars[100].closed_at)
            artifact = Experiment("1.0", TrainingData.from_candles(bars[:100]),
                                  {"esn": config.seed}, {"esn": config}, {},
                                  model=model, results={"portfolio": result})
            report.write(root / "validation.json")
            save_experiment(root / "experiment.json", artifact)
            self.assertEqual(load_experiment(root / "experiment.json"), artifact)
            self.assertEqual(len(result.marks), 20)
            self.assertEqual(len(result.correlations), 1)

    def test_seeded_ga_and_esn_round_trip(self):
        bars = scenario("volatile", 120)
        training = bars[:100]
        settings = GeneticConfig(seed=45, max_evaluations=3)
        config = EsnConfig(seed=11, units=4)
        engine = NextOpenBacktester()

        def experiment():
            def evaluate(parameters):
                strategy = MeanReversion(**parameters)
                return engine.run(strategy, bars[:40]), engine.run(strategy, bars[:60], trade_start=40)

            best = GeneticSearch(settings).optimize({"period": (4, 6, 8)}, evaluate)
            model = CandleEsn.fit(training, esn=config)
            return Experiment("1.0", TrainingData.from_candles(training),
                              {"ga": settings.seed, "esn": config.seed},
                              {"ga": settings, "esn": config},
                              {"mean_reversion": best.parameters}, best, model,
                              {"validation": best.validation})

        recorded = experiment()
        self.assertEqual(recorded, experiment())
        with TemporaryDirectory(dir=Path(__file__).parent) as directory:
            path = Path(directory) / "model.json"
            save_experiment(path, recorded)
            restored = load_experiment(path)
            self.assertEqual(restored, recorded)
            self.assertEqual(restored.model.predict(bars[100:]), recorded.model.predict(bars[100:]))
            path.write_text('{"schema":2}', encoding="utf-8")
            with self.assertRaises(ValueError):
                load_experiment(path)


class PortfolioTest(TestCase):
    def test_simultaneous_entries_allocation_and_correlation(self):
        a = scenario("bull", 8)
        b = [replace(bar, market="SYNTHETIC-COPY") for bar in a]
        series = {bars[0].market: bars for bars in (a, b)}
        result = PortfolioBacktester().run(series, dict.fromkeys(series, BuyAndHold()))
        self.assertEqual(len(result.fills), 2)
        self.assertEqual({fill.market for fill in result.fills}, set(series))
        self.assertEqual({fill.filled_at for fill in result.fills}, {a[0].closed_at})
        self.assertGreaterEqual(result.marks[1].cash_weight, Decimal("0.19"))
        self.assertGreater(result.performance.total_return, 0)
        self.assertAlmostEqual(next(iter(result.correlations.values())), 1)
        self.assertAlmostEqual(sum(m.total_return for m in result.markets.values()),
                               result.performance.total_return)

    def test_gap_delay_failure_partial_and_unfilled(self):
        bars = scenario("bull", 7)
        bars[3] = replace(bars[3], open=Decimal(11000), high=Decimal(11000))
        market = bars[0].market
        policy = FillPolicy(delay_bars=1, attempts=3, failed_attempts=1,
                            max_quantity=Decimal("1.567"), quantity_places=2)
        engine = PortfolioBacktester(costs=BacktestConfig(slippage=Decimal(".01"),
                                                          spread=Decimal(".02")), fills=policy)
        result = engine.run({market: bars}, {market: BuyAndHold()})
        self.assertEqual([fill.quantity for fill in result.fills], [Decimal("1.56")] * 2)
        self.assertEqual(result.fills[0].price, Decimal("11220"))
        self.assertEqual(result.fills[0].filled_at, bars[2].closed_at)
        self.assertEqual(result.expired_orders, 1)
        result = PortfolioBacktester(fills=FillPolicy(max_quantity=Decimal(0))).run(
            {market: bars[:2]}, {market: BuyAndHold()}
        )
        self.assertFalse(result.fills)
        self.assertEqual((result.expired_orders, result.open_orders), (1, 1))
        high_minimum = FillPolicy(min_notional=Decimal("100000000"))
        self.assertFalse(PortfolioBacktester(fills=high_minimum).run(
            {market: bars[:2]}, {market: BuyAndHold()}
        ).fills)

    def test_symbol_caps_gap_drawdown_and_stale_mark(self):
        a, b = scenario("bull", 4), scenario("bear", 4)
        a[2] = replace(a[2], open=Decimal(5000), high=Decimal(5000),
                       low=Decimal(5000), close=Decimal(5000))
        left, right = a[0].market, b[0].market
        allocator = PortfolioAllocator(symbol_weights={left: Decimal(".10"), right: Decimal(".30")})
        result = PortfolioBacktester(allocator=allocator).run(
            {left: a[:3], right: b}, {left: BuyAndHold(), right: BuyAndHold()}
        )
        self.assertLess(abs(result.marks[1].weights[left] - Decimal(".10")), Decimal(".001"))
        self.assertLess(abs(result.marks[1].weights[right] - Decimal(".30")), Decimal(".001"))
        self.assertEqual(result.marks[2].holdings[left], result.marks[3].holdings[left])
        self.assertGreater(result.markets[left].max_drawdown, Decimal(".04"))
        self.assertGreater(result.performance.max_drawdown, Decimal(".04"))

    def test_walk_forward_carries_orders_and_deduplicates_overlaps(self):
        bars = scenario("bull", 16)
        validator = WalkForwardValidator(WalkForwardConfig(4, 3, 4))
        search = StrategySearch("hold", BuyAndHold, {})
        folds = (Fold(0, 4, 7, 11), Fold(2, 6, 9, 15))
        policy = FillPolicy(delay_bars=3)
        result = validator.run_continuous(bars, search, folds=folds, fills=policy)
        self.assertEqual(result.continuous.fills[0].filled_at, bars[10].closed_at)
        self.assertEqual(len(result.continuous.fills), 1)
        self.assertEqual(len(result.continuous.marks), 8)
        self.assertEqual(tuple(len(account.fills) for account in result.independent_accounts), (0, 1))
        for fold in result.independent:
            self.assertEqual(fold.costs[0].optimized["hold"].fill_count, 1)
        changed = bars[:12] + [replace(bar, close=bar.low) for bar in bars[12:]]
        replay = validator.run_continuous(changed, search, folds=folds, fills=policy)
        self.assertEqual(result.continuous.marks[:5], replay.continuous.marks[:5])
        self.assertEqual(result.independent[1].selected, replay.independent[1].selected)


class OptimizationTest(TestCase):
    def test_prefix_indicators_match_reference_including_reset(self):
        bars = scenario("volatile", 40)
        bars[15] = replace(bars[15], close=None)
        prefixes = CandleHistory(tuple(bars))
        indicators = DecimalIndicators()
        for end in range(len(bars), 0, -1):
            for name in ("ema", "rsi", "atr"):
                evaluate = getattr(indicators, name)
                self.assertEqual(evaluate(prefixes.prefix(end), 5), evaluate(bars[:end], 5))

    def test_reference_incremental_results_and_cache(self):
        bars = scenario("volatile", 130)
        model = CandleEsn.fit(bars[:100], esn=EsnConfig(units=4))
        reference, optimized = NextOpenBacktester(), NextOpenBacktester(incremental=True)
        cache = BacktestCache()
        for strategy in (TrendFollowing(), MeanReversion(), VolatilityBreakout(), EsnSignal(model)):
            result = reference.run(strategy, bars)
            self.assertEqual(result, optimized.run(strategy, bars))
            self.assertEqual(result, cache.run(optimized, strategy, bars))
            self.assertIs(cache.run(optimized, strategy, bars), cache.run(optimized, strategy, bars))
        self.assertEqual(cache.info().hits, 8)
        changed = bars[:-1] + [replace(bars[-1], close=bars[-1].low)]
        cache.run(optimized, EsnSignal(model), changed)
        self.assertEqual(cache.info().misses, 5)
        _, measured = measure_backtest(lambda: optimized.run(BuyAndHold(), bars[:3]))
        self.assertGreater(measured.peak_bytes, 0)


class RecoveryTest(IsolatedAsyncioTestCase):
    async def test_concurrent_duplicates_timeout_network_and_reopen(self):
        bars = scenario("bull", 110)
        with TemporaryDirectory(dir=Path(__file__).parent) as directory:
            path = Path(directory) / "paper.sqlite"
            runner = LocalRunner(ExecutionMode.PAPER_TRADE)
            mock = MockMcp({bars[0].market: bars}, as_of=bars[99].closed_at, latency=.001)
            trader = PaperTrader(path, "recovery", runner, mock, max_fill_quantity=Decimal(1))
            first, second = await asyncio.gather(trader.tick(), trader.tick())
            self.assertEqual({first.status, second.status}, {"processed", "duplicate"})
            self.assertEqual(len(trader.fills()), 1)
            self.assertEqual(trader.fills()[0].quantity, 1)

            reopened = PaperTrader(path, "recovery", runner, mock,
                                   max_fill_quantity=Decimal(1))
            self.assertEqual((await reopened.tick()).status, "duplicate")
            mock.as_of = bars[100].closed_at
            self.assertEqual(len((await reopened.tick()).fills), 1)
            self.assertTrue(reopened.reconcile())
            self.assertEqual(reopened.state().holdings[bars[0].market], 2)

            mock.as_of = bars[101].closed_at
            mock.latency = .1
            reopened.timeout = .01
            with self.assertRaises(TimeoutError):
                await reopened.tick()
            self.assertTrue(reopened.state().stopped)
            self.assertEqual(len(reopened.fills()), 2)
            reopened.timeout = None
            reopened.resume("fixture recovered")
            with patch.object(MockMcp, "histories", side_effect=OSError("synthetic transport fault")):
                with self.assertRaises(OSError):
                    await reopened.tick()
            self.assertTrue(reopened.state().stopped)

            reopened.resume("verify corruption check")
            mock.latency = 0
            with closing(sqlite3.connect(path)) as db, db:
                db.execute("UPDATE paper_accounts SET cash='5'")
            self.assertFalse(reopened.reconcile())
            with self.assertRaisesRegex(ValueError, "disagrees"):
                await reopened.tick()
            self.assertTrue(reopened.state().stopped)
            self.assertEqual(len(reopened.fills()), 2)

    async def test_partial_fill_survives_process_exit(self):
        with TemporaryDirectory(dir=Path(__file__).parent) as directory:
            path = Path(directory) / "paper.sqlite"
            worker = """
import asyncio
from decimal import Decimal
import os
import sys
from synthetic_scenarios import scenario
from trading_contest.execution import ExecutionMode, LocalRunner
from trading_contest.mock_mcp import MockMcp
from trading_contest.paper import PaperTrader
bars = scenario("bull", 110)
mock = MockMcp({bars[0].market: bars}, as_of=bars[99].closed_at)
trader = PaperTrader(sys.argv[1], "crash", LocalRunner(ExecutionMode.PAPER_TRADE),
                    mock, max_fill_quantity=Decimal(1))
tick = asyncio.run(trader.tick())
os._exit(17 if len(tick.fills) == 1 and tick.fills[0].quantity == 1 else 1)
"""
            child = subprocess.run([sys.executable, "-c", worker, str(path)],
                                   cwd=Path(__file__).parent, capture_output=True, timeout=20)
            self.assertEqual(child.returncode, 17, child.stderr.decode(errors="replace"))
            bars = scenario("bull", 110)
            mock = MockMcp({bars[0].market: bars}, as_of=bars[99].closed_at)
            trader = PaperTrader(path, "crash", LocalRunner(ExecutionMode.PAPER_TRADE),
                                 mock, max_fill_quantity=Decimal(1))
            self.assertEqual((await trader.tick()).status, "duplicate")
            mock.as_of = bars[100].closed_at
            self.assertEqual((await trader.tick()).fills[0].quantity, 1)
            self.assertTrue(trader.reconcile())
