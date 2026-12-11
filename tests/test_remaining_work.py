from dataclasses import replace
from datetime import timedelta, timezone
from decimal import Decimal as D
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MappingProxyType
import unittest

from synthetic_scenarios import scenario
from trading_contest.audit import SqliteAuditLog
from trading_contest.backtest import BacktestResult, NextOpenBacktester
from trading_contest.esn import CandleEsn, EchoStateNetwork, EsnConfig, candle_features
from trading_contest.genetic import GeneticConfig, GeneticSearch
from trading_contest.market_data import SqliteCandleStore
from trading_contest.mcp import McpCandleSource, order_arguments
from trading_contest.models import OrderIntent, Side
from trading_contest.optimization import GridSearch
from trading_contest.strategies.buy_and_hold import BuyAndHold
from trading_contest.strategies.esn_signal import EsnSignal
from trading_contest.strategies.trend_following import TrendFollowing
from trading_contest.targets import TargetConfig, triangle_targets, turning_points
from trading_contest.walk_forward import StrategySearch, WalkForwardConfig, WalkForwardValidator


def flat_prices(values):
    return [replace(bar, open=D(price), high=D(price), low=D(price), close=D(price))
            for price, bar in zip(values, scenario("bull", len(values)), strict=True)]


class TargetTest(unittest.TestCase):
    def test_pivots_and_signed_triangles(self):
        bars = flat_prices([3, 3, 3, 3, 2, 1, 2, 3, 4, 3, 2, 2, 2, 2])
        config = TargetConfig(1, 1, D("0.1"), 1, 2)
        points = turning_points(bars, config)
        self.assertEqual([(p.index, p.confirmed_index, p.direction) for p in points],
                         [(5, 6, 1), (8, 9, -1)])
        labels = {item.index: item for item in triangle_targets(bars, config)}
        self.assertEqual([labels[i].value for i in (4, 5, 6, 7, 8, 9)],
                         [D("0.5"), 1, D("0.5"), D("-0.5"), -1, D("-0.5")])
        self.assertEqual(labels[5].available_index, 8)
        self.assertNotIn(len(bars) - 3, labels)

    def test_labels_are_purged_at_cutoff_and_missing_window(self):
        bars = scenario("volatile", 90)
        cutoff = 60
        labels = triangle_targets(bars[:cutoff])
        self.assertGreater(len(labels), 0)
        changed = [*bars[:cutoff], *flat_prices([5] * 90)[cutoff:]]
        changed = [replace(bar, market=bars[0].market) for bar in changed]
        self.assertEqual(labels, tuple(item for item in triangle_targets(changed)
                                       if item.available_index < cutoff))
        missing = [*bars[:30], replace(bars[30], close=D("NaN")), *bars[31:]]
        self.assertNotIn(30, {item.index for item in triangle_targets(missing)})


class StorageAuditTest(unittest.TestCase):
    def test_candle_upsert_utc_filter_and_batch_rollback(self):
        bars = scenario("bull", 4)
        with TemporaryDirectory(dir=Path(__file__).parent) as directory:
            path = Path(directory) / "synthetic.sqlite3"
            store = SqliteCandleStore(path)
            store.upsert(bars[:2][::-1])
            newer = replace(bars[0], volume=D("0.1234567890123456789"),
                            closed_at=bars[0].closed_at.astimezone(timezone(timedelta(hours=9))))
            store.upsert([newer])
            with self.assertRaises(ValueError):
                store.upsert([bars[2], replace(bars[3], high=D(0))])
            reopened = SqliteCandleStore(path)
            loaded = reopened.load(bars[0].market, "1h")
            self.assertEqual(loaded, (newer, bars[1]))
            self.assertEqual(loaded[0].closed_at.utcoffset(), timedelta(0))
            self.assertEqual(reopened.load(bars[0].market, "1h", start=bars[0].closed_at,
                                           end=bars[1].closed_at), loaded[:1])
            self.assertEqual(reopened.load("SYNTHETIC-OTHER", "1h"), ())

    def test_local_data_through_backtest_and_audit(self):
        bars = scenario("bull", 18)
        with TemporaryDirectory(dir=Path(__file__).parent) as directory:
            path = Path(directory) / "synthetic.sqlite3"
            store = SqliteCandleStore(path)
            store.upsert(bars)
            result = NextOpenBacktester().run(BuyAndHold(), store.load(bars[0].market, "1h"))
            log = SqliteAuditLog(path, "synthetic-study")
            at = bars[-1].closed_at
            log.record_research("baseline", {
                "seed": 4219, "fee": D("0.00"),
                "parameters": MappingProxyType({"period": 14}),
            }, recorded_at=at)
            log.record_backtest(result, recorded_at=at)
            log.record_decision(result.decisions[0])
            log.record_fill(result.fills[0])
            rows = SqliteAuditLog(path, "synthetic-study").read()
            self.assertEqual(rows[0].details["data"], {
                "seed": 4219, "fee": "0.00", "parameters": {"period": 14},
            })
            summary = next(row for row in rows if row.kind == "backtest")
            self.assertEqual(D(summary.details["final_equity"]), result.final_equity)
            self.assertEqual(sum(row.kind == "decision" for row in rows), 19)
            self.assertEqual(sum(row.kind == "fill" for row in rows), 2)
            self.assertEqual(SqliteAuditLog(path, "other-run").read(), ())


class GeneticTest(unittest.TestCase):
    def test_seeded_budget_and_shared_fitness_with_grid(self):
        ranges = {"a": (1, 2, 3), "b": (1, 2, 3, 4)}
        calls = []

        def evaluate(params):
            calls.append(tuple(params.values()))
            score = D(10 - abs(params["a"] - 2) - abs(params["b"] - 4))
            result = BacktestResult("synthetic", score, D(0), 0)
            return result, result

        search = GeneticSearch(GeneticConfig(population_size=12, generations=10,
                                             mutation_rate=0.7, max_evaluations=12))
        first = search.optimize(ranges, evaluate)
        self.assertEqual(len(calls), len(set(calls)))
        self.assertLessEqual(len(calls), 12)
        self.assertEqual(first.candidates_evaluated, len(calls))
        self.assertEqual(first, search.optimize(ranges, evaluate))
        self.assertEqual(first.score, GridSearch().optimize(ranges, evaluate).score)
        limited = GeneticSearch(GeneticConfig(max_evaluations=1)).optimize(ranges, evaluate)
        self.assertEqual(limited.candidates_evaluated, 1)

    def test_walk_forward_ga_selection_isolated_from_test(self):
        bars = scenario("bull", 50)
        research = WalkForwardValidator(WalkForwardConfig(25, 10, 15), optimizer=GeneticSearch())
        search = StrategySearch("trend", TrendFollowing, {
            "fast_period": (3, 5), "slow_period": (10,),
        })
        first, = research.run(bars, searches=(search,), baselines=(BuyAndHold,))
        modified = [*bars[:35], *[
            replace(bar, open=bar.open * 2, high=bar.high * 2,
                    low=bar.low * 2, close=bar.close * 2) for bar in bars[35:]
        ]]
        second, = research.run(modified, searches=(search,), baselines=(BuyAndHold,))
        self.assertEqual(first.selected, second.selected)
        self.assertNotEqual(first.costs[0].optimized["trend"].fills,
                            second.costs[0].optimized["trend"].fills)


class EsnTest(unittest.TestCase):
    def test_fixed_seed_and_ridge_readout_on_known_signal(self):
        rows = [(float(i) / 20,) for i in range(40)]
        labels = [2 * row[0] + 1 for row in rows]
        config = EsnConfig(units=5, washout=2, ridge=1e-5)
        esn = EchoStateNetwork(config)
        model = esn.fit(rows, labels)
        self.assertEqual(model, esn.fit(rows, labels))
        self.assertLessEqual(max(sum(map(abs, row)) for row in model.reservoir.recurrent),
                             config.recurrent_bound + 1e-12)
        test_features = [(2.0,), (2.1,), (2.2,)]
        scores = model.predict(test_features, continue_training=True)
        for score, x in zip(scores, test_features, strict=True):
            self.assertAlmostEqual(score, 2 * x[0] + 1, delta=0.01)
        with self.assertRaises(ValueError):
            esn.fit(rows, [None] * len(rows))

    def test_causal_features_fit_boundary_and_strategy_backtest(self):
        bars = scenario("volatile", 160)
        train, test = bars[:100], bars[100:]
        model = CandleEsn.fit(train, esn=EsnConfig(units=6))
        self.assertEqual(candle_features(bars[:110]), candle_features(bars)[:110])
        with self.assertRaisesRegex(ValueError, "consistent OHLC"):
            candle_features([replace(train[0], high=D(1))])
        self.assertEqual(model.predict(test[:25]), model.predict(test)[:25])
        with self.assertRaises(ValueError):
            model.predict(bars[99:105])
        engine = NextOpenBacktester()
        strategy = EsnSignal(model, buy_threshold=-10, sell_threshold=-20)
        full = engine.run(strategy, bars, trade_start=100)
        prefix = engine.run(strategy, bars[:125], trade_start=100)
        self.assertEqual(full.decisions[:25], prefix.decisions)
        self.assertGreater(full.fill_count, 0)
        self.assertEqual(full.fills[0].price, bars[101].open)


class McpContractTest(unittest.IsolatedAsyncioTestCase):
    async def test_fake_transport_keeps_response_opaque(self):
        bars = scenario("bull", 2)
        payload = object()
        calls = []

        class FakeTransport:
            async def call(self, tool, arguments):
                calls.append((tool, arguments))
                return payload

        class FakeDecoder:
            def decode(self, response, *, market, interval):
                if response is not payload:
                    raise AssertionError("response was changed")
                return bars

        source = McpCandleSource(FakeTransport(), FakeDecoder())
        self.assertEqual(await source.fetch(bars[0].market, "1h", 2), tuple(bars))
        with self.assertRaises(ValueError):
            await source.fetch(bars[0].market, "1h", 200)
        self.assertEqual(calls, [("market_price", {
            "market": bars[0].market, "interval": "1h", "count": 2, "orderbook_depth": 0,
        })])

    async def test_only_builds_documented_order_fields(self):
        buy = OrderIntent("KRW-BTC", Side.BUY, "test-safe", krw_amount=D(5000))
        self.assertEqual(order_arguments(buy)["krw_amount"], "5000")
        sell = OrderIntent("KRW-BTC", Side.SELL, "test-safe", quantity=D("0.100000000"),
                           limit_price=D(55000))
        self.assertEqual(order_arguments(sell)["quantity"], "0.1")
        self.assertEqual(order_arguments(sell)["price"], "55000")
        with self.assertRaises(ValueError):
            order_arguments(replace(sell, quantity=D("0.000000001")))
