import unittest
from dataclasses import replace
from datetime import timedelta
from decimal import Decimal as D

from synthetic_scenarios import scenario
from trading_contest.backtest import BacktestConfig, NextOpenBacktester
from trading_contest.indicators import DecimalIndicators
from trading_contest.models import Side
from trading_contest.regime import EmaAtrClassifier, Regime
from trading_contest.risk import LongOnlyRiskManager, Portfolio, RiskConfig
from trading_contest.strategies.buy_and_hold import BuyAndHold
from trading_contest.strategies.mean_reversion import MeanReversion
from trading_contest.strategies.trend_following import TrendFollowing
from trading_contest.strategies.volatility_breakout import VolatilityBreakout

STRATEGIES = (TrendFollowing(), MeanReversion(), VolatilityBreakout(), BuyAndHold())
SCENARIOS = ("bull", "bear", "sideways", "volatile")


def flat_bar(bar, price):
    return replace(bar, open=D(price), high=D(price), low=D(price), close=D(price))


class IndicatorTest(unittest.TestCase):
    def setUp(self):
        self.indicators = DecimalIndicators()
        self.bars = [flat_bar(bar, 100 + index)
                     for index, bar in enumerate(scenario("bull", 51))]

    def test_ema_seeds_and_weight(self):
        for period in (20, 50):
            with self.subTest(period=period):
                prefix = self.bars[:period]
                seed = D(100) + D(period - 1) / 2
                self.assertIsNone(self.indicators.ema(prefix[:-1], period))
                self.assertEqual(self.indicators.ema(prefix, period), seed)
                shock = flat_bar(self.bars[period], 220)
                expected = (seed * (period - 1) + 440) / (period + 1)
                self.assertAlmostEqual(self.indicators.ema([*prefix, shock], period),
                                       expected, places=23)

    def test_rsi_wilder_and_zero_denominator(self):
        prefix = self.bars[:15]
        self.assertIsNone(self.indicators.rsi(prefix[:-1]))
        self.assertEqual(self.indicators.rsi(prefix), 100)
        self.assertAlmostEqual(
            self.indicators.rsi([*prefix, flat_bar(self.bars[15], 112)]),
            D(1300) / 15, places=23,
        )
        self.assertEqual(self.indicators.rsi([flat_bar(bar, 100) for bar in prefix]), 50)
        self.assertEqual(self.indicators.rsi(prefix[::-1]), 0)

    def test_atr_wilder_and_gap(self):
        prefix = [replace(bar, high=bar.close + 2, low=bar.close - 2)
                  for bar in self.bars[:14]]
        self.assertIsNone(self.indicators.atr(prefix[:-1]))
        self.assertEqual(self.indicators.atr(prefix), 4)
        self.assertAlmostEqual(
            self.indicators.atr([*prefix, flat_bar(self.bars[14], 123)]),
            D(62) / 14, places=23,
        )

    def test_missing_resets_indicator_warmup(self):
        changed = self.bars[:]
        changed[36] = replace(changed[36], close=D("NaN"))
        self.assertIsNone(self.indicators.ema(changed))
        self.assertIsNone(self.indicators.rsi(changed))
        self.assertEqual(self.indicators.atr(changed), D(13) / 14)

    def test_regimes(self):
        classifier = EmaAtrClassifier()
        for name, expected in (("bull", Regime.BULL), ("bear", Regime.BEAR),
                               ("sideways", Regime.SIDEWAYS)):
            with self.subTest(name=name):
                self.assertEqual(classifier.classify(scenario(name)), expected)
        self.assertEqual(classifier.classify(self.bars[:10]), Regime.UNKNOWN)


class RiskAndBacktestTest(unittest.TestCase):
    def test_rejects_decisions_for_a_different_market_or_close_time(self):
        class MisalignedStrategy:
            name = "misaligned"

            def __init__(self, changes):
                self.changes = changes

            def decide(self, context):
                decision = context.decision(self.name, Side.BUY, "test")
                return replace(decision, **self.changes)

        bars = scenario("bull", 2)
        for changes in ({"market": "SYNTHETIC-OTHER"},
                        {"decided_at": bars[1].closed_at}):
            with self.subTest(changes=changes):
                with self.assertRaisesRegex(ValueError, "current market and close time"):
                    NextOpenBacktester().run(MisalignedStrategy(changes), bars)

    def test_cash_holdings_and_exposure_limits(self):
        from trading_contest.models import Decision

        bar = scenario("bull", 1)[0]
        buy = Decision("test", bar.market, Side.BUY, "test", bar.closed_at)
        sell = replace(buy, side=Side.SELL)
        risk = LongOnlyRiskManager()
        cash = Portfolio(D(10000), D(10000), {}, D(0))
        self.assertIsNone(risk.size(sell, cash, D(100)))
        cash_limited = LongOnlyRiskManager(RiskConfig(
            max_symbol_weight=D(1), max_total_weight=D(1)
        ))
        order = cash_limited.size(buy, cash, D(100), fee_rate=D("0.01"))
        self.assertIsNotNone(order)
        self.assertLessEqual(order.quantity * 101, cash.available_cash)
        invested = Portfolio(D(30000), D(100000), {bar.market: D(10)}, D(70000))
        self.assertEqual(risk.size(buy, invested, D(100)).quantity, 100)
        self.assertEqual(risk.size(sell, invested, D(1000)).quantity, 10)
        self.assertIsNone(risk.size(sell, invested, D(100)))
        self.assertIsNone(risk.size(buy, cash, D(100), entries_blocked=True))

    def test_next_open_and_end_of_data(self):
        bars = scenario("bull", 2)
        bars[1] = replace(bars[1], closed_at=bars[1].closed_at + timedelta(hours=2))
        engine = NextOpenBacktester(BacktestConfig(D("0.01"), D("0.02"), D("0.04")))
        short = engine.run(BuyAndHold(), bars[:1])
        self.assertEqual(short.unfilled_count, 1)
        self.assertEqual(short.fill_count, 0)
        result = engine.run(BuyAndHold(), bars)
        fill, = result.fills
        self.assertEqual(fill.price, bars[1].open * D("1.04"))
        self.assertEqual(fill.filled_at, bars[1].closed_at - timedelta(hours=1))
        self.assertEqual(fill.fee, fill.quantity * fill.price * D("0.01"))
        self.assertEqual(result.trade_count, 0)
        self.assertIsNone(result.win_rate)

    def test_prefix_is_unchanged_by_future_data(self):
        bars = scenario("volatile", 120)
        engine = NextOpenBacktester()
        for strategy in STRATEGIES:
            with self.subTest(strategy=strategy.name):
                prefix = engine.run(strategy, bars[:90])
                full = engine.run(strategy, bars)
                self.assertEqual(prefix.decisions, full.decisions[:90])
                self.assertEqual(prefix.fills, full.fills[:prefix.fill_count])

    def test_loss_lock_exits_at_following_open(self):
        bars = [flat_bar(bar, price) for bar, price in
                zip(scenario("bear", 4), (100, 100, 50, 40))]
        risk = LongOnlyRiskManager(RiskConfig(max_cumulative_loss=D("0.10")))
        result = NextOpenBacktester(risk=risk).run(BuyAndHold(), bars)
        self.assertEqual([fill.side for fill in result.fills], [Side.BUY, Side.SELL])
        self.assertEqual(result.fills[-1].price, 40)
        self.assertEqual(result.trade_count, 1)
        self.assertEqual(result.win_rate, 0)
        self.assertEqual(result.profit_factor, 0)
        self.assertEqual(result.total_return, D("-0.30"))
        self.assertEqual(result.max_drawdown, D("0.30"))

    def test_atr_stop_exits_at_following_open(self):
        bars = [flat_bar(bar, 100) for bar in scenario("bear", 17)]
        bars[0] = replace(bars[0], high=D(101), low=D(99))
        bars[14] = replace(bars[14], low=D(98), close=D(98))
        bars[15] = flat_bar(bars[15], 97)
        result = NextOpenBacktester().run(BuyAndHold(entry_after_bars=14), bars)
        self.assertEqual(result.decisions[14].side, Side.SELL)
        self.assertIn("ATR stop", result.decisions[14].rationale)
        self.assertEqual(result.fills[-1].price, 97)

    def test_all_strategies_on_all_scenarios(self):
        engine = NextOpenBacktester()
        for name in SCENARIOS:
            bars = scenario(name)
            self.assertEqual(bars, scenario(name))
            self.assertEqual(len(bars), 1000)
            for result in engine.compare(STRATEGIES, bars):
                with self.subTest(scenario=name, strategy=result.strategy):
                    self.assertGreater(result.final_equity, 0)
                    self.assertEqual(len(result.decisions), len(bars))
                    self.assertLessEqual(result.trade_count * 2, result.fill_count)
