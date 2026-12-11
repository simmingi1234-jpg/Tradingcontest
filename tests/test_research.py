from dataclasses import replace
from decimal import Decimal as D
from math import log
import unittest

from synthetic_scenarios import scenario
from trading_contest.backtest import BacktestConfig, BacktestResult
from trading_contest.indicators import envelope, log_price_regression, log_return, moving_volatility
from trading_contest.optimization import GridSearch, ReturnDrawdownFitness, parameter_grid
from trading_contest.regime import MarketState, MarketStateConfig, SixStateClassifier
from trading_contest.strategies.trend_following import TrendFollowing
from trading_contest.walk_forward import StrategySearch, WalkForwardConfig, WalkForwardValidator


def prices(values):
    return [replace(bar, open=value, close=value, high=value, low=value)
            for bar, value in zip(scenario("bull", len(values)), map(D, values))]


class ResearchIndicatorsTest(unittest.TestCase):
    def test_envelope_and_missing(self):
        bars = prices([1, 2, 3])
        result = envelope(bars, 3, D("0.1"))
        self.assertEqual((result.lower, result.center, result.upper), (D("1.8"), D(2), D("2.2")))
        self.assertIsNone(envelope(bars[:2], 3))
        self.assertIsNone(envelope([*bars[:2], replace(bars[2], close=D("NaN"))], 3))

    def test_log_returns_and_population_volatility(self):
        self.assertAlmostEqual(float(log_return(D(2), D(1))), log(2))
        self.assertAlmostEqual(float(moving_volatility(prices([1, 2, 1]), 2)), log(2))
        self.assertEqual(moving_volatility(prices([1, 2, 4]), 2), 0)
        self.assertIsNone(log_return(D(0), D(1)))
        self.assertIsNone(moving_volatility(prices([1, 0, 1]), 2))
        self.assertIsNone(moving_volatility(prices([1, 2]), 2))

    def test_regression_perfect_imperfect_constant_and_missing(self):
        fit = log_price_regression(prices([1, 2, 4]), 3)
        self.assertAlmostEqual(float(fit.slope), log(2))
        self.assertAlmostEqual(float(fit.r_squared), 1)
        fit = log_price_regression(prices([1, 2, 2]), 3)
        self.assertAlmostEqual(float(fit.slope), log(2) / 2)
        self.assertAlmostEqual(float(fit.r_squared), 0.75)
        fit = log_price_regression(prices([3, 3, 3]), 3)
        self.assertEqual((fit.slope, fit.r_squared), (0, 0))
        self.assertIsNone(log_price_regression(prices([1, 0, 2]), 3))

    def test_six_states_and_strictly_prior_volatility_baseline(self):
        config = MarketStateConfig(fast_period=2, slow_period=4, regression_period=4,
                                   volatility_period=3, atr_period=3, baseline_bars=4)
        classifier = SixStateClassifier(config)
        for ratio, low, high in (
            (D("1.01"), MarketState.BULL_LOW, MarketState.BULL_HIGH),
            (D("0.99"), MarketState.BEAR_LOW, MarketState.BEAR_HIGH),
            (D(1), MarketState.SIDEWAYS_LOW, MarketState.SIDEWAYS_HIGH),
        ):
            bars = prices([D(100) * ratio ** i for i in range(12)])
            with self.subTest(ratio=ratio):
                self.assertEqual(classifier.classify(bars), low)
                shock = replace(bars[-1], high=bars[-1].high * 3)
                self.assertEqual(classifier.classify([*bars[:-1], shock]), high)
                self.assertEqual(classifier.classify(bars[:5]), MarketState.UNKNOWN)
        # Including the current ATR in a two-sample median would suppress the spike.
        strict = SixStateClassifier(replace(config, baseline_bars=2, high_multiplier=D("2.5")))
        bars = prices([100] * 12)
        shock = replace(bars[-1], high=D(101))
        self.assertEqual(strict.classify([*bars[:-1], shock]), MarketState.SIDEWAYS_HIGH)


class ResearchValidationTest(unittest.TestCase):
    def test_grid_uses_returns_and_drawdown_with_deterministic_ties(self):
        ranges = {"x": (1, 2), "y": (3, 4)}

        def evaluate(params):
            chosen = params["x"] == 2
            result = BacktestResult("test", D("0.20") if chosen else D("0.10"),
                                    D("0.19") if chosen else D("0.01"), 0)
            return result, result

        self.assertEqual(len(list(parameter_grid(ranges))), 4)
        best = GridSearch().optimize(ranges, evaluate)
        self.assertEqual(dict(best.parameters), {"x": 1, "y": 3})
        self.assertEqual(best.candidates_evaluated, 4)
        aggressive = GridSearch(ReturnDrawdownFitness(D(0)))
        self.assertEqual(aggressive.optimize(ranges, evaluate).parameters["x"], 2)

    def test_walk_forward_boundaries_costs_and_default_benchmarks(self):
        bars = scenario("bull", 80)
        validator = WalkForwardValidator(WalkForwardConfig(40, 10, 15))
        searches = (StrategySearch("trend", TrendFollowing, {
            "fast_period": (3, 5), "slow_period": (10,),
        }),)
        friction = BacktestConfig(slippage=D("0.01"), spread=D("0.02"))
        folds = validator.run(bars, searches=searches, sensitivity=(friction,))
        self.assertEqual([(f.split.train_start, f.split.validation_start, f.split.test_start,
                           f.split.end) for f in folds], [(0, 40, 50, 65), (15, 55, 65, 80)])
        for fold in folds:
            split = fold.split
            selection = fold.selected["trend"]
            self.assertEqual(selection.train.decisions[0].decided_at, bars[split.train_start].closed_at)
            self.assertEqual(selection.validation.decisions[0].decided_at,
                             bars[split.validation_start].closed_at)
            self.assertEqual(selection.validation.decisions[-1].decided_at,
                             bars[split.test_start - 1].closed_at)
            self.assertEqual(selection.candidates_evaluated, 2)
            base, expensive = fold.costs
            self.assertEqual(set(base.baselines), {
                "buy_and_hold", "trend_following", "mean_reversion", "volatility_breakout",
            })
            self.assertEqual(expensive.config, friction)
            for result in (*base.baselines.values(), *base.optimized.values()):
                self.assertEqual(len(result.decisions), 15)
                self.assertEqual(result.decisions[0].decided_at, bars[split.test_start].closed_at)
                self.assertTrue(all(f.filled_at >= bars[split.test_start].closed_at
                                    for f in result.fills))
            self.assertGreater(base.baselines["buy_and_hold"].total_return,
                               expensive.baselines["buy_and_hold"].total_return)

    def test_test_mutation_cannot_change_its_fold_selection(self):
        bars = scenario("bull", 65)
        validator = WalkForwardValidator(WalkForwardConfig(40, 10, 15))
        searches = (StrategySearch("trend", TrendFollowing, {
            "fast_period": (3, 5), "slow_period": (10,),
        }),)
        base, = validator.run(bars, searches=searches)
        altered = [*bars[:50], *[
            replace(bar, open=bar.open / 2, close=bar.close / 2,
                    high=bar.high / 2, low=bar.low / 2)
            for bar in bars[50:]
        ]]
        changed, = validator.run(altered, searches=searches)
        self.assertEqual(base.selected, changed.selected)
        self.assertNotEqual(base.costs[0].optimized["trend"].fills,
                            changed.costs[0].optimized["trend"].fills)
        with self.assertRaises(ValueError):
            validator.run(bars[:60], searches=searches)
