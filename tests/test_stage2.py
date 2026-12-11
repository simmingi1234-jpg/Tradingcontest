import unittest

from synthetic_scenarios import scenario
from trading_contest.models import Side
from trading_contest.regime import MarketState
from trading_contest.strategies.base import StrategyContext
from trading_contest.strategies.regime_fusion import RegimeFusion


class Signal:
    def __init__(self, name, side):
        self.name, self.side = name, side

    def decide(self, context):
        return context.decision(self.name, self.side, self.name)


class FusionTest(unittest.TestCase):
    def test_routing_and_explicit_model_gate(self):
        bars = scenario("bull", 2)
        buy = Signal("trend", Side.BUY)
        reject = Signal("esn", None)
        fusion = RegimeFusion(trend=buy, model=reject)
        bull = StrategyContext(bars, MarketState.BULL_LOW)
        self.assertEqual(fusion.decide(bull).side, Side.BUY)
        confirmed = RegimeFusion(trend=buy, model=reject, offline_model_enabled=True)
        self.assertIsNone(confirmed.decide(bull).side)
        self.assertEqual(confirmed.decide(
            StrategyContext(bars, MarketState.BEAR_HIGH, has_position=True)
        ).side, Side.SELL)
        self.assertIsNone(confirmed.decide(StrategyContext(bars, MarketState.UNKNOWN)).side)
        routed = RegimeFusion(breakout=Signal("break", Side.BUY), mean=Signal("mean", None))
        self.assertIn("break", routed.decide(StrategyContext(bars, MarketState.SIDEWAYS_HIGH)).rationale)
        self.assertIn("mean", routed.decide(StrategyContext(bars, MarketState.SIDEWAYS_LOW)).rationale)
