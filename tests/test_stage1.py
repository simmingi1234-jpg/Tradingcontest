import unittest

from synthetic_scenarios import scenario
from trading_contest.esn import EsnConfig
from trading_contest.genetic import GeneticConfig, GeneticSearch
from trading_contest.hybrid import HybridGaEsn


class HybridTest(unittest.TestCase):
    def test_timed_ga_esn_and_frozen_prediction(self):
        bars = scenario("volatile", 100)
        hybrid = HybridGaEsn(
            esn=EsnConfig(units=4),
            optimizer=GeneticSearch(GeneticConfig(max_evaluations=2)),
        )
        model = hybrid.fit(bars[:60], bars[60:80], inner_train_bars=40,
                           ranges={"units": (4, 6)})
        self.assertEqual(model.selection.candidates_evaluated, 2)
        self.assertEqual(model.model.trained_through, bars[59].closed_at)
        self.assertEqual(len(model.selection.train.decisions), 20)
        self.assertEqual(len(model.selection.validation.decisions), 20)
        self.assertEqual(model.model.predict(bars[60:90])[20:],
                         model.model.predict(bars[60:])[20:30])
        with self.assertRaises(ValueError):
            hybrid.fit(bars[:60], bars[59:80], inner_train_bars=40, ranges={})
