"""Rebuild the checked-in local visualization from deterministic synthetic data."""
from dataclasses import replace
from pathlib import Path

from synthetic_scenarios import scenario
from test_algorithms import STRATEGIES
from trading_contest.backtest import NextOpenBacktester
from trading_contest.esn import EsnConfig
from trading_contest.genetic import GeneticConfig, GeneticSearch
from trading_contest.hybrid import HybridGaEsn
from trading_contest.regime import SixStateClassifier
from trading_contest.reporting import write_comparison
from trading_contest.strategies.esn_signal import EsnSignal
from trading_contest.strategies.regime_fusion import RegimeFusion


if __name__ == "__main__":
    engine = NextOpenBacktester()
    groups = {label: engine.compare(STRATEGIES, scenario(name))
              for name, label in (("bull", "상승"), ("bear", "하락"),
                                  ("sideways", "횡보"), ("volatile", "급변동"))}
    bars = scenario("volatile", 180)
    study = HybridGaEsn(
        esn=EsnConfig(units=4),
        optimizer=GeneticSearch(GeneticConfig(max_evaluations=2)),
    ).fit(bars[:100], bars[100:130], inner_train_bars=70, ranges={"units": (4, 6)})
    predictor = EsnSignal(study.model)
    engine = NextOpenBacktester(classifier=SixStateClassifier())
    strategies = (*STRATEGIES, RegimeFusion(), predictor,
                  RegimeFusion(model=predictor, offline_model_enabled=True))
    names = (*(strategy.name for strategy in STRATEGIES), "regime_fusion_rules",
             "hybrid_ga_esn", "regime_fusion_with_esn")
    groups["급변동 홀드아웃 50봉"] = tuple(
        replace(engine.run(strategy, bars, trade_start=130), strategy=name)
        for strategy, name in zip(strategies, names, strict=True)
    )
    destination = Path(__file__).resolve().parents[1] / "reports" / "strategy_comparison.html"
    destination.parent.mkdir(exist_ok=True)
    write_comparison(destination, groups)
    print(destination)
