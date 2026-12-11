"""Compare identical deterministic backtests with and without cached state."""
from dataclasses import asdict
import json

from synthetic_scenarios import scenario
from trading_contest.backtest import NextOpenBacktester
from trading_contest.benchmark import BacktestCache, measure_backtest
from trading_contest.esn import CandleEsn, EsnConfig
from trading_contest.strategies.esn_signal import EsnSignal


if __name__ == "__main__":
    bars = scenario("volatile", 400)
    model = CandleEsn.fit(bars[:100], esn=EsnConfig(units=4))
    strategy = EsnSignal(model)
    reference = NextOpenBacktester()
    incremental = NextOpenBacktester(incremental=True)
    cache = BacktestCache()
    baseline, original = measure_backtest(lambda: reference.run(strategy, bars))
    optimized, updated = measure_backtest(lambda: cache.run(incremental, strategy, bars))
    hit, reused = measure_backtest(lambda: cache.run(incremental, strategy, bars))
    if baseline != optimized or baseline != hit:
        raise AssertionError("backtest variants produced different results")
    print(json.dumps({name: asdict(metrics) for name, metrics in (
        ("reference", original), ("incremental_cold_cache", updated), ("warm_cache", reused)
    )}, indent=2))
