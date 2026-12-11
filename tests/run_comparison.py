"""Print reproducible performance metrics for the four synthetic scenarios."""

from synthetic_scenarios import scenario
from test_algorithms import SCENARIOS, STRATEGIES
from trading_contest.backtest import NextOpenBacktester


def main():
    engine = NextOpenBacktester()
    print("scenario,strategy,return,mdd,win_rate,round_trips,profit_factor")
    for name in SCENARIOS:
        for result in engine.compare(STRATEGIES, scenario(name)):
            win = "-" if result.win_rate is None else f"{result.win_rate:.2%}"
            pf = "-" if result.profit_factor is None else f"{result.profit_factor:.2f}"
            print(f"{name},{result.strategy},{result.total_return:.2%},"
                  f"{result.max_drawdown:.2%},{win},{result.trade_count},{pf}")


if __name__ == "__main__":
    main()
