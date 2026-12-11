"""Standalone, accessible HTML comparison for offline strategy results."""
from collections.abc import Mapping, Sequence
from decimal import Decimal
from html import escape
from pathlib import Path

from .backtest import BacktestResult


def _percent(value: Decimal | None) -> str:
    return "—" if value is None else f"{value:.2%}"


def _factor(value: Decimal | None) -> str:
    if value is None:
        return "—"
    if value.is_infinite():
        return "∞"
    return f"{value:.2f}"


def render_comparison(groups: Mapping[str, Sequence[BacktestResult]]) -> str:
    sections = []
    for label, results in groups.items():
        scale = max((abs(result.total_return) for result in results), default=Decimal(0)) or 1
        rows = []
        for result in results:
            change = result.total_return
            width = abs(change) * 48 / scale
            left = 50 if change >= 0 else 50 - width
            color = "#116b55" if change >= 0 else "#a43a45"
            rows.append(
                f"<tr><th scope='row'>{escape(result.strategy)}</th>"
                f"<td><div class='plot' aria-hidden='true'><i style='left:{left:.3f}%;"
                f"width:{width:.3f}%;background:{color}'></i></div>{_percent(change)}</td>"
                f"<td>{_percent(result.max_drawdown)}</td>"
                f"<td>{_percent(result.win_rate)}</td>"
                f"<td>{result.trade_count}</td><td>{_factor(result.profit_factor)}</td></tr>"
            )
        sections.append(
            f"<section><h2>{escape(label)}</h2><div class='table-scroll'><table>"
            "<thead><tr><th scope='col'>전략</th><th scope='col'>총수익률</th>"
            "<th scope='col'>MDD</th><th scope='col'>승률</th>"
            "<th scope='col'>청산 거래</th><th scope='col'>Profit Factor</th></tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table></div></section>"
        )
    return """<!doctype html>
<html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>가상 데이터 전략 비교</title>
<style>
body{margin:0;background:#edf2f1;color:#162724;font:16px system-ui,sans-serif}
main{max-width:940px;margin:auto;padding:2rem 1rem 4rem}
section{background:white;border:1px solid #cbd7d4;border-radius:12px;padding:1rem;margin:1rem 0}
h2{margin-top:0}.table-scroll{overflow-x:auto}
table{width:100%;border-collapse:collapse;min-width:530px}
th,td{text-align:right;padding:.65rem;border-bottom:1px solid #dce5e3}
th:first-child{text-align:left}.plot{position:relative;min-width:100px;height:10px;
background:linear-gradient(90deg,#eef3f2 49.7%,#657a75 49.7%,#657a75 50.3%,#eef3f2 50.3%)}
.plot i{position:absolute;height:100%;border-radius:2px}
</style></head><body><main><h1>가상 데이터 전략 비교</h1>
<p>총수익률 막대의 중앙은 0이다. 시나리오마다 별도 눈금을 사용한다.
대시(—)는 해당 지표가 정의되지 않았음을 뜻한다.</p>
""" + "".join(sections) + "</main></body></html>\n"


def write_comparison(path: str | Path, groups: Mapping[str, Sequence[BacktestResult]]) -> None:
    Path(path).write_text(render_comparison(groups), encoding="utf-8")
