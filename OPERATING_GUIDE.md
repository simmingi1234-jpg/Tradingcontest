# 로컬 실행 가이드

`D:\Tradingcontest`의 CPython 3.11 가상환경을 사용한다. 먼저 [README의 PowerShell 환경 설정](README.md#로컬-확인)을 현재 세션에 적용한다. 표준 라이브러리만 필요하다.

| 모드 | 진입점 | 결과 |
| --- | --- | --- |
| TEST | `LocalRunner(TEST).preview` | 가상 캔들에서 판단만 생성 |
| BACKTEST | `LocalRunner(BACKTEST).backtest` | 오프라인 과거 봉 시뮬레이션 |
| DRY_RUN | `LocalRunner(DRY_RUN).preview` | 주문 후보, 수량과 예상 수수료. 장부 변경 없음 |
| PAPER_TRADE | `PaperTrader.tick` | MockMcp의 가상 체결을 전용 SQLite 장부에 반영 |

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe tests/run_visual_report.py
```

PAPER_TRADE의 최소 예제는 아래와 같다. PowerShell에서 `$env:PYTHONPATH = 'src;tests'`를 설정한 뒤 실행한다.

```python
import asyncio
from pathlib import Path

from synthetic_scenarios import scenario
from trading_contest.execution import ExecutionMode, LocalRunner
from trading_contest.mock_mcp import MockMcp
from trading_contest.paper import PaperTrader

bars = scenario("bull", 110)
mock = MockMcp({bars[0].market: bars}, as_of=bars[99].closed_at)
path = Path("reports/synthetic_paper.sqlite")
path.parent.mkdir(exist_ok=True)
paper = PaperTrader(path, "guide-synthetic", LocalRunner(ExecutionMode.PAPER_TRADE), mock)
print(asyncio.run(paper.tick()))
print(paper.state())
```

Mock은 `SYNTHETIC-*` fixture에서 관측 시각까지의 봉을 반환한다. 가상 체결가는 관측 봉 종가로 고정된다. 이 체결 가정은 BACKTEST의 다음 봉 시가와 다르다. 로컬 모드의 후보는 규칙 기반 시장 상태 결합에서 생성하며, 모델을 활성화하는 옵션은 오프라인 전략에만 있다.

동일 파일, 실행 ID, 위험·수수료 설정으로 재개해 `state()`, `fills()`, `events()`를 확인한다. 이미 처리한 시각은 `duplicate`, 더 오래된 시각은 `stale`이다. 새 관측은 fixture에 존재하는 다음 시각으로 `mock.as_of`를 갱신한다. 중지는 `emergency_stop(reason)`, 확인 후 재개는 `resume(reason)`이다. 재개는 누적 손실 잠금을 풀지 않는다. 최소 주문 금액보다 작은 잔여 포지션은 장부에 남을 수 있다. 장부 장애로 정지를 기록할 수 없는 경우에는 예외의 추가 메시지를 확인하고, DB를 복구한 뒤 실행 상태를 확인한다.
