# 암호화폐 모의투자 대회

Python 3.11 이상과 표준 라이브러리로 실행하는 암호화폐 모의투자 연구 프로젝트다. 규칙 기반 백테스트, Grid Search·GA, 실험용 ESN, SQLite 캔들 저장과 감사 로그를 제공한다.

전체 테스트 및 가상 데이터 실험 결과와 남은 작업은 [개발 보고서](DEVELOPMENT_REPORT.md)에 기록한다. 논문 기반 워크포워드와 비용 민감도 실험의 재현 코드는 [연구 설계](docs/research_method.md)에 있다.

로컬 실행 모드와 Mock 복구 절차는 [운영 가이드](OPERATING_GUIDE.md), 전략별 가상 검증은 [전략 비교 보고서](STRATEGY_REPORT.md), 보류 항목은 [다음 작업](NEXT_STEPS.md)에 정리했다. [대회 전략 초안](CONTEST_STRATEGY_DRAFT.md)은 제출용 검토 문서다.

`HybridGaEsn`은 학습·검증만으로 ESN 설정을 선택한다. `RegimeFusion`은 시장 상태별 규칙을 사용하고, 오프라인에서 명시적으로 켠 경우에만 ESN으로 매수 신호를 확인한다. PAPER_TRADE는 `MockMcp`와 로컬 SQLite만 사용한다.

## 파일 구성

| 경로 | 역할 |
| --- | --- |
| `pyproject.toml` | 패키지 메타데이터, Python 버전, 빌드 설정 |
| `requirements.txt` | 런타임 의존성 목록. 현재는 Python 표준 라이브러리만 사용 |
| `tests/test_smoke.py` | 패키지 import와 가상 OHLCV 로딩 검증 |
| `tests/fixtures/synthetic_ohlcv.csv` | 테스트 전용 가상 1시간봉 60개 |
| `tests/synthetic_scenarios.py` | 시드 4219로 상승·하락·횡보·급변동 시나리오별 가상 1시간봉 1,000개 생성 |
| `tests/test_algorithms.py` | 지표 기대값, 시장 분류, 위험 한도, 체결 및 미래 데이터 격리 검증 |
| `tests/run_comparison.py` | 가상 시나리오에서 전략별 성과를 CSV 형식으로 출력 |
| `tests/test_research.py` | 확장 지표, 여섯 시장 상태, 최적화 격리와 워크포워드 경계를 검증 |
| `tests/test_remaining_work.py` | 타깃 경계, SQLite 저장·로그, GA·ESN, 가짜 MCP 전송 및 통합 검증 |
| `docs/research_method.md` | 실험 재현 방법, 논문과의 차이, ESN 및 학습 타깃 설계 |
| `DEVELOPMENT_REPORT.md` | 기본 알고리즘과 연구 기능의 검증 결과 및 남은 작업 |
| `src/trading_contest/__init__.py` | 패키지 초기화 |
| `src/trading_contest/models.py` | 내부 캔들, 매매 판단, 주문 의도, 체결 모델 |
| `src/trading_contest/_sqlite.py` | SQLite 트랜잭션 및 UTC 시각 인코딩 |
| `src/trading_contest/market_data.py` | 완결 캔들 수집 인터페이스와 SQLite 저장소 |
| `src/trading_contest/indicators.py` | EMA·RSI·ATR, ENV, 로그 수익률·변동성, 로그 종가 회귀 |
| `src/trading_contest/regime.py` | 기존 시장 분류와 추세·변동성을 결합한 여섯 상태 분류 |
| `src/trading_contest/strategies/__init__.py` | 전략 패키지 초기화 |
| `src/trading_contest/strategies/base.py` | 전략 공통 인터페이스와 판단에 사용할 데이터 |
| `src/trading_contest/strategies/trend_following.py` | EMA·모멘텀 추세 추종 |
| `src/trading_contest/strategies/mean_reversion.py` | RSI 평균 회귀 |
| `src/trading_contest/strategies/volatility_breakout.py` | 이전 가격 범위와 ATR을 이용한 돌파 |
| `src/trading_contest/strategies/buy_and_hold.py` | 한 번 진입하는 비교 전략 |
| `src/trading_contest/strategies/esn_signal.py` | 사전 학습한 ESN 점수를 사용하는 오프라인 전략 |
| `src/trading_contest/risk.py` | 매수 배정, 현금·보유량·노출 한도, 손절 및 누적 손실 규칙 |
| `src/trading_contest/backtest.py` | 다음 시가 체결, 비용 반영, 전략별 성과와 판단·체결 이력 |
| `src/trading_contest/optimization.py` | 공통 최적화 인터페이스, Grid Search, 수익률·낙폭 적합도 |
| `src/trading_contest/genetic.py` | 동일 인터페이스의 고정 시드 유전 탐색 |
| `src/trading_contest/targets.py` | 분할 경계를 적용하는 전환점·Triangle Target |
| `src/trading_contest/esn.py` | 표준화, 희소 reservoir, ridge readout 및 캔들 기반 추론 |
| `src/trading_contest/walk_forward.py` | 학습·검증·테스트 시간 분할, 기준전략 비교 및 비용 민감도 |
| `src/trading_contest/mcp.py` | 주입형 시세 어댑터, 주문 요청 빌더와 전송·응답 변환 계약 |
| `src/trading_contest/audit.py` | 실험 메타데이터, 매매·관망 판단, 모의 체결과 성과의 SQLite 로그 |

## 데이터와 의사결정

`CandleSource` → `CandleStore` → 지표·시장 상태 → `Strategy` → `RiskManager`

전략은 관망을 포함한 판단과 근거를 반환한다. 위험 관리 모듈은 현금·보유 수량과 기준 가격으로 주문 규모를 정하거나 주문을 보류한다. 백테스트는 판단 시점까지 완결된 캔들만 전략에 전달하며 판단과 체결을 결과 객체에 보관한다.

## 지표와 시장 분류

- EMA20·EMA50은 최초 N개 종가의 산술평균으로 시작한다. 이후 `EMA += (2 / (N + 1)) × (종가 − EMA)`를 적용한다.
- RSI14는 15개의 종가에서 구한 14개 변화의 양의 부분과 음의 부분의 크기를 각각 평균한다. 이후 각 평균에 Wilder 갱신 `평균 += (관측값 − 평균) / N`을 적용한다. RSI는 `100 × 평균 상승폭 / (평균 상승폭 + 평균 하락폭)`이다. 둘 다 0이면 50, 하락폭만 0이면 100, 상승폭만 0이면 0이다.
- ATR14에서 TR은 `max(고가 − 저가, |고가 − 이전 종가|, |저가 − 이전 종가|)`다. 구간 첫 봉의 TR은 고가 − 저가다. 최초 N개의 TR 평균을 초기값으로 쓰고 이후 Wilder 갱신을 적용한다.
- 지표 입력에 `None`이나 비유한 값이 있으면 해당 지표의 유효 구간을 끊고 다시 초기화한다. EMA·RSI는 종가를, ATR은 고가·저가·종가를 검사한다. 이력이 부족하면 `None`을 반환하며 거래량은 계산에 사용하지 않는다.
- 시장 분류의 기본값은 EMA20 − EMA50 격차가 +0.5 ATR14 이상이고 최근 5봉의 EMA20 봉당 변화가 +0.10 ATR14 이상이면 상승장이다. 두 값이 각각 −0.5 ATR14 및 −0.10 ATR14 이하면 하락장이다. 나머지와 ATR 0은 횡보장, 지표 이력 부족은 판단 불가다. `RegimeConfig`에서 조정한다.

## 기본 전략과 위험 관리

| 전략 | 매수 (미보유) | 매도 (보유) |
| --- | --- | --- |
| 추세 추종 | EMA20 > EMA50 및 10봉 종가 수익률 ≥ +0.5% | EMA20 ≤ EMA50 또는 10봉 수익률 ≤ −0.5% |
| 평균 회귀 | Wilder RSI14 ≤ 30 | Wilder RSI14 ≥ 55 |
| 변동성 돌파 | 현재 종가 > 직전 10봉 최고가 + 0.05 × 직전 봉 ATR14 | 현재 종가 < 직전 10봉 최저가 − 0.05 × 직전 봉 ATR14 |
| Buy & Hold | 첫 완결 봉부터 최초 체결까지 매수 신호 | 전략 자체 매도 신호 없음 |

필요한 데이터가 부족하거나 조건을 충족하지 않으면 관망한다. 각 전략의 생성자에서 기간과 임계치를 바꿀 수 있다. 시장 상태는 전략 컨텍스트에 제공되며 기본 신호에 별도 필터로 적용하지 않는다. 비교 전략을 포함한 모든 전략에 공통 위험 규칙을 적용한다.

테스트용 기본값은 초기 현금 1,000만 원, 최소 주문 5,000원, 종목별 50%, 전체 80%, 매입가 기준 3 × ATR14 손절, 초기 자금 대비 누적 손실 20%다. 주문은 현금과 수수료를 감당할 수 있는 범위에서 소수점 8자리로 내림하며, 매도는 보유 수량 한도에서만 체결한다. 기존 보유의 평가 비중 초과는 추가 매수를 제한한다. ATR은 매수 신호 시점 값을 고정하고 당시 이력이 부족하면 진입 후 최초 양의 ATR을 사용한다. 손절은 완결 종가가 손절가 이하일 때 다음 시가 전량 청산을 요청한다. 손실 한도는 시가·종가 평가액으로 확인하며 한도 도달 후 신규 진입을 잠그고 종가 판단에서 보유분의 청산 신호를 낸다.

## 체결과 성과 집계

- 한 실행에서 단일 종목·주기의 시간순 OHLC를 받는다. 전략 판단의 종목과 시각은 현재 완결 봉과 일치해야 한다. 신호는 다음으로 제공된 봉의 시가에 매수·매도하며 그 주문에 한 번의 체결 기회를 부여한다. 체결 시 현금·수량·최소 금액을 재검사하고 거절된 주문이나 마지막 봉의 신호는 미체결로 집계한다.
- 체결가는 시가 × `(1 ± (슬리피지 + 스프레드 / 2))`로 계산하고 수수료를 체결 금액에 적용한다. 세 비용의 기본값은 0이다. 부분 체결이나 호가 깊이는 모델링하지 않는다.
- 종료 시 포지션은 마지막 종가로 평가한다. 수익률은 최종 평가액 / 초기 현금 − 1이며 MDD는 초기 현금과 이후 종가 평가액의 최고점 대비 최대 하락률이다. 거래 횟수는 청산된 왕복 거래 수다. 승률은 수수료 차감 후 이익 거래 수 / 청산 수이며 Profit Factor는 실현 이익 합 / 실현 손실 절댓값 합이다. 이익만 있으면 Profit Factor는 무한대이고, 청산된 거래가 없으면 승률·Profit Factor는 미정이다. 청산 결과가 모두 손익 0이면 Profit Factor는 미정이다.

## MCP 연동 경계

`McpCandleSource`는 문서화된 `market_price` 인수만 구성하고 주입받은 전송 및 디코더를 호출한다. 테스트에서는 가짜 전송·디코더만 사용한다. **미확인 항목**은 정상 응답 봉·시간·숫자·거래량 필드, 오류 반환 형식, 주문 접수 및 체결 응답 구조다. 실제 전송과 실제 응답 디코더, 주문 실행 구현체는 제공하지 않는다. `order_arguments`는 문서화된 `place_order` 인수만 검증하고 반환한다. 시장가 매수 금액은 원화로 명시하며 백테스트의 모의 수량을 자동으로 변환하지 않는다.

## 로컬 저장과 연구 로그

`SqliteCandleStore`는 캔들을 종목·주기·UTC 마감 시각으로 저장하고 동일 키는 업데이트한다. Decimal은 정밀도를 유지하며 구간 조회는 시작 포함·끝 제외다. 실험용 가상 데이터에는 `SYNTHETIC-*` 시장명을 사용하며 실제 데이터와 분리된 DB에 저장한다.

`SqliteAuditLog`는 실행 ID로 연구 이벤트와 백테스트를 조회한다. `record_research`에는 실험 설정·시드 등의 메타데이터를 기록하고, `record_backtest`는 선택한 실행의 판단·모의 체결·성과를 한 트랜잭션으로 기록한다. Decimal은 로그 JSON에서 문자열로 반환된다.

## GA와 ESN

`WalkForwardValidator(..., optimizer=GeneticSearch())`로 Grid Search와 같은 탐색 공간·적합도·분할을 사용한다. GA에는 시드, 세대 수, 변이율, 평가 예산을 설정할 수 있다. 두 탐색 방식의 성능을 비교하려면 평가 예산과 데이터 분할을 함께 기록한다.

`CandleEsn.fit(training)`은 학습 구간 내부에서 충분히 관측된 Triangle Target만 사용한다. 표준화 통계와 읽기 가중치는 학습 구간에 고정되며 `CandleEsn.predict`는 이후의 같은 종목·주기만 받는다. `EsnSignal`은 해당 모델을 기존 오프라인 엔진에 연결한다. 이는 가상 데이터에서 동작을 검증한 모델이다. 실제 데이터 기반 학습·최적화나 투자 성과 검증은 수행하지 않았다. 타깃 수식, 시간 경계와 워크포워드 예제는 [연구 설계](docs/research_method.md)에 있다.

## 오프라인 데이터와 실험

로컬 CSV는 헤더가 있는 표, JSON은 객체 배열로 읽는다. 한 파일은 한 종목·주기이며 `closed_at`은 봉의 마감 시각이다. 열 이름이 다르면 `columns={"closed_at": "time"}`처럼 지정한다. ISO 8601 오프셋이 없는 시각은 `naive_timezone="UTC"` 또는 `"KST"`로 해석하고 UTC로 변환한다. 입력 출처는 명시하고 합성 종목에는 `SYNTHETIC-` 접두사를 사용한다.

```python
from trading_contest.data_input import DataOrigin, load_ohlcv

bars, validation = load_ohlcv(
    "tests/fixtures/synthetic_ohlcv.csv", market="SYNTHETIC-OHLCV",
    interval="1h", origin=DataOrigin.SYNTHETIC, minimum=2,
)
validation.write("reports/ohlcv_validation.json")
if not validation.valid:
    raise ValueError(validation)
```

`minimum`은 실험의 워밍업과 학습·검증·테스트 길이에 맞춰 설정한다. 정확히 같은 중복은 하나로 줄인다. 값이 다른 중복, 누락, 잘못된 시각, 정합성 오류와 설정한 `max_price_ratio`·`max_volume` 초과는 검증 보고서에서 확인한다. 누락 봉은 삽입하지 않는다.

- `experiments.Experiment`에 `TrainingData.from_candles(training)`, 난수 시드, 실험 설정, 전략 파라미터, GA 결과, ESN 모델 및 백테스트 결과를 기록한다. `save_experiment`와 `load_experiment`로 `models\` 또는 `reports\` 아래의 버전형 JSON을 저장하고 읽는다. 모델 버전과 파일 스키마 버전은 별도로 관리한다. 예제는 `tests/test_offline_research.py`에 있다.
- `PortfolioBacktester.run(series, strategies)`에는 같은 시간 격자의 합성 OHLCV와 종목별 전략을 전달한다. `PortfolioAllocator(symbol_weights=...)`로 종목별 신규 편입 상한을 지정할 수 있다. 하나의 현금 계좌에서 매도 우선, 신호 시간과 종목명 순으로 처리한다. 미관측 종목은 마지막 종가로 평가한다. 종목 수익률과 MDD는 초기 계좌 자본에 종목의 누적 현금흐름과 보유 평가액을 합한 기여도 곡선으로 계산한다. 상관계수는 시작·종료 시각이 같은 종가 수익률 쌍의 피어슨 상관이며 표본이 부족하거나 일정하면 `None`이다.
- `WalkForwardValidator.run_continuous(candles, search)`는 기존 폴드별 평가, 같은 체결 정책의 독립 계좌 평가, 현금·포지션·미체결 주문을 승계하는 연속 평가를 반환한다. 겹치는 테스트 봉에는 먼저 시작한 폴드의 설정만 적용한다. 현재 연속 평가의 입력은 단일 종목이며 다종목 고정 전략 평가는 `PortfolioBacktester`에서 실행한다.
- `BacktestConfig`는 수수료·슬리피지·스프레드를, `FillPolicy`는 봉 단위 지연, 실패 횟수·시도 한도, 최대 체결 수량, 최소 주문 금액과 수량 자릿수를 지정한다. 체결의 기준은 다음 시가이며 봉 사이의 갭을 그대로 반영한다. 잔량이 부족하면 다음 관측 봉에서 재시도하고, 시도 한도를 넘긴 잔량과 마지막에 열린 주문은 별도 집계한다.
- Mock 운용에서는 `MockMcp(latency=...)`와 `PaperTrader(timeout=..., max_fill_quantity=...)`로 시간 초과 및 부분 체결을 재현한다. 잔량, 체결, 현금 및 포지션의 변경은 같은 SQLite 트랜잭션에 기록한다. `reconcile()`은 로컬 체결 장부를 재생해 계좌 불일치를 점검한다. GA·ESN은 오프라인 연구에서만 사용한다.
- `NextOpenBacktester(incremental=True)`는 한 실행 안에서 EMA·RSI·ATR과 ESN 상태를 재사용한다. `BacktestCache`는 설정과 입력이 같은 내장 전략의 결과를 제한된 수만큼 메모리에 보관한다. `.\.venv\Scripts\python.exe tests/run_offline_benchmark.py`로 결과 일치 여부, 실행 시간, Python 할당 메모리 피크를 비교한다.

## 로컬 확인

개발 작업 루트는 `D:\Tradingcontest`다. 로컬 CPython 3.11.15는 `.python\cpython-3.11.15-windows-x86_64-none`에 있고 가상환경은 `.venv`에 있다. 아래 설정을 현재 PowerShell 세션에 적용한 뒤 구문 검사와 오프라인 테스트를 실행한다.

```powershell
Set-Location -LiteralPath 'D:\Tradingcontest'
$root = (Get-Location).Path
New-Item -ItemType Directory -Force -Path data, logs, models, reports, .cache/pip, .cache/tmp, .uv-cache | Out-Null
$env:PYTHONPATH = Join-Path $root 'src'
$env:PYTHONPYCACHEPREFIX = Join-Path $root '.cache/pycache'
$env:UV_CACHE_DIR = Join-Path $root '.uv-cache'
$env:UV_OFFLINE = '1'
$env:PIP_CACHE_DIR = Join-Path $root '.cache/pip'
$env:PIP_NO_INDEX = '1'
$env:PIP_DISABLE_PIP_VERSION_CHECK = '1'
$env:TEMP = Join-Path $root '.cache/tmp'
$env:TMP = $env:TEMP
$env:TMPDIR = $env:TEMP
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m compileall -q src tests
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe tests/run_comparison.py
```

가상환경을 새로 만들 때는 위 세션에서 `uv venv --offline --seed --python .\.python\cpython-3.11.15-windows-x86_64-none\python.exe .venv`를 실행한다. 시드 패키지는 프로젝트의 `.uv-cache`에서 읽으며 런타임 외부 의존성은 없다.

시세 SQLite는 `data\`, 감사 로그는 `logs\`, 모델을 내보내는 경우에는 `models\`, 백테스트 결과와 모의 장부는 `reports\` 아래의 파일 경로를 지정한다. 모델은 기본적으로 메모리에서 사용된다. 위 PowerShell 설정은 Python 바이트코드·pip·임시 파일을 `.cache\` 아래에, uv 캐시를 `.uv-cache\`에 둔다. 테스트의 임시 SQLite는 `tests\`에서 생성하고 정리한다.

워크포워드와 Grid Search 관련 테스트만 확인하려면 같은 가상환경에서 `-m unittest discover -s tests -p test_research.py -v`를 실행한다. 기본 탐색 범위에 대한 가상 데이터 실험은 [연구 설계의 재현 예제](docs/research_method.md#가상-데이터-재현)를 사용한다.
