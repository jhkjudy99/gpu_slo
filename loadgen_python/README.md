# vLLM 81-condition load generator

환경변수만 바꿔 `vllm bench serve`를 실행하는 Python 표준 라이브러리 기반 wrapper입니다.
**Python 3.10 이상**, 부하발생기 머신에 설치한 vLLM CLI, 실행 중인 vLLM 서버가 필요합니다.
서버를 자동 실행하거나 서버 설정을 변경하지 않습니다.

## 빠른 시작

서버를 별도 터미널/머신에서 실행합니다. GPU·모델에 맞는 vLLM 설치는 미리 완료해야 합니다.
클라이언트와 서버의 vLLM 버전을 고정해 사용하는 것을 권합니다.

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct --host 0.0.0.0 --port 8000 --max-model-len 8192
```

압축을 푼 디렉터리에서:

```bash
cp .env.example .env
# .env의 MODEL, BASE_URL, RPS 값 등을 서버에 맞게 편집
python loadgen.py
```

`.env`는 현재 작업 디렉터리에서 찾습니다. 다른 파일은 `ENV_FILE=/path/to/run.env`로 지정합니다.
기존 shell 환경변수가 `.env`보다 우선합니다. 값은 문자 그대로 읽으며 `$VAR`/명령 치환은 지원하지 않습니다.
모델 경로에 공백이 있으면 따옴표를 사용하세요.

## 조건 선택

| 축 | 환경변수 | 기본 수준 |
|---|---|---|
| 입력 길이 | `INPUT_CLASS` | S=128, M=512, L=4096 tokens |
| 출력 길이 | `OUTPUT_CLASS` | S=32, M=256, L=1024 tokens |
| 평균 도착률 | `RATE_LEVEL` | LOW=1, MEDIUM=2, HIGH=3 req/s |
| 도착 간격 CV | `BURST_LEVEL` | SMOOTH=0.5, POISSON=1, BURSTY=2 |

단일 조건 실행:

```bash
INPUT_CLASS=L OUTPUT_CLASS=S RATE_LEVEL=HIGH BURST_LEVEL=BURSTY python loadgen.py
```

모든 81조건 순차 실행:

```bash
RUN_MODE=matrix python loadgen.py
```

`matrix`에서는 네 선택 변수가 **설정되지 않았으면 ALL**입니다.
`.env`에 단일 조건 선택값이 있으면 matrix에서도 필터로 적용됩니다.
정확히 81조건을 강제하려면:

```bash
RUN_MODE=matrix INPUT_CLASS=ALL OUTPUT_CLASS=ALL RATE_LEVEL=ALL BURST_LEVEL=ALL python loadgen.py
```

부분 조합과 반복:

```bash
RUN_MODE=matrix INPUT_CLASS=S,L OUTPUT_CLASS=S,L RATE_LEVEL=HIGH BURST_LEVEL=ALL python loadgen.py
RUN_MODE=matrix REPEATS=3 SHUFFLE_CASES=1 python loadgen.py
```

`REPEATS=3`이면 243회입니다. 반복 r에서 seed는 `SEED+r-1`이고 동일 반복 내 모든 조건에
같은 seed를 전달합니다. 동일 길이·요청 수·vLLM 버전에서는 같은 무작위 요청 목록을 재사용하도록
설정합니다. 이것이 실측 도착 시각까지 같다는 보장은 아닙니다.

## 실행 전 미리 보기

```bash
RUN_MODE=matrix DRY_RUN=1 python loadgen.py
```

vLLM 설치나 서버 접속 없이 81개 명령과 config를 생성합니다. 부하를 전송하지 않습니다.
자동 ratio 모드의 dry run은 현대 vLLM의 고정 길이 값 `0`을 가정합니다.
실제 실행에서는 설치한 `vllm bench serve --help`를 읽어 옵션 지원 여부와 ratio를 확인합니다.
인식하지 못하면 추측해서 부하를 보내지 않고 종료합니다.

## 도착률 설정

`RATE_MODE=fixed`는 길이 프로파일에 관계없이 같은 LOW/MEDIUM/HIGH RPS를 사용합니다.
기본 1/2/3 RPS는 예시이며 서버 용량의 30/60/90%라는 뜻이 아닙니다.

```bash
RATE_MODE=fixed RPS_LOW=2 RPS_MEDIUM=5 RPS_HIGH=10 python loadgen.py
```

`RATE_MODE=normalized`는 `reference_rps * rate_factor`로 계산합니다.
이 코드는 용량을 자동 측정하지 않습니다. Poisson 도착에서 미리 정한 SLO·큐 안정성 기준으로
측정한 reference를 입력하세요.

```bash
RATE_MODE=normalized REFERENCE_RPS=10 python loadgen.py
```

위 예시는 모든 프로파일에 같은 reference를 사용하며 LOW/MEDIUM/HIGH는 3/6/9 RPS입니다.
프로파일별 reference를 쓰려면 `CAPACITY_FILE`에 아래 형태의 JSON 파일을 지정합니다.
선택한 모든 프로파일의 항목이 있어야 하며 `CAPACITY_FILE`이 `REFERENCE_RPS`보다 우선합니다.
실험에서 측정한 숫자를 채우세요. 예시를 실제 용량으로 취급하지 마세요.

```json
{"SS": 20, "SM": 15, "SL": 5, "MS": 15, "MM": 10, "ML": 4, "LS": 5, "LM": 3, "LL": 2}
```

```bash
RUN_MODE=matrix RATE_MODE=normalized CAPACITY_FILE=capacity.json python loadgen.py
```

프로파일별 정규화는 용량 대비 압박 정도를 비교합니다. 길이 자체의 영향을 보려면
동일한 절대 RPS 비교도 수행하세요. 여러 서버를 비교할 때 각 서버 용량으로 정규화하면
같은 RPS 비교가 아니므로 두 관점을 구별해야 합니다.

## vLLM에 전달되는 설정

- random dataset, prefix 길이 0, 고정 입출력 길이, completions API (`--backend vllm`).
- `--burstiness = 1 / CV²`: SMOOTH=4, POISSON=1, BURSTY=0.25.
- `--ignore-eos`: EOS에 의한 조기 종료를 방지하고 지정한 출력 길이까지 생성하도록 요청.
- `--save-result --save-detailed`: 결과와 요청별 길이·지연 등 저장.
- P50/P95/P99 TTFT, TPOT, ITL, E2E latency를 요청.
- 기본 `MAX_CONCURRENCY=0`은 옵션을 생략하여 클라이언트 동시성 제한을 두지 않음.
- sampling, scheduler, prefix cache 등 서버 정책은 별도로 고정하고 기록해야 함.

`random-range-ratio`의 고정 길이 값은 현대 버전에서 0, 일부 오래된 버전에서 1입니다.
자동 인식이 안 되면 설치한 버전의 도움말/소스 확인 후 `FIXED_LENGTH_RATIO=0` 또는 `1`로
명시하세요. 필요한 CLI 옵션이 빠진 설치는 실행 전에 오류를 냅니다.

`MODEL`은 클라이언트가 로드할 모델/tokenizer ID 또는 로컬 경로입니다. 서버가 별칭을 쓰면
`SERVED_MODEL_NAME`을 별도로 지정합니다. tokenizer가 다르면 `TOKENIZER`를 지정하세요.
인증은 `OPENAI_API_KEY`를 vLLM subprocess에 상속합니다. `.env`에 비밀키가 있다면 공유하지 마세요.

## 주요 추가 환경변수

| 변수 | 기본값 | 의미 |
|---|---|---|
| `INPUT_TOKENS_S/M/L` | 128 / 512 / 4096 | 입력 길이 수준 |
| `OUTPUT_TOKENS_S/M/L` | 32 / 256 / 1024 | 출력 길이 수준 |
| `CV_SMOOTH/POISSON/BURSTY` | 0.5 / 1 / 2 | 도착 간격 CV 목표 |
| `NUM_PROMPTS` | 1000 | 조건당 측정 요청 수 |
| `NUM_WARMUPS` | 0 | 지원 버전에서 추가 warmup 요청 수 |
| `SEED` / `REPEATS` | 42 / 1 | 무작위 seed / 반복 횟수 |
| `SHUFFLE_CASES` / `ORDER_SEED` | 0 / 2026 | 조건 실행 순서 무작위화 |
| `COOLDOWN_SECONDS` | 10 | 조건 사이 대기 시간 |
| `RUN_TIMEOUT_SECONDS` | 0 | 조건당 client 실행 제한. 0=무제한 |
| `MAX_CONCURRENCY` | 0 | 0=제한 생략. 양수이면 도착 패턴에 영향 가능 |
| `MAX_MODEL_LEN` | 0 | 양수이면 로컬에서 input+output 예산 검증. 서버 설정은 변경하지 않음 |
| `RESULT_DIR` | results | 결과 저장 디렉터리 |
| `CONTINUE_ON_ERROR` | 0 | 오류가 난 뒤 다음 조건 진행. timeout/중단은 항상 정지 |
| `VLLM_BIN` | vllm | vLLM 실행 파일 경로. shell 명령 문자열을 넣지 않음 |

`.env.example`은 추가 예산 검증을 위해 `MAX_MODEL_LEN=8192`를 지정합니다.

## 결과와 실패 처리

매 실행마다 고유한 디렉터리를 만들기 때문에 이전 결과를 덮어쓰지 않습니다.

- `manifest.json`: 선택한 전체 조건, 유효 설정, seed, 실행 계획.
- `cli-help.txt`: 실행에 사용한 CLI 도움말. dry run에서는 미검사 안내.
- `summary.csv`: 조건별 목표 RPS/CV, 상태, 성공·실패 수와 주요 지연/처리량.
- `<조건>/config.json`: 실제 argv, 시작·종료 UTC 시각, return code, 오류·길이 경고.
- `<조건>/console.log`: 실시간 콘솔 출력 복사본.
- `<조건>/benchmark.json`: vLLM 원본 결과. dry run에서는 생성하지 않음.

CLI가 0으로 종료해도 `completed < NUM_PROMPTS`이면 요청 실패로 처리하고 종료코드 1을 반환합니다.
결과 JSON 누락/파손도 실패입니다. 길이 관측값이 목표와 다르면 config에 경고를 기록합니다.
자체 설정 오류는 종료코드 2, Ctrl-C는 130입니다. Ctrl-C/timeout에서 client 프로세스 그룹을
정리하고 다음 조건으로 넘어가지 않습니다. 서버에는 처리 중인 요청이 남을 수 있으므로
서버가 비워진 것을 확인한 뒤 다음 실행을 시작하세요.

## 연구 해석 시 유의점

1. **목표 RPS/CV와 실제 도착 RPS/CV는 다릅니다.** Gamma sampling과 클라이언트 처리량,
   OS scheduling 때문에 유한한 표본에서는 차이가 납니다. manifest에는 목표값을 기록합니다.
   실제 도착 시각은 서버 ingress/access log로 검증하세요. `request_throughput`은
   배출 완료까지 포함한 성공 처리량이며 도착률 측정값이 아닙니다.
2. 동일 `NUM_PROMPTS`이면 부하 주입 시간은 대략 `NUM_PROMPTS / RPS`이지만 고정 시간이
   아닙니다. 완료 대기 시간은 별도입니다. NUM_PROMPTS를 충분히 정하고 seed 반복을 사용하세요.
3. random prompt의 tokenize/decode round trip과 special token 처리로 실측 입력 길이가 목표와
   다를 수 있습니다. 원본 결과의 `input_lens/output_lens`와 config 경고를 확인하세요.
4. 같은 요청 목록을 여러 번 쓰면 prefix cache가 비교를 바꿀 수 있습니다. 순수 길이·도착
   효과를 볼 때는 서버에서 prefix caching을 끄거나 모든 조건의 cache 초기 상태를 통제하세요.
   cooldown은 cache를 지우지 않습니다.
5. vLLM 자체 readiness/test/warmup 요청은 측정 요청 외에 존재할 수 있습니다. 서버 지표와
   맞출 때 측정 구간·request ID를 확인하세요. GPU/CPU/KV queue 시계열 수집은 이 wrapper의
   기능에 포함하지 않았으며 Prometheus/DCGM 등 별도 collector를 사용하세요.
6. 이 81조건은 **Gamma 도착** 실험입니다. 피크 세기·지속 시간·주기를 지정하는 별도
   주기적 burst 실험은 포함하지 않습니다.

## 검증

```bash
python -m unittest discover -s tests -v
```

테스트는 CLI 대역을 사용해 81조합 생성, 인자 매핑, 신·구 ratio 인식, 환경변수 검증,
실행 결과 저장, 요청 일부 실패, client timeout을 확인합니다. 실제 GPU/vLLM 서버 성능 검증은
사용자 환경에서 수행해야 합니다.

공식 참고:
- https://docs.vllm.ai/en/latest/cli/bench/serve/
- https://github.com/vllm-project/vllm/blob/main/vllm/benchmarks/serve.py
