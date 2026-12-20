# 서버를 케이스별로 재생성하는 81조건 실험 실행기

GPU에서 실행하는 LLM의 워크로드로 인한 SLO 위반을 CPU, 메모리, vLLM, DCGM 등의
서버 지표로 미리 예측할 수 있는지 연구하기 위한 실험 코드입니다. 기본 81조건은
입력 길이 × 출력 길이 × 평균 RPS × Gamma 도착 간격 CV의 각 3수준 조합입니다.
`BURST_LEVEL`의 기본 CV는 SMOOTH=0.5, POISSON=1, BURSTY=2입니다.
동일한 평균 RPS에서도 CV가 크면 짧은 요청 간격과 긴 공백이 더 불규칙하게 나타납니다.

Linux + Bash 4.4 이상, 호스트 Python 3.10 이상, Docker/NVIDIA Container Toolkit이 필요합니다.
호스트에 vLLM 또는 aiohttp를 설치할 필요는 없습니다. 부하발생기 이미지 안에 Python과 aiohttp가
있어야 하며 기본값은 기존에 사용하던 `vllm/vllm-openai:v0.19.0`입니다.

## 사용

실행 스크립트와 Python 모듈은 같은 디렉터리에 둡니다.

- `run_whole_exp.sh`: Docker 생명주기 제어. .env 에 있는 모든 실험 진행
- `run_one_exp.sh`: 실행 중인 모델 서버에 선택한 한 조건만 전송.
- `run_existing_exp.sh`: 기존 run을 실행 중인 서버에서 이어서 진행.
- `.env`: 사용자가 수정하는 설정. 기본 81조건 전체.
- `case_worker.py`: 고정 warmup·준비/유휴 확인·측정 구간 기록.
- `loadgen.py`: 비동기 HTTP 요청과 결과 집계. bench CLI를 호출하지 않음.
- `metrics_python/getting_metrics_all.py`: 단일 구간 또는 CSV의 측정 구간별 Prometheus 지표 추출.

`.env`에서 먼저 모델 경로와 GPU/병렬화/서버 옵션을 실제 환경에 맞게 수정하세요.
120B 모델을 실행할 수 있는 GPU 용량과 병렬화는 사용자가 정해야 합니다.
기존 `vllm-gpt-120b`가 실행 중이면 자동 종료하지 않고 오류로 중단합니다.
필요하다면 기존 서버를 직접 중지한 뒤 시작하세요. 이 실행기가 만든 서버만 자동 종료합니다.

```bash
# 계획만 확인: Docker 실행·서버 접속 없이 81개 조건 생성
DRY_RUN=1 bash run_whole_exp.sh .env

# 실제 81조건 실행
bash run_whole_exp.sh .env

# 부분 선택: 2×2×1×3=12조건
INPUT_CLASS=S,L OUTPUT_CLASS=S,L RATE_LEVEL=HIGH bash run_whole_exp.sh .env

# 단일 조건: env에 ALL이 있으므로 네 선택값도 명시
RUN_MODE=single INPUT_CLASS=L OUTPUT_CLASS=S RATE_LEVEL=HIGH BURST_LEVEL=BURSTY \
  bash run_whole_exp.sh .env
```

shell 환경변수가 설정 파일보다 우선합니다. 파일은 shell source가 아닌 literal parser로 읽습니다.
`$VAR` 치환·명령 실행은 지원하지 않습니다. `SERVER_ARGS_JSON`은 JSON 배열이며 shell eval을 하지 않습니다.

## 기존 모델 서버에 단일 조건 실행

`run_one_exp.sh`는 기존 서버를 사용하는 경로입니다. 모델 로딩과 재시작을 수행하지 않으며
선택한 한 조건의 공통 warmup, 유휴 확인, 측정과 결과 집계를 수행합니다.
아래 명령은 이 README가 있는 디렉터리에서 실행합니다. `../../.env`는 상위 `workload/.env`입니다.

```bash
# 단일 조건 계획만 확인
DRY_RUN=1 bash run_one_exp.sh ../../.env L S HIGH BURSTY

# 기존 서버에 단일 조건 전송
bash run_one_exp.sh ../../.env L S HIGH BURSTY

# 네 위치 인자를 생략하면 shell 환경변수와 설정파일의 선택값 사용
INPUT_CLASS=M OUTPUT_CLASS=M RATE_LEVEL=MEDIUM BURST_LEVEL=POISSON \
  bash run_one_exp.sh ../../.env
```

네 위치 인자의 순서는 입력 길이, 출력 길이, RPS, burst 수준입니다. 위치 인자가 선택값
환경변수와 설정파일보다 우선합니다. `RUN_MODE=single`, `REPEATS=1`을 고정하므로 설정파일에
matrix와 여러 반복이 있어도 한 번만 실행합니다. `ALL`, 쉼표 목록과 잘못된 선택값은
계획 생성 전에 거부합니다. 네 선택값이 어디에도 없으면 기존 single 기본값인
`M M MEDIUM POISSON`을 사용합니다.

`BASE_URL`은 기존 서버의 주소여야 하며 현재 planner는
`http://127.0.0.1:SERVER_PORT` 또는 `http://localhost:SERVER_PORT`를 지원합니다.
서버의 `/health`, `/v1/models`, `/tokenize`, `/v1/completions`, `/metrics`에 접근할 수 있어야 합니다.
단일 경로에는 로컬 `MODEL_DIR`가 필요하지 않습니다. 서버 버전, 실제 실행 옵션, GPU/병렬화,
prefix cache 정책과 길이 제한은 외부 서버의 설정을 별도로 기록하고 일치시켜야 합니다.
`plan.json`의 서버 설정은 입력값이며 기존 서버에 실제 적용된 옵션을 뜻하지 않습니다.

실행 모드는 `plan.json`의 `execution_mode`에 `existing_server_single` 또는
`fresh_server_per_case`로 남깁니다. 단일 경로의 `images.txt`에는 부하발생기 이미지 ID만 기록하며
서버 로그·명령·이미지 ID는 자동 수집하지 않습니다. 해당 실행이 만든 부하발생기와 worker만
정리하고 모델 서버는 유지합니다. `KEEP_LOADGEN` 동작도 기존과 같습니다.
완료 counter는 시작 기준값을 `status.json`에 기록하고 이번 warmup·측정 완료 수를 더해
확인합니다. 마지막 케이스 뒤 cooldown은 생략합니다.

이 경로는 cache reset이나 sleep/wake를 자동 수행하지 않습니다. 유휴 확인과 공통 warmup만으로
이전 실험의 모든 상태가 초기화되지는 않습니다. 중단 후 서버에 처리 중인 요청이 남을 수 있으며,
재사용 실험의 격리 절차는 아래 검토 내용을 참고해 별도로 적용합니다.

## 기존 run 이어서 실행

```bash
# cases.tsv의 38번째 조건부터 진행. 이미 성공한 케이스는 건너뜀
bash run_existing_exp.sh runs/20261219T134721-3356077 38
```

현재 checkout의 worker와 loadgen을 `runtime/resume-<UTC시각>-<PID>/`에 복사해 사용합니다.
최초 `runtime/` 소스는 보존하며, 각 케이스의 `runtime_path.txt`에 적용한 소스 경로를 남깁니다.
기존 실패 폴더는 `_failed_attempts/`로 옮기고, 이전 시도의 측정 구간도 `summary.csv`에 유지합니다.
케이스별 `execution_mode.txt`를 CSV에 반영하므로 같은 run 안의 재생성/기존 서버 실행을 구분할 수 있습니다.
Ctrl-C/SIGTERM에서는 현재 worker를 취소한 뒤 CSV를 갱신합니다. 모델 서버는 종료하지 않습니다.

## 전체 실행의 컨테이너 동작

부하발생기 컨테이너는 실행 전체에서 한 번만 만들고 `docker exec`로 계속 재사용합니다.
`KEEP_LOADGEN=1`이면 모든 조건 종료 후에도 남겨 두며 종료할 명령을 화면에 출력합니다.
다음 배치 실행은 별도 이름으로 새 부하발생기를 만듭니다. 여러 배치를 동시에 실행하지 마세요.
모델 서버는 매 조건 새로운 container/process로 실행하고 종료 후 `--rm`으로 제거합니다.

서버 이미지/부하발생기 이미지는 시작할 때 실제 image ID를 확정해 전체 케이스에 사용합니다.
모델 파일은 read-only로 공유하지만 vLLM/Inductor/Triton/CUDA cache 디렉터리는 케이스마다 분리합니다.
서버 prefix caching은 항상 `--no-enable-prefix-caching`으로 비활성화합니다.
GPU 온도·클럭, OS page cache, 공유 GPU 사용자의 영향까지 초기화하는 것은 아닙니다.
기존 Grafana/Prometheus/DCGM 컨테이너는 재시작하지 않습니다.

## 케이스 하나의 절차

1. 모델 서버 생성. 서버 stdout/stderr를 즉시 파일에 연결해 `--rm` 뒤에도 로그 보존.
2. `/health` readiness 확인, `/v1/models`와 `/tokenize`로 모델·tokenizer 검증.
3. 모든 엔진의 running/waiting이 연속 0인지 확인.
4. 공통 warmup 재생. 첫 케이스에서 고정 workload 파일을 만들고 이후 케이스는 같은 내용을 재사용.
5. warmup 성공 요청 수와 실제 토큰 길이를 검증. tokenizer/workload hash가 달라도 실패.
6. 서버 request_success counter가 warmup 완료 수를 반영했는지 확인하고 running/waiting 연속 0 확인, 공통 settle 대기 후 재확인.
7. 측정 전 metrics snapshot 저장. 해당 케이스의 HTTP 부하 실행.
8. 측정 응답 완료 시각 기록, 서버 완료 counter 반영과 유휴 재확인, 측정 후 metrics snapshot 저장.
9. 서버 종료·제거 완료를 기다린 뒤 다음 조건으로 이동.

입력 준비·warmup 시간은 본 측정의 UTC 시작/종료 시각에 포함하지 않습니다.
측정 종료와 서버 유휴 확인 완료 시각은 구별해 events에 남깁니다.
`NUM_WARMUPS`와 기존 `COOLDOWN_SECONDS`는 이 실행기에서 사용하지 않습니다.
독립된 `WARMUP_*`, `CASE_COOLDOWN_SECONDS` 설정을 사용하세요.

## Timestamp와 진행률 로그

`run_one_exp.sh`와 `run_whole_exp.sh` 모두 콘솔에 KST(+09:00) 시각을 표시합니다.
케이스 worker는 `[현재 케이스/전체 케이스]`, 현재 단계, 케이스 경과 시간(`case_elapsed`),
이전 단계의 소요 시간(`prev_elapsed`), 최종 상태(`END status=...`)를 출력합니다.
worker 출력은 기존 케이스별 `client.log`에도 저장됩니다.
`status.json`에는 UTC 시작/종료 시각과 케이스 경과 시간(`elapsed_seconds`)을 기록하며,
각 단계 event에는 `case_elapsed_seconds`가 추가됩니다.
worker의 케이스 경과 시간은 readiness 시작부터 후처리까지이며, shell의 컨테이너 생성/종료와
케이스 간 cooldown 시간은 포함하지 않습니다.

본 측정 중 요청 진행률은 기본 10초마다 출력합니다. `.env`에 다음 값을 추가하거나
같은 이름의 shell 환경변수로 간격을 조정할 수 있습니다.

```ini
PROGRESS_INTERVAL_SECONDS=10
```

`0`이면 주기 출력만 끄며 시작·주입 완료·종료 로그는 계속 표시합니다.

| 필드 | 의미 |
| --- | --- |
| `launched` | 생성한 client task 수 / 전체 요청 수. 동시성 제한 때문에 실제 HTTP 전송 수와 다를 수 있음 |
| `finished` | 결과가 기록된 요청 수 / 전체 요청 수 및 완료율. 성공과 실패를 모두 포함 |
| `ok`, `failed` | 성공 수와 실패 수. 중단된 요청도 실패에 포함 |
| `client_pending` | 완료되지 않은 client task 수. 서버 running/queue 지표가 아님 |
| `not_launched` | 아직 client task를 생성하지 않은 요청 수 |
| `elapsed` | 본 측정 시작 후 경과 시간(초) |

`injecting`은 요청 주입 중, `injection_complete`는 모든 task 생성 완료,
`draining`은 남은 응답을 기다리는 단계입니다.
`planned_last_arrival`은 예정된 마지막 요청 도착까지의 시간이며 전체 완료 예상 시간은 아닙니다.
timeout/중단 시 완료율은 100% 미만으로 끝날 수 있습니다.
실행 시작 시 소스를 `runs/<RUN_ID>/runtime/`에 복사하므로 실행 중인 worker에는 소스 변경이 적용되지 않습니다.
새 실행 또는 `run_existing_exp.sh`로 재개할 때 현재 checkout의 코드를 사용합니다.

## 공통 warmup

기본은 입력 128/512/4096 × 출력 32/256/1024, 조합당 4개로 총 36요청입니다.
`SS → SM → SL → MS → MM → ML → LS → LM → LL` 순서이며 seed와 예정 간격이 고정됩니다.
측정의 RPS/CV/선택 등급을 바꿔도 공통 warmup은 바뀌지 않습니다.

요청당 token ID와 출력 길이·예정 시각을 `common_warmup.json`에 고정합니다.
캐시 격리용 request ID/salt는 요청마다 다르지만 계산 부하를 정의하는 token/길이/스케줄 hash는 같습니다.
첫 케이스와 tokenizer token pool hash가 다르면 이후 케이스를 실패 처리합니다.
실제 header 전송 시각과 전송 지연도 요청 로그에 있으므로 client가 warmup 스케줄을 따라가는지 확인하세요.
`WARMUP_CONCURRENCY`에 걸리거나 server가 느리면 실제 전송 간격은 달라질 수 있습니다.
36요청이 모든 batch/실행 경로를 충분히 warmup한다는 보장은 없으므로 예비실험 후 설정을 확정하세요.

## 결과

`RESULT_DIR/RUN_ID/` 아래에 저장하며 기존 RUN_ID를 덮어쓰지 않습니다.

공통:

- `plan.json`, `cases.tsv`: 확정한 조건·순서·warmup 설정.
- `common_warmup.json`: 모든 케이스에서 공유한 실제 warmup workload.
- `server-info.json`: 처음 준비된 서버의 모델/tokenizer 정보. run 폴더에 한 번만 저장.
- `images.txt`: 확정한 이미지 ID.
- `loadgen_container_id.txt`: 재사용한 부하발생기 ID.
- `summary.csv`: 계획된 케이스와 보존된 실패 시도의 상태·측정 구간·결과.
- `client.env`, `server.env`: 인증키를 포함할 수 있는 전달 파일. 공유하지 마세요.

케이스별:

- `server.log`, `server_command.txt`, `server.cid`: 서버 로그·옵션·ID.
- `client.log`: KST 시각, 단계별 경과 시간, 본 측정 요청 진행률.
- `status.json`: 진행 상태, 단계별 UTC 시각, 케이스 경과 시간.
- `warmup_requests.jsonl`, `warmup_summary.json`: 준비 요청과 검증 결과/hash.
- `idle_checks.jsonl`: 단계별 running/waiting 관측값.
- `requests.jsonl`, `benchmark.json`: 본 측정의 요청별 기록과 요약.
- `metrics_before.prom`, `metrics_after.prom`: warmup을 제외한 누적 counter 차분용 snapshot.
- `gpu_before.csv`, `gpu_after.csv`: 호스트 nvidia-smi가 있을 때 시작/끝 보조 snapshot.
- `cache/`: 해당 서버의 컴파일 관련 cache. 케이스마다 별도 보관.

worker의 주기적인 `/metrics` 수집과 `metrics_all.jsonl`/`metrics_measurement.jsonl` 생성은 제거했습니다.
기존 `METRICS_POLL_SECONDS` 설정도 사용하지 않습니다. 유휴 확인에 필요한 조회와 측정 전후 snapshot은 유지합니다.
시계열은 기존 Prometheus에서 아래 CSV의 측정 구간으로 조회합니다.
1초 표본에는 그보다 짧은 피크가 누락될 수 있습니다.
Prometheus histogram/누적 counter의 전체 프로세스 값에는 warmup이 포함되므로 구간 차분을 사용하세요.
TTFT는 client 첫 텍스트 수신까지, TPOT는 추정값, inter_chunk는 SSE chunk 간격이며 정확한 토큰별 ITL과 다릅니다.

오류 시 기본 중단합니다. `CONTINUE_ON_ERROR=1`이면 실패한 서버를 정리한 후 다음 케이스를 수행합니다.
Ctrl-C에서는 현재 worker와 모델 서버를 정리하고 중단합니다. 남은 부하발생기는 화면의 rm 명령으로 종료합니다.

## 측정 구간 CSV와 메트릭 추출

`summary.csv`는 계획 생성부터 존재하며, 측정 시작·응답 완료·실패·중단 시 갱신됩니다.
임시 파일을 완성한 뒤 교체하므로 갱신 도중 기존 CSV가 잘리지 않습니다.
측정 구간은 공통 warmup, 입력 준비, 측정 후 서버 유휴 확인을 제외합니다.
중단된 요청은 client task 취소 정리를 마친 시각까지 기록합니다.

| 열 | 의미 |
| --- | --- |
| `case` | `SS-MEDIUM-SMOOTH-rep01-seed42`와 같은 실험 종류 |
| `attempt`, `case_dir` | 실행 시도 식별자와 run 기준 결과 경로. 재시도 전 결과도 별도 행으로 유지 |
| `execution_mode` | 새 서버 또는 기존 서버에서 수행했는지 구분 |
| `status` | 준비·측정·후처리를 포함한 전체 케이스 상태 |
| `measurement_status` | 본 측정의 상태. 예: `ok`, `timeout`, `interrupted`, `request_failures` |
| `measurement_start`, `measurement_end` | `20261218235800` 형식의 KST 시각. `--start`/`--end`에 바로 사용 |
| `measurement_started_at_utc`, `measurement_finished_at_utc` | 소수 초를 보존한 UTC ISO 시각. CSV 일괄 추출에서 우선 사용 |
| `measurement_duration_seconds` | warmup과 후처리를 제외한 실제 측정 소요시간(초) |
| `error` | 실패·중단 원인. 기존 토큰 수·RPS·CV·지연 요약 열도 유지 |

14자리 시각은 시작을 초 단위로 올림하고 종료를 내림해 측정 밖 표본을 포함하지 않습니다.
안쪽 초 경계가 없는 짧은 구간은 이 두 열을 비우고 정밀 UTC 열을 사용합니다.
측정 전에 실패하면 측정 시각이 비어 있습니다. 측정이 성공한 뒤 유휴 확인에 실패한 경우에는
`status=failed`, `measurement_status=ok`로 구분하며 실제 측정 종료 시각을 보존합니다.
`kill -9`나 전원 종료처럼 정리 코드를 실행할 수 없으면 시작만 남을 수 있습니다.
이 경우 종료 시각을 추정하지 않으며, 완료된 다른 케이스의 구간은 계속 사용할 수 있습니다.

추출 도구에는 pandas/numpy가 필요합니다. 아래 명령은 저장소 루트에서 실행합니다.

```bash
# CSV의 각 측정 구간을 조회해 metrics_all.csv 하나로 저장
python3 metrics_python/getting_metrics_all.py \
  --csv runs/20261219T134721-3356077/summary.csv

# 주소나 저장 파일을 바꾸려면
python3 metrics_python/getting_metrics_all.py \
  --csv runs/20261219T134721-3356077/summary.csv \
  --prometheus http://localhost:9090 \
  --out result/20261219_metrics.csv

# 기존처럼 단일 구간만 추출
python3 metrics_python/getting_metrics_all.py \
  --start 20261218235800 --end 20261219000600

# 기존 run의 benchmark/status로 새 형식 CSV만 재생성
python3 case_worker.py summary --root runs/20261219T134721-3356077
```

일괄 추출은 입력 CSV 옆의 `metrics_all.csv` 한 파일로 저장합니다.
열 순서는 `case,time_kst,지표1,지표2,...`이며 `case` 값은 `summary.csv`와 같습니다.
기존 `summary.csv`는 실험 전체 결과를 보관하며, 지연 통계·실패 수를 매초 행에 반복해서 붙이지 않습니다.
재시도는 같은 `case`의 다른 시간 구간으로 포함합니다. 재시도 결과를 연결할 때는
`summary.csv`의 `attempt`와 측정 시작·종료 구간도 함께 확인합니다.
케이스마다 존재하는 지표가 다르면 전체 지표 열을 합치고 해당 케이스에 없는 값은 비워 둡니다.
단일 구간은 기존처럼 `result/metrics_<시작>_<끝>_1s.csv`에 저장하며 `--out`으로 바꿀 수 있습니다.
기본 Prometheus 주소는 `http://localhost:9090`입니다. Grafana 주소를 넣는 옵션은 아닙니다.

시작·종료가 있는 실패/중단 구간도 추출하고, 둘 중 하나가 없는 행은 이유를 출력하고 건너뜁니다.
기존 출력 파일은 덮어쓰지 않습니다. 조회나 저장에 실패한 행이 있어도 다음 행을 진행하고,
하나라도 실패하면 성공한 구간들을 저장한 뒤 종료코드 1을 반환합니다.
추출된 구간이 없으면 출력 파일을 만들지 않습니다. 재추출하려면 새 `--out` 경로를 지정하세요.
counter/histogram의 증가량은 해당 측정 구간 안의 표본끼리 차분하며, 구간 밖 warmup 표본을
보충하지 않습니다. 각 케이스에서 계산을 끝낸 뒤 행을 합치므로 케이스 간 차분이나 빈 시간대 행을
추가하지 않습니다. 첫 차분은 비어 있을 수 있고 결측을 0으로 채우지 않습니다.

## 검증 범위

이 패키지는 Bash 문법, 설정/81조합, 공통 warmup hash, Prometheus parser와
HTTP 모의 서버를 이용한 상태 전환·실패 처리를 검증했습니다. Docker 명령 대역을 이용해
부하발생기 1회 생성, 서버별 생성/제거, 실패 후 정리·재시작 동작도 검증했습니다.
실제 GPU 모델·NVIDIA runtime을 통한 end-to-end 실행은 검증 환경이 없어 수행하지 못했습니다.

## 서버 재생성 비용과 케이스 간 격리 검토

재시작 외에도 상태를 통제할 방법이 있습니다. 실험에서 비교할 기준은 각 케이스의
측정 시작 상태이며, 현재 구현은 전체 실행에서 프로세스 재생성을 사용합니다.
아래 방법은 검토 후보이며 이번 단일 실행 경로에는 자동 적용하지 않았습니다.

| 방법 | 통제하는 상태 | 남는 상태와 비용 |
|---|---|---|
| 서버 유지, 요청 drain, prefix caching 비활성화, 유휴 확인 | 잔여 요청과 prefix 재사용 | 프로세스 메모리, 컴파일 경로, GPU 온도 등의 순서 효과를 별도 검증 |
| 유휴 후 prefix cache reset | prefix cache 재사용 | 일반 allocator와 프로세스 상태는 유지 |
| sleep level 1 후 wake | KV cache 폐기, GPU 메모리 해제와 재할당 | 가중치의 CPU 보관과 복원 비용, 호스트 메모리 필요 |
| 프로세스 재생성, 사전 준비한 컴파일 cache 재사용 | 요청 상태와 프로세스 메모리 재생성 | 모델 로딩은 반복하며 compile cache 조건의 일관성 필요 |
| 현재처럼 프로세스와 컴파일 cache 모두 새로 생성 | 프로세스와 cache를 케이스별 격리 | 매 케이스 모델 로딩과 컴파일 비용 |

vLLM은 요청이 끝나고 참조가 없어지면 해당 KV block을 free queue에 반환합니다.
prefix caching을 사용하면 반환된 block의 내용이 재사용 후보로 남을 수 있습니다.
또한 GPU cache는 사전 할당하므로 `nvidia-smi` 메모리가 높게 유지되는 것만으로
이전 요청의 KV가 계속 점유 중이라고 판단할 수 없습니다.
[v0.19.0 KV block 관리](https://docs.vllm.ai/en/v0.19.0/design/prefix_caching/)와
[GPU cache 사전 할당](https://docs.vllm.ai/en/v0.19.0/configuration/optimization/)을 참고하세요.
논리적 KV 점유, running/waiting, GPU 메모리 기준 상태를 함께 확인하는 것이 적절합니다.

`POST /reset_prefix_cache`는 prefix cache 초기화 API입니다. v0.19.0 구현은 API 서버에서
실제 초기화 성공 여부를 확인하지 않고 HTTP 200을 반환하므로 응답 코드만으로 격리 성공을
판정할 수 없습니다. 해당 개발 API는 `VLLM_SERVER_DEV_MODE=1` 설정을 확인해야 합니다.
[v0.19.0 reset API 구현](https://docs.vllm.ai/en/v0.19.0/api/vllm/entrypoints/serve/cache/api_router/)과
[개발 API 환경변수](https://docs.vllm.ai/en/v0.19.0/configuration/env_vars/)에 근거합니다.

v0.19.0 sleep level 1은 가중치를 CPU에 보관하고 KV cache를 폐기합니다. 서버 시작 시
`--enable-sleep-mode`와 HTTP 개발 API 설정이 필요하며 `/sleep?level=1`, `/wake_up`을 사용합니다.
큰 모델에서는 호스트 RAM과 가중치 복원 시간도 고려해야 합니다. level 2는 가중치도 폐기하므로
단순 왕복으로 같은 모델을 즉시 재개하는 방법으로 취급하지 않습니다.
[v0.19.0 Sleep Mode](https://docs.vllm.ai/en/v0.19.0/features/sleep_mode/)를 참고하세요.
이 기능은 실험 전용 접근 환경에서 모델·GPU 조합에 대한 동작 확인이 필요합니다.

서버를 계속 재생성하면서 컴파일 cache만 재사용하는 절충안도 있습니다. vLLM의 Docker 문서는
지속 볼륨으로 컴파일 산출물을 재사용하는 방법을 설명합니다.
[컴파일 cache 유지](https://docs.vllm.ai/en/latest/deployment/docker/#persist-the-compile-cache-across-containers)를 참고하세요.
현재 코드는 매번 별도 `cache/`를 사용하므로 이 이점이 없습니다. 변경한다면 같은 이미지,
모델과 서버 설정으로 사전에 cache를 준비하고 첫 케이스의 cache 생성 비용이 비교에 섞이지
않도록 해야 합니다. 실제 시간 절감 폭은 서버 로그의 로딩·컴파일 구간으로 측정해야 합니다.

이 연구에는 먼저 서버를 유지한 상태에서 공통 warmup과 유휴/기준 상태 확인으로 충분한지
작은 비교 실험을 수행하는 방향을 권합니다. 가벼운 A 조건과 무거운 B 조건을 정해 A 단독,
A→B→A, B→A와 재시작 기준을 여러 seed·순서로 반복하고, 사전에 정한 허용 범위로
A의 TTFT, E2E, SLO 위반율과 시작 상태를 비교합니다. 신뢰구간과 실행 시간도 함께 비교해
순서 효과가 남으면 재생성이나 sleep/wake를 검토합니다. 유휴 시간 하나만으로 독립성을
보장하지 않으며, 프로세스 재시작도 온도·클럭과 호스트 상태까지 초기화하지는 않습니다.

SLO 임계값과 예측 시간 범위는 별도로 정의해야 합니다. CPU/메모리와 DCGM의 지속 수집은
외부 모니터링과 연결해야 하며, 현재 코드가 이들 지표를 모두 수집하거나 SLO 라벨을
자동 생성하는 것은 아닙니다. 예측 특징은 예측 시점 이전 자료로 구성하고 실행/시간 구간을
기준으로 평가 데이터를 나누어 결과 유출을 점검합니다.

단일 경로의 회귀 검사는 실제 Docker/GPU 없이 실행할 수 있습니다.

```bash
bash -n run_one_exp.sh
bash -n run_whole_exp.sh
bash -n run_existing_exp.sh
python3 -m unittest discover -s tests -v
```
