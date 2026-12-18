# 서버를 케이스별로 재생성하는 81조건 실험 실행기

Linux + Bash 4.4 이상, 호스트 Python 3.10 이상, Docker/NVIDIA Container Toolkit이 필요합니다.
호스트에 vLLM 또는 aiohttp를 설치할 필요는 없습니다. 부하발생기 이미지 안에 Python과 aiohttp가
있어야 하며 기본값은 기존에 사용하던 `vllm/vllm-openai:v0.19.0`입니다.

## 사용

압축의 네 파일을 같은 디렉터리에 둡니다.

- `run_whole_exp.sh`: Docker 생명주기 제어. .env 에 있는 모든 실험 진행
- `.env`: 사용자가 수정하는 설정. 기본 81조건 전체.
- `case_worker.py`: 고정 warmup·준비/유휴 확인·측정·모니터링.
- `loadgen.py`: 비동기 HTTP 요청과 결과 집계. bench CLI를 호출하지 않음.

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

## 컨테이너 동작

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
실행 시작 시 소스를 `runs/<RUN_ID>/runtime/`에 복사하므로, 업데이트한 로그는 다음 실행부터 적용됩니다.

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
- `images.txt`: 확정한 이미지 ID.
- `loadgen_container_id.txt`: 재사용한 부하발생기 ID.
- `summary.csv`: 모든 수행 케이스의 결과.
- `client.env`, `server.env`: 인증키를 포함할 수 있는 전달 파일. 공유하지 마세요.

케이스별:
- `server.log`, `server_command.txt`, `server.cid`: 서버 로그·옵션·ID.
- `client.log`: KST 시각, 단계별 경과 시간, 본 측정 요청 진행률.
- `status.json`: 진행 상태, 단계별 UTC 시각, 케이스 경과 시간.
- `warmup_requests.jsonl`, `warmup_summary.json`: 준비 요청과 검증 결과/hash.
- `idle_checks.jsonl`: 단계별 running/waiting 관측값.
- `requests.jsonl`, `benchmark.json`: 본 측정의 요청별 기록과 요약.
- `metrics_all.jsonl`: warmup부터 후처리까지의 raw /metrics 표본.
- `metrics_measurement.jsonl`: 본 측정 UTC 구간에 들어가는 표본만 추출.
- `metrics_before.prom`, `metrics_after.prom`: warmup을 제외한 누적 counter 차분용 snapshot.
- `gpu_before.csv`, `gpu_after.csv`: 호스트 nvidia-smi가 있을 때 시작/끝 보조 snapshot.
- `cache/`: 해당 서버의 컴파일 관련 cache. 케이스마다 별도 보관.

GPU 시계열은 기존 DCGM/Prometheus에서 benchmark.json의
`measurement_started_at_utc`~`measurement_finished_at_utc`로 조회하세요.
1초 표본에는 그보다 짧은 피크가 누락될 수 있으며 짧은 측정이면 metrics_measurement가 비어 있을 수 있습니다.
Prometheus histogram/누적 counter의 전체 프로세스 값에는 warmup이 포함되므로 구간 차분을 사용하세요.
TTFT는 client 첫 텍스트 수신까지, TPOT는 추정값, inter_chunk는 SSE chunk 간격이며 정확한 토큰별 ITL과 다릅니다.

오류 시 기본 중단합니다. `CONTINUE_ON_ERROR=1`이면 실패한 서버를 정리한 후 다음 케이스를 수행합니다.
Ctrl-C에서는 현재 worker와 모델 서버를 정리하고 중단합니다. 남은 부하발생기는 화면의 rm 명령으로 종료합니다.

## 검증 범위

이 패키지는 Bash 문법, 설정/81조합, 공통 warmup hash, Prometheus parser와
HTTP 모의 서버를 이용한 상태 전환·실패 처리를 검증했습니다. Docker 명령 대역을 이용해
부하발생기 1회 생성, 서버별 생성/제거, 실패 후 정리·재시작 동작도 검증했습니다.
실제 GPU 모델·NVIDIA runtime을 통한 end-to-end 실행은 검증 환경이 없어 수행하지 못했습니다.
