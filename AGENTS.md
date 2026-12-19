# 논문 실험 프로젝트 작업 지침

이 지침은 이 디렉터리와 하위 디렉터리에 적용합니다. 구현과 실행 절차는 루트 `README.md`를 함께 확인합니다.

## 연구 목적

- 연구 질문은 GPU에서 실행하는 LLM의 실제 서비스 워크로드로 인한 SLO 위반을 CPU, 메모리, vLLM, DCGM 등의 서버 지표로 미리 예측할 수 있는지입니다.
- 입력/출력 길이와 요청 도착 패턴을 조절해 워크로드를 생성합니다. 기본 matrix는 입력 길이 3수준 × 출력 길이 3수준 × 평균 RPS 3수준 × 도착 간격 CV 3수준의 81조건입니다.
- `BURST_LEVEL`은 Gamma 도착 간격의 CV를 선택합니다. 기본 `SMOOTH=0.5`, `POISSON=1`, `BURSTY=2`이며 shape는 `1 / CV²`입니다. 평균 요청 빈도는 RPS로 조절합니다.
- 생성한 조건을 실제 서비스의 특성을 모사하는 합성 워크로드로 기술합니다. 실제 트래픽과의 일치 여부는 관측 자료로 검증합니다.
- SLO 지표와 임계값, 예측 시점과 시간 범위는 연구자가 정한 정의를 사용합니다. 코드의 `status=ok`는 SLO 만족을 뜻하지 않으며 HTTP 실패와 지연 임계값 초과도 구분합니다.

## 실험 설계와 데이터 해석

- 케이스 간 잔여 요청, KV/prefix cache, 메모리 상태가 다음 조건에 미치는 영향을 통제합니다. 현재 전체 실행기는 케이스마다 서버를 재생성해 프로세스 상태를 격리합니다.
- 서버 재생성은 현재 구현의 격리 방법입니다. 재사용과 초기화 방식도 연구 목적에 맞춰 검토할 수 있습니다. 실행 시간과 순서 효과를 비교 검증하고, 격리 방식이 다른 결과는 식별할 수 있게 기록합니다.
- 공통 warmup, seed, 요청 생성 규칙, 이미지와 서버 옵션, 모니터링 주기를 기록해 비교 가능한 기준을 유지합니다. 재시작해도 GPU 온도와 클럭, 호스트 page cache, 공유 GPU 부하는 초기화되지 않습니다.
- 순서 효과 검증에는 케이스 순서 무작위화와 seed 반복을 활용합니다. warmup, 측정, 후처리 구간을 구분하며 측정 시작 직전의 기준 상태를 확인합니다.
- 예측용 특징은 예측 시점까지 관측 가능한 자료로 구성합니다. 결과 지연이나 미래 지표가 입력 특징에 섞이지 않도록 하고, 겹치는 시간 구간과 같은 실행의 요청이 학습/평가에 섞이는 영향을 검토합니다.
- CPU, 메모리, vLLM, DCGM 자료의 타임스탬프와 수집 간격을 맞춥니다. 1초 표본이 짧은 피크를 놓칠 수 있으며 결측은 0으로 간주하지 않습니다.
- SLO 위반과 timeout·실패 기록도 분석에 필요한 결과입니다. 실패 케이스의 원본 기록을 보존하고, 성공 요청만으로 계산한 지연 통계의 한계를 명시합니다.

## 실행 환경과 파일별 역할

- Linux, Bash 4.4 이상, 호스트 Python 3.10 이상을 사용합니다. 컨테이너 실행에는 Docker가, 새 GPU 모델 서버 실행에는 NVIDIA Container Toolkit과 모델에 맞는 GPU가 필요합니다.
- 호스트에는 vLLM과 aiohttp가 필요하지 않습니다. 부하발생기 이미지에는 Python과 aiohttp가 있어야 합니다. 기본 이미지는 `vllm/vllm-openai:v0.19.0`입니다.
- `run_whole_exp.sh`는 전체/부분 matrix를 실행하며 모델 서버를 케이스마다 새로 생성합니다.
- `run_one_exp.sh`는 이미 실행 중인 모델 서버에 한 조건을 전송합니다. `RUN_MODE=single`, `REPEATS=1`을 적용하며 네 축의 ALL이나 복수 선택을 거부합니다. 모델 서버를 생성하거나 종료하지 않습니다.
- `case_worker.py`는 계획 생성, readiness, 공통 warmup, 유휴 확인, 측정, 모니터링, 취소와 결과 집계를 담당합니다.
- `loadgen.py`는 설정 파싱, 조건과 요청 생성, 비동기 HTTP/SSE 처리와 결과 집계를 담당합니다. 루트 실행 경로는 `vllm bench` CLI를 호출하지 않습니다.
- `loadgen_python/`은 별도 구현입니다. 하위 README의 명령과 의존성을 적용하기 전에 실제 대상 파일명을 확인합니다.
- 설정 파일은 명시적으로 지정할 수 있습니다. 루트의 `.env`는 기본 경로이며 Git에서 제외됩니다. 모델 경로, GPU 선택, 병렬화와 서버 옵션은 대상 환경에 맞게 설정합니다.

## 구현 시 유지할 동작

- shell 환경변수는 설정 파일보다 우선합니다. `run_one_exp.sh`의 네 위치 인자는 선택값 환경변수보다 우선하고, single 모드와 반복 1회는 실행기가 고정합니다.
- 외부 설정은 literal parser로 읽습니다. `source`, `eval`, 변수 치환이나 명령 치환으로 실행하지 않습니다. 검증 후 생성한 내부 `control.env`와 구분합니다. `SERVER_ARGS_JSON`은 JSON 배열로 파싱하고 인자를 배열로 전달합니다.
- 전체 실행에서는 부하발생기 컨테이너 하나를 재사용하고 매 케이스의 서버 종료·제거를 확인한 뒤 다음 케이스를 시작합니다.
- 자동 정리는 실행기가 만든 자원에만 적용합니다. 기존 모델 서버, Grafana, Prometheus, DCGM을 자동 종료하거나 재시작하지 않습니다. 같은 서버/GPU를 대상으로 여러 배치를 동시에 실행하지 않습니다.
- 전체 실행에서는 이미지 ID를 시작 시 고정하고 모델 파일을 읽기 전용으로 공유합니다. 컴파일 cache는 케이스별로 분리하며 prefix caching은 `--no-enable-prefix-caching`으로 끕니다.
- 단일 실행은 부하발생기 이미지 ID만 확정합니다. 계획 파일의 서버 설정은 사용자가 제공한 값이며 기존 서버에 실제 적용된 값을 보장하지 않습니다. 기존 서버의 버전·옵션·cache 정책을 별도로 기록합니다.
- 단일 실행의 유휴 확인과 warmup은 프로세스 상태 전체의 초기화를 보장하지 않습니다. 실행 모드는 `plan.json`의 `execution_mode`로 구분합니다.
- readiness와 모델/tokenizer 검증, 모든 엔진의 연속 유휴 확인, 공통 warmup, 완료 counter 반영 확인, settle과 재확인, 측정 전후 snapshot 순서를 유지합니다.
- 완료 counter는 해당 실행 시작 시 기준값에 warmup·측정 완료 수를 더해 검증합니다. 재사용 서버의 과거 완료 수가 이번 실행의 완료 확인을 대신하지 않도록 합니다.
- 공통 warmup은 측정 조건과 독립적입니다. 기본은 입력 128/512/4096 × 출력 32/256/1024의 9조합에 각 4개씩 총 36요청입니다. token ID, 출력 길이, 예정 시각과 tokenizer/workload hash 검증을 유지합니다.
- warmup과 케이스 간 대기는 `WARMUP_*`, `CASE_COOLDOWN_SECONDS`를 사용합니다. 루트 실행기는 `NUM_WARMUPS`, 기존 `COOLDOWN_SECONDS`를 사용하지 않습니다. 단일 실행은 마지막 케이스 뒤 대기를 생략합니다.
- 전체 실행은 오류 시 기본 중단하며 `CONTINUE_ON_ERROR=1`이면 서버 정리 후 다음 케이스로 넘어갑니다. 단일 실행은 worker 종료코드를 반환합니다. Ctrl-C의 worker 정리와 `KEEP_LOADGEN` 동작을 유지합니다.

## 측정과 결과

- 결과는 `RESULT_DIR/RUN_ID/`에 저장하고 기존 RUN_ID를 덮어쓰지 않습니다. 서버 재생성 경로에서는 제거 뒤에도 서버 로그를 보존합니다.
- 입력 준비와 warmup은 본 측정 UTC 구간에서 제외합니다. 측정 응답 완료와 서버 유휴 확인 완료 시각을 구분합니다.
- 외부 시계열 조회에는 `benchmark.json`의 `measurement_started_at_utc`부터 `measurement_finished_at_utc`까지를 사용합니다. Prometheus 누적 counter와 histogram은 구간 차분을 사용해 이전 요청과 warmup을 제외합니다.
- TTFT는 클라이언트의 첫 텍스트 수신까지의 시간, TPOT는 추정값, `inter_chunk`는 SSE chunk 간격입니다. `inter_chunk`를 정확한 토큰별 ITL로 해석하지 않습니다.
- `plan.json`, `cases.tsv`, `common_warmup.json`, `summary.csv`와 요청별 기록, 상태, metrics의 연계를 유지합니다. 측정 의미와 결과 필드가 바뀌면 README도 갱신합니다.
- `.env`, `client.env`, `server.env`의 인증키를 커밋하거나 공유 문서와 로그에 노출하지 않습니다. 결과와 cache도 소스 변경에 포함하지 않습니다.

## 검증

변경 범위에 맞춰 다음 검사를 실행합니다. 실행한 검사와 검증하지 못한 범위를 작업 결과에 명시합니다.

```bash
bash -n run_whole_exp.sh
bash -n run_one_exp.sh
python3 -m unittest discover -s tests -v
```

계획 생성은 준비된 설정 파일로 확인합니다.

```bash
DRY_RUN=1 bash run_whole_exp.sh /path/to/experiment.env
DRY_RUN=1 bash run_one_exp.sh /path/to/experiment.env L S HIGH BURSTY
```

- 기본 전체 선택과 반복 1회에서는 81조건, 단일 실행에서는 정확히 1조건을 확인합니다. dry run은 Docker 실행과 서버 접속 없이 로컬 결과 파일을 생성합니다.
- warmup, metrics, HTTP 상태 전환과 정리 로직을 변경하면 관련 동작을 모의 서버나 명령 대역으로 검증합니다.
- 실제 GPU/NVIDIA runtime에서의 end-to-end 성능과 격리 효과는 별도 검증 대상입니다. dry run과 모의 검증 결과를 실제 GPU 실험 성공으로 보고하지 않습니다.
