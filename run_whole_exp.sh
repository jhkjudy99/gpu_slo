#!/usr/bin/env bash
# 사용: bash run_experiments.sh [experiments.env]
# 부하발생기 컨테이너 하나를 재사용하고 모델 서버만 케이스마다 새로 생성합니다.
set -Eeuo pipefail
umask 077
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ENV_PATH="${1:-${ENV_FILE:-$HERE/.env}}"
ROOT=""
SERVER_CID=""
SERVER_RUN_PID=""
WATCHDOG_PID=""
LOADGEN_CID=""
CURRENT_INDEX=""
CASE_DIR=""
KEEP_LOADGEN="${KEEP_LOADGEN:-1}"
STOP_TIMEOUT_SECONDS="${STOP_TIMEOUT_SECONDS:-30}"
DOCKER_BIN="${DOCKER_BIN:-docker}"

# 이 스크립트가 만든 서버만 정리합니다. 다른 사용자의 컨테이너를 자동 종료하지 않습니다.
stop_case_server() {
  if [[ -n "$WATCHDOG_PID" ]]; then
    kill "$WATCHDOG_PID" 2>/dev/null || true
    wait "$WATCHDOG_PID" 2>/dev/null || true
    WATCHDOG_PID=""
  fi
  if [[ -n "$LOADGEN_CID" && -n "$CURRENT_INDEX" ]]; then
    "$DOCKER_BIN" exec "$LOADGEN_CID" python3 /work/runtime/case_worker.py cancel \
      --root /work --index "$CURRENT_INDEX" >/dev/null 2>&1 || true
  fi
  if [[ -n "$SERVER_CID" ]]; then
    "$DOCKER_BIN" stop --time "$STOP_TIMEOUT_SECONDS" "$SERVER_CID" >/dev/null 2>&1 || true
    # --rm 삭제 완료를 기다려 이전 모델 프로세스와 다음 모델이 겹치지 않게 합니다.
    for ((attempt=0; attempt<100; attempt++)); do
      if ! "$DOCKER_BIN" inspect "$SERVER_CID" >/dev/null 2>&1; then break; fi
      sleep 0.1
    done
    if [[ "$("$DOCKER_BIN" inspect --format '{{.State.Running}}' "$SERVER_CID" 2>/dev/null || true)" == true ]]; then
      echo "모델 서버 종료 확인 실패: $SERVER_CID. 다음 케이스를 시작하지 않습니다." >&2
      return 1
    fi
    "$DOCKER_BIN" info >/dev/null || { echo 'Docker 상태를 확인할 수 없어 정리를 확정하지 못했습니다.' >&2; return 1; }
  fi
  if [[ -n "$SERVER_RUN_PID" ]]; then
    wait "$SERVER_RUN_PID" 2>/dev/null || true
  fi
  SERVER_CID=""
  SERVER_RUN_PID=""
  CURRENT_INDEX=""
}

# 오류·Ctrl-C에도 모델 서버를 정리하고, 설정에 따라 부하발생기는 유지합니다.
cleanup() {
  local rc=$?
  trap - EXIT INT TERM
  set +e
  stop_case_server || echo '서버 정리 실패: 컨테이너 상태를 직접 확인하세요.' >&2
  if [[ -n "$LOADGEN_CID" ]]; then
    if [[ "$KEEP_LOADGEN" == 0 ]]; then
      "$DOCKER_BIN" rm -f "$LOADGEN_CID" >/dev/null 2>&1 || true
    else
      echo "부하발생기 유지: $LOADGEN_CID"
      echo "수동 종료: docker rm -f $LOADGEN_CID"
    fi
  fi
  if [[ -n "$ROOT" ]]; then
    python3 "$HERE/case_worker.py" summary --root "$ROOT" || true
    echo "결과: $ROOT"
  fi
  exit "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

command -v python3 >/dev/null || { echo '호스트에 Python 3.10+이 필요합니다.' >&2; exit 2; }
[[ -f "$HERE/loadgen.py" && -f "$HERE/case_worker.py" ]] || {
  echo '압축의 run_experiments.sh, case_worker.py, loadgen.py를 같은 폴더에 두세요.' >&2; exit 2;
}
# 외부 .env를 shell source로 실행하지 않습니다. literal parser가 설정값을 검증합니다.
ROOT="$(python3 "$HERE/case_worker.py" plan --env-file "$ENV_PATH" --bundle "$HERE" --here "$HERE")"
# 아래 파일은 검증한 값만 shlex.quote로 기록한 내부 제어 파일입니다.
source "$ROOT/control.env"
mapfile -d '' SERVER_EXTRA_ARGS < "$ROOT/server_args.bin" || true
CASE_COUNT="$(wc -l < "$ROOT/cases.tsv" | tr -d ' ')"
echo "[$(TZ=KST-9 date '+%Y-%m-%d %H:%M:%S KST')] 실험 수: $CASE_COUNT / 결과: $ROOT"

if [[ "$DRY_RUN" == 1 ]]; then
  echo 'DRY_RUN: Docker 실행·서버 접속 없이 plan.json과 cases.tsv만 생성했습니다.'
  echo '각 케이스: 새 서버 → 준비 확인 → 공통 warmup → 유휴 확인 → 측정 → 유휴 확인 → 서버 종료'
  exit 0
fi
command -v "$DOCKER_BIN" >/dev/null || { echo 'Docker CLI가 필요합니다.' >&2; exit 2; }
"$DOCKER_BIN" info >/dev/null
if [[ -n "$EXISTING_SERVER_CONTAINER" ]] && \
   [[ "$("$DOCKER_BIN" inspect --format '{{.State.Running}}' "$EXISTING_SERVER_CONTAINER" 2>/dev/null || true)" == true ]]; then
  echo "기존 서버 $EXISTING_SERVER_CONTAINER 가 실행 중입니다." >&2
  echo 'GPU/포트 충돌을 피하도록 기존 서버를 직접 중지한 뒤 실행하세요. 자동으로 종료하지 않습니다.' >&2
  exit 2
fi

# 모든 케이스에서 같은 이미지 ID를 사용합니다. 실행 도중 tag가 바뀌어도 영향을 받지 않습니다.
for image in "$SERVER_IMAGE" "$LOADGEN_IMAGE"; do
  "$DOCKER_BIN" image inspect "$image" >/dev/null 2>&1 || "$DOCKER_BIN" pull "$image"
done
SERVER_IMAGE_ID="$("$DOCKER_BIN" image inspect --format '{{.Id}}' "$SERVER_IMAGE")"
LOADGEN_IMAGE_ID="$("$DOCKER_BIN" image inspect --format '{{.Id}}' "$LOADGEN_IMAGE")"
printf 'server_image_id=%s\nloadgen_image_id=%s\n' "$SERVER_IMAGE_ID" "$LOADGEN_IMAGE_ID" > "$ROOT/images.txt"

# 부하발생기 컨테이너는 딱 한 번 시작하며 GPU나 Docker socket을 전달하지 않습니다.
LOADGEN_CID="$("$DOCKER_BIN" run -d --name "$RUN_ID-loadgen" --network host \
  --env-file "$ROOT/client.env" -v "$ROOT:/work" --entrypoint python3 \
  "$LOADGEN_IMAGE_ID" -c 'import time; time.sleep(315360000)')"
printf '%s\n' "$LOADGEN_CID" > "$ROOT/loadgen_container_id.txt"
"$DOCKER_BIN" exec "$LOADGEN_CID" python3 -c 'import aiohttp; print("aiohttp", aiohttp.__version__)'

if [[ "$GPU_DEVICES" == all ]]; then
  GPU_REQUEST=all
else
  GPU_REQUEST="\"device=$GPU_DEVICES\""
fi
FAILURES=0
while IFS=$'\t' read -r index case_name; do
  CURRENT_INDEX="$index"
  CASE_DIR="$ROOT/$case_name"
  mkdir -p "$CASE_DIR/cache"
  echo "[$(TZ=KST-9 date '+%Y-%m-%d %H:%M:%S KST')] [$((index+1))/$CASE_COUNT] $case_name: 새 모델 서버 기동"
  # 서버별 cache 디렉터리도 분리합니다. 모델 파일은 read-only로 공유합니다.
  SERVER_ARGS=(run --rm --name "$RUN_ID-model-$index" --cidfile "$CASE_DIR/server.cid"
    --network host --gpus "$GPU_REQUEST" --ipc host --env-file "$ROOT/server.env"
    -v "$MODEL_DIR:/models/model:ro" -v "$CASE_DIR/cache:/cache"
    --entrypoint vllm "$SERVER_IMAGE_ID" serve /models/model
    --served-model-name "$MODEL" --host 0.0.0.0 --port "$SERVER_PORT"
    --tensor-parallel-size "$TENSOR_PARALLEL_SIZE" --pipeline-parallel-size "$PIPELINE_PARALLEL_SIZE"
    --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" --max-model-len "$SERVER_MAX_MODEL_LEN"
    --no-enable-prefix-caching)
  SERVER_ARGS+=("${SERVER_EXTRA_ARGS[@]}")
  printf '%q ' "$DOCKER_BIN" "${SERVER_ARGS[@]}" > "$CASE_DIR/server_command.txt"
  printf '\n' >> "$CASE_DIR/server_command.txt"
  # foreground run의 stdout/stderr를 즉시 파일에 연결해 --rm 이후에도 서버 로그를 보존합니다.
  "$DOCKER_BIN" "${SERVER_ARGS[@]}" > "$CASE_DIR/server.log" 2>&1 &
  SERVER_RUN_PID=$!
  found=0
  for ((attempt=0; attempt<300; attempt++)); do
    if [[ -s "$CASE_DIR/server.cid" ]]; then
      SERVER_CID="$(cat "$CASE_DIR/server.cid")"
      found=1
      break
    fi
    if ! kill -0 "$SERVER_RUN_PID" 2>/dev/null; then break; fi
    sleep 0.1
  done
  rc=0
  if [[ "$found" != 1 ]]; then
    echo '서버 컨테이너 생성 실패. server.log를 확인하세요.' >&2
    rc=1
    python3 - "$CASE_DIR/status.json" "$case_name" <<'PY'
import json, sys
from pathlib import Path
Path(sys.argv[1]).write_text(json.dumps(dict(case=sys.argv[2], status='failed', error='docker server creation failed')))
PY
  else
    if command -v nvidia-smi >/dev/null; then
      nvidia-smi --query-gpu=index,uuid,temperature.gpu,clocks.sm,memory.used,power.draw \
        --format=csv > "$CASE_DIR/gpu_before.csv" 2>&1 || true
    fi
    # 모델 프로세스가 조기 종료되면 readiness timeout 전체를 기다리지 않고 worker를 취소합니다.
    (
      while kill -0 "$SERVER_RUN_PID" 2>/dev/null; do sleep 1; done
      for ((probe=0; probe<30; probe++)); do
        [[ -f "$CASE_DIR/worker.pid" ]] && break
        sleep 0.1
      done
      "$DOCKER_BIN" exec "$LOADGEN_CID" python3 /work/runtime/case_worker.py cancel \
        --root /work --index "$index" >/dev/null 2>&1 || true
    ) &
    WATCHDOG_PID=$!
    # Python worker가 readiness/warmup/idle/측정 구간을 구분합니다.
    set +e
    "$DOCKER_BIN" exec "$LOADGEN_CID" python3 /work/runtime/case_worker.py case \
      --root /work --index "$index" 2>&1 | tee "$CASE_DIR/client.log"
    rc=${PIPESTATUS[0]}
    set -e
    if ! kill -0 "$SERVER_RUN_PID" 2>/dev/null; then
      rc=1
      python3 - "$CASE_DIR/status.json" "$case_name" <<'PY_STATUS'
import json, sys
from pathlib import Path
p=Path(sys.argv[1])
s=json.loads(p.read_text()) if p.exists() else dict(case=sys.argv[2])
s.update(status='failed', error='model server exited unexpectedly; see server.log')
p.write_text(json.dumps(s))
PY_STATUS
    fi
    if command -v nvidia-smi >/dev/null; then
      nvidia-smi --query-gpu=index,uuid,temperature.gpu,clocks.sm,memory.used,power.draw \
        --format=csv > "$CASE_DIR/gpu_after.csv" 2>&1 || true
    fi
  fi
  # raw Prometheus 및 worker가 기록한 UTC 측정 경계로 모니터링 결과를 연결할 수 있습니다.
  if ! stop_case_server; then exit 2; fi
  python3 "$HERE/case_worker.py" summary --root "$ROOT"
  if [[ "$rc" != 0 ]]; then
    FAILURES=$((FAILURES+1))
    echo "케이스 실패: $case_name (exit=$rc)" >&2
    if [[ "$rc" == 130 || "$CONTINUE_ON_ERROR" == 0 ]]; then exit "$rc"; fi
  fi
  if [[ "$CASE_COOLDOWN_SECONDS" != 0 ]]; then sleep "$CASE_COOLDOWN_SECONDS"; fi
done < "$ROOT/cases.tsv"
[[ "$FAILURES" == 0 ]]
