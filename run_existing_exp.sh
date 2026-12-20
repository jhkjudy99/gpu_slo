#!/usr/bin/env bash
set -Eeuo pipefail
umask 077
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

ROOT="$(realpath "${1:?Run directory required}")"
START_CASE="${2:-38}"
LOADGEN_CID=""
CREATED_LOADGEN=0
CURRENT_INDEX=""
WORKER_PID=""
RUNTIME=""
KEEP_LOADGEN="${KEEP_LOADGEN:-1}"
DOCKER_BIN="${DOCKER_BIN:-docker}"

cleanup() {
    local rc=$?
    trap - EXIT INT TERM
    set +e
    if [[ -n "$CURRENT_INDEX" && -n "$LOADGEN_CID" ]]; then
        "$DOCKER_BIN" exec "$LOADGEN_CID" python3 "/work/$RUNTIME/case_worker.py" cancel \
            --root /work --index "$CURRENT_INDEX" >/dev/null 2>&1
    fi
    if [[ -n "$WORKER_PID" ]]; then wait "$WORKER_PID"; fi
    if [[ -n "$RUNTIME" ]]; then
        python3 "$ROOT/$RUNTIME/case_worker.py" summary --root "$ROOT"
    fi
    if [[ "$CREATED_LOADGEN" == 1 && "$KEEP_LOADGEN" == 0 ]]; then
        "$DOCKER_BIN" rm -f "$LOADGEN_CID" >/dev/null 2>&1
    fi
    echo "결과: $ROOT"
    exit "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

source "$ROOT/control.env"
source "$ROOT/images.txt"

CASE_COUNT=$(wc -l < "$ROOT/cases.tsv")
HEALTH_URL="http://127.0.0.1:${SERVER_PORT}/health"

curl -fsS --max-time 5 "$HEALTH_URL"

# 기존 부하발생기 재사용
LOADGEN_CID="$(cat "$ROOT/loadgen_container_id.txt" 2>/dev/null || true)"

if [[ "$("$DOCKER_BIN" inspect -f '{{.State.Running}}' "$LOADGEN_CID" 2>/dev/null || true)" != true ]]; then
    LOADGEN_CID=$("$DOCKER_BIN" run -d \
        --name "$RUN_ID-existing-loadgen-$(date +%s)" \
        --network host \
        --env-file "$ROOT/client.env" \
        -v "$ROOT:/work" \
        --entrypoint python3 \
        "$loadgen_image_id" \
        -c 'import time; time.sleep(315360000)')
    CREATED_LOADGEN=1

    echo "$LOADGEN_CID" > "$ROOT/loadgen_container_id.txt"
fi

# 부하발생기가 올바른 실험 경로를 사용하는지 확인
MOUNT=$("$DOCKER_BIN" inspect -f '{{range .Mounts}}{{if eq .Destination "/work"}}{{.Source}}{{end}}{{end}}' "$LOADGEN_CID")
[[ "$MOUNT" == "$ROOT" ]] || exit 1

# 원래 실행 소스는 보존하고, 재개한 구간에는 현재 checkout의 소스를 고정합니다.
RUNTIME="runtime/resume-$(date -u +%Y%m%dT%H%M%S)-$$"
mkdir -p "$ROOT/$RUNTIME"
cp "$HERE/case_worker.py" "$HERE/loadgen.py" "$ROOT/$RUNTIME/"
mkdir -p "$ROOT/_failed_attempts"

while IFS=$'\t' read -r index case_name; do
    CASE_DIR="$ROOT/$case_name"

    # 완료된 케이스 건너뛰기
    if [[ -f "$CASE_DIR/status.json" ]] &&
        python3 -c 'import json,sys; sys.exit(json.load(open(sys.argv[1]))["status"] != "ok")' \
        "$CASE_DIR/status.json"; then
        echo "SKIP: $case_name"
        continue
    fi

    # 서버 정상 상태 확인
    curl -fsS --max-time 5 "$HEALTH_URL"

    # 기존 실패 결과 보존
    if [[ -d "$CASE_DIR" ]]; then
        mv "$CASE_DIR" \
           "$ROOT/_failed_attempts/${case_name}-$(date +%s%N)"
    fi

    mkdir -p "$CASE_DIR"
    echo "existing_server" > "$CASE_DIR/execution_mode.txt"
    echo "$RUNTIME" > "$CASE_DIR/runtime_path.txt"

    echo "[$(date '+%F %T')] [$((index+1))/$CASE_COUNT] $case_name"

    CURRENT_INDEX="$index"
    set +e
    ("$DOCKER_BIN" exec "$LOADGEN_CID" \
        python3 "/work/$RUNTIME/case_worker.py" case \
        --root /work --index "$index" \
        2>&1 | tee "$CASE_DIR/client.log") &
    WORKER_PID=$!
    wait "$WORKER_PID"
    rc=$?
    set -e
    WORKER_PID=""
    CURRENT_INDEX=""

    python3 "$ROOT/$RUNTIME/case_worker.py" summary --root "$ROOT"

    if [[ "$rc" == 130 ]]; then
        exit 130
    elif [[ "$rc" != 0 ]]; then
        echo "FAILED: $case_name / 다음 케이스 진행"
    fi

    sleep "$CASE_COOLDOWN_SECONDS"

done < <(tail -n +"$START_CASE" "$ROOT/cases.tsv")

echo "전체 실험 종료: $ROOT"
