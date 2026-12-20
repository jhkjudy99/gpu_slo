#!/usr/bin/env bash
set -euo pipefail

ROOT="$(realpath "${1:?Run directory required}")"
START_CASE="${2:-38}"

source "$ROOT/control.env"
source "$ROOT/images.txt"

CASE_COUNT=$(wc -l < "$ROOT/cases.tsv")
HEALTH_URL="http://127.0.0.1:${SERVER_PORT}/health"

curl -fsS --max-time 5 "$HEALTH_URL"

# 기존 부하발생기 재사용
LOADGEN_CID="$(cat "$ROOT/loadgen_container_id.txt" 2>/dev/null || true)"

if [[ "$(docker inspect -f '{{.State.Running}}' "$LOADGEN_CID" 2>/dev/null || true)" != true ]]; then
    LOADGEN_CID=$(docker run -d \
        --name "$RUN_ID-existing-loadgen-$(date +%s)" \
        --network host \
        --env-file "$ROOT/client.env" \
        -v "$ROOT:/work" \
        --entrypoint python3 \
        "$loadgen_image_id" \
        -c 'import time; time.sleep(315360000)')

    echo "$LOADGEN_CID" > "$ROOT/loadgen_container_id.txt"
fi

# 부하발생기가 올바른 실험 경로를 사용하는지 확인
MOUNT=$(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/work"}}{{.Source}}{{end}}{{end}}' "$LOADGEN_CID")
[[ "$MOUNT" == "$ROOT" ]] || exit 1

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

    echo "[$(date '+%F %T')] [$((index+1))/$CASE_COUNT] $case_name"

    set +e
    docker exec "$LOADGEN_CID" \
        python3 /work/runtime/case_worker.py case \
        --root /work --index "$index" \
        2>&1 | tee "$CASE_DIR/client.log"
    rc=${PIPESTATUS[0]}
    set -e

    python3 "$ROOT/runtime/case_worker.py" summary --root "$ROOT"

    if [[ "$rc" == 130 ]]; then
        exit 130
    elif [[ "$rc" != 0 ]]; then
        echo "FAILED: $case_name / 다음 케이스 진행"
    fi

    sleep "$CASE_COOLDOWN_SECONDS"

done < <(tail -n +"$START_CASE" "$ROOT/cases.tsv")

echo "전체 실험 종료: $ROOT"
