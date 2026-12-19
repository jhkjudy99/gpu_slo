#!/usr/bin/env bash
# 기존 모델 서버에 선택한 한 조건만 전송합니다.
# 사용: bash run_one_exp.sh [설정파일] [INPUT_CLASS OUTPUT_CLASS RATE_LEVEL BURST_LEVEL]
set -Eeuo pipefail
umask 077
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
  echo '사용: bash run_one_exp.sh [설정파일] [INPUT_CLASS OUTPUT_CLASS RATE_LEVEL BURST_LEVEL]'
  echo '예: bash run_one_exp.sh .env L S HIGH BURSTY'
  echo '선택값을 생략하면 환경변수/설정파일을 사용합니다. ALL과 복수 선택은 허용하지 않습니다.'
  echo 'RUN_MODE=single, REPEATS=1을 적용합니다. 기존 모델 서버는 시작·종료하지 않습니다.'
  exit 0
fi
if [[ $# != 0 && $# != 1 && $# != 5 ]]; then
  echo '설정파일만 지정하거나, 설정파일 뒤에 네 선택값을 모두 지정하세요. --help 참고.' >&2
  exit 2
fi
ENV_PATH="${1:-${ENV_FILE:-$HERE/.env}}"
if [[ $# == 5 ]]; then
  export INPUT_CLASS="$2" OUTPUT_CLASS="$3" RATE_LEVEL="$4" BURST_LEVEL="$5"
fi
ROOT=""
LOADGEN_CID=""
CURRENT_INDEX=""
KEEP_LOADGEN="${KEEP_LOADGEN:-1}"
DOCKER_BIN="${DOCKER_BIN:-docker}"

cleanup() {
  local rc=$?
  trap - EXIT INT TERM
  set +e
  if [[ -n "$LOADGEN_CID" ]]; then
    if [[ -n "$CURRENT_INDEX" ]]; then
      "$DOCKER_BIN" exec "$LOADGEN_CID" python3 /work/runtime/case_worker.py cancel \
        --root /work --index "$CURRENT_INDEX" >/dev/null 2>&1 || true
    fi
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
# 설정 파일은 literal parser로 읽습니다. 단일 조건 검증은 계획 파일 생성 전에 수행합니다.
ROOT="$(python3 "$HERE/case_worker.py" plan --single-case \
  --env-file "$ENV_PATH" --bundle "$HERE" --here "$HERE")"
source "$ROOT/control.env"
CASE_COUNT="$(wc -l < "$ROOT/cases.tsv" | tr -d ' ')"
[[ "$CASE_COUNT" == 1 ]] || { echo '정확히 한 케이스가 필요합니다.' >&2; exit 2; }
IFS=$'\t' read -r CURRENT_INDEX case_name < "$ROOT/cases.tsv"
echo "[$(TZ=KST-9 date '+%Y-%m-%d %H:%M:%S KST')] 실험 수: 1 / 조건: $case_name / 결과: $ROOT"

if [[ "$DRY_RUN" == 1 ]]; then
  echo 'DRY_RUN: Docker 실행·서버 접속 없이 단일 조건 계획을 생성했습니다.'
  exit 0
fi
command -v "$DOCKER_BIN" >/dev/null || { echo 'Docker CLI가 필요합니다.' >&2; exit 2; }
"$DOCKER_BIN" info >/dev/null
# 모델 서버는 외부에서 실행합니다. 부하발생기에 필요한 이미지만 확인합니다.
"$DOCKER_BIN" image inspect "$LOADGEN_IMAGE" >/dev/null 2>&1 || "$DOCKER_BIN" pull "$LOADGEN_IMAGE"
LOADGEN_IMAGE_ID="$("$DOCKER_BIN" image inspect --format '{{.Id}}' "$LOADGEN_IMAGE")"
printf 'loadgen_image_id=%s\n' "$LOADGEN_IMAGE_ID" > "$ROOT/images.txt"
LOADGEN_CID="$("$DOCKER_BIN" run -d --name "$RUN_ID-loadgen" --network host \
  --env-file "$ROOT/client.env" -v "$ROOT:/work" --entrypoint python3 \
  "$LOADGEN_IMAGE_ID" -c 'import time; time.sleep(315360000)')"
printf '%s\n' "$LOADGEN_CID" > "$ROOT/loadgen_container_id.txt"
"$DOCKER_BIN" exec "$LOADGEN_CID" python3 -c 'import aiohttp; print("aiohttp", aiohttp.__version__)'

CASE_DIR="$ROOT/$case_name"
mkdir -p "$CASE_DIR"
echo "[$(TZ=KST-9 date '+%Y-%m-%d %H:%M:%S KST')] [1/1] $case_name: 기존 모델 서버 사용"
set +e
"$DOCKER_BIN" exec "$LOADGEN_CID" python3 /work/runtime/case_worker.py case \
  --root /work --index "$CURRENT_INDEX" 2>&1 | tee "$CASE_DIR/client.log"
pipeline_status=("${PIPESTATUS[@]}")
set -e
rc="${pipeline_status[0]}"
if [[ "$rc" == 0 && "${pipeline_status[1]}" != 0 ]]; then rc="${pipeline_status[1]}"; fi
if [[ "$rc" != 0 ]]; then
  echo "케이스 실패: $case_name (exit=$rc)" >&2
fi
exit "$rc"
