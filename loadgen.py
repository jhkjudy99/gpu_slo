#!/usr/bin/env python3
'''
Python 비동기 HTTP로 81개 조건의 부하를 발생시키는 단일 파일입니다.

필요한 패키지: python -m pip install aiohttp
실행: python loadgen.py 또는 ENV_FILE=loadgen_ko.env python loadgen.py
기존 입력/출력 길이, RPS, CV, single/matrix 환경변수를 사용합니다.
호스트에 vLLM, torch, transformers를 설치할 필요가 없습니다.
서버의 /tokenize에서 유효한 토큰 ID를 받아 /v1/completions에 직접 전달합니다.
따라서 해당 두 API가 부하발생기에서 접근 가능해야 합니다.

추가 환경변수:
    HTTP_TIMEOUT_SECONDS=600: 개별 HTTP 요청의 전체 제한 시간(초).
    DISABLE_PREFIX_CACHE=1: 요청마다 고유 cache_salt를 보내 prefix 재사용을 방지.
    MODEL=auto: 서버에 모델이 하나일 때 API 모델 ID를 자동 선택.
기존 VLLM_BIN, FIXED_LENGTH_RATIO, TOKENIZER는 HTTP 모드에서 사용하지 않습니다.
NUM_WARMUPS=0이면 생성 warmup 요청은 실제로 0개입니다.

클라이언트에서 측정한 TTFT는 첫 비어 있지 않은 텍스트 수신까지의 시간입니다.
SSE chunk가 여러 토큰을 포함할 수 있으므로 chunk 간격을 정확한 ITL로 부르지 않습니다.
TPOT는 텍스트 chunk 시각과 실제 출력 토큰 수로 계산한 추정값입니다.
서버의 실제 요청 도착 시각과 토큰 생성 시각은 서버 로그/계측으로 확인하세요.
'''
from __future__ import annotations

import csv
import itertools
import json
import math
import os
from pathlib import Path
import random
import re
import shlex
import asyncio
import hashlib
import importlib.metadata
import statistics
import uuid
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from urllib.parse import urlsplit
from typing import Any, AsyncIterator, Callable

SIZES = ("S", "M", "L")
RATES = ("LOW", "MEDIUM", "HIGH")
BURSTS = ("SMOOTH", "POISSON", "BURSTY")


def log_timestamp() -> str:
    """Console timestamp in KST; persisted measurement timestamps remain UTC."""
    return datetime.now(timezone(timedelta(hours=9))).isoformat(timespec="seconds")


def load_dotenv(path: Path, required: bool = False) -> None:
    '''
    .env의 KEY=value 설정을 읽어 현재 프로세스 환경변수에 등록합니다.

    인자:
        path: 읽을 설정 파일 경로입니다.
        required: True이면 파일이 없을 때 오류를 냅니다.

    기존 shell 환경변수가 .env보다 우선합니다. 같은 키가 중복되면 먼저 등록된 값이 남습니다.
    빈 줄과 # 주석을 건너뛰며 export 접두사와 따옴표를 지원합니다.
    $VARIABLE 치환이나 $(command) 실행은 하지 않습니다.
    반환값은 없으며 잘못된 문법은 ValueError로 알립니다.
    '''
    if not path.exists():
        if required:
            raise ValueError(f"ENV_FILE does not exist: {path}")
        return
    for number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        key, sep, value = line.partition("=")
        key = key.strip()
        if not sep or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            raise ValueError(f"{path}:{number}: expected KEY=value")
        parts = shlex.split(value.strip(), comments=True)
        if len(parts) > 1:
            raise ValueError(f"{path}:{number}: quote values containing spaces")
        os.environ.setdefault(key, parts[0] if parts else "")


def number(name: str, default: float, *, allow_zero: bool = False) -> float:
    '''
    환경변수를 유한한 실수로 읽고 허용 범위를 검사합니다.

    name은 변수명, default는 미설정 시 기본값입니다.
    allow_zero=False이면 양수만, True이면 0도 허용합니다.
    RPS, CV, 대기 시간 등 실수 설정에 사용하며 NaN과 무한대는 거부합니다.
    검증한 float를 반환하고 변환 실패나 범위 위반은 ValueError로 알립니다.
    '''
    value = float(os.getenv(name, str(default)))
    if not math.isfinite(value) or (value < 0 if allow_zero else value <= 0):
        raise ValueError(f"{name} must be finite and {'>= 0' if allow_zero else '> 0'}")
    return value


def integer(name: str, default: int, *, allow_zero: bool = False) -> int:
    '''
    환경변수를 정수로 읽고 최솟값을 검사합니다.

    name이 없으면 default를 사용합니다.
    allow_zero=False이면 1 이상, True이면 0 이상이어야 합니다.
    토큰 수, 요청 수, 반복 횟수, seed 등의 설정에 사용합니다.
    문자열 1000.0처럼 int로 직접 변환할 수 없는 값은 오류입니다.
    '''
    value = int(os.getenv(name, str(default)))
    if value < (0 if allow_zero else 1):
        raise ValueError(f"{name} is out of range")
    return value


def boolean(name: str, default: bool = False) -> bool:
    '''
    환경변수를 참 또는 거짓으로 해석합니다.

    1/true/yes는 True, 0/false/no는 False이며 대소문자는 구분하지 않습니다.
    미설정이면 default를 사용하고 그 밖의 표기는 ValueError로 거부합니다.
    DRY_RUN, SHUFFLE_CASES 등 켜기/끄기 설정에 사용합니다.
    '''
    value = os.getenv(name, str(int(default))).strip().lower()
    if value not in ("0", "1", "false", "true", "no", "yes"):
        raise ValueError(f"{name} must be 0/1, false/true or no/yes")
    return value in ("1", "true", "yes")


def selection(name: str, options: tuple[str, ...], mode: str, single: str) -> list[str]:
    '''
    하나의 실험 축에서 실행할 수준 목록을 선택합니다.

    name: INPUT_CLASS 같은 환경변수 이름입니다.
    options: S/M/L처럼 허용할 수준과 기본 순서입니다.
    mode: single 또는 matrix입니다.
    single: single 모드에서 미설정일 때 선택할 기본 수준입니다.

    matrix의 미설정 값과 ALL은 전체 수준을 선택합니다.
    S,L 같은 쉼표 목록도 지원하며 single에서는 정확히 하나만 허용합니다.
    선택된 문자열 리스트를 반환하고 중복·알 수 없는 수준은 거부합니다.
    '''
    value = os.getenv(name, "ALL" if mode == "matrix" else single).upper().strip()
    chosen = list(options) if value == "ALL" else [x.strip() for x in value.split(",")]
    if not chosen or len(set(chosen)) != len(chosen) or any(x not in options for x in chosen):
        raise ValueError(f"{name}: choose from {options}, or ALL in matrix mode")
    if mode == "single" and len(chosen) != 1:
        raise ValueError(f"{name}: single mode requires exactly one value")
    return chosen


@dataclass(frozen=True)
class Case:
    '''
    실험 조건 하나를 저장하는 변경 불가능한 자료구조입니다.

    입력/출력 등급과 토큰 수, 도착률 수준과 실제 목표 RPS,
    버스트성 수준과 목표 IAT CV, 반복 번호, seed를 보관합니다.
    reference_rps는 정규화 기준 용량이며 fixed 모드에서는 None입니다.
    alpha는 도착 간격 생성에 사용할 Gamma shape, name은 결과 폴더에 사용할 조건명입니다.
    '''
    input_class: str
    output_class: str
    rate_level: str
    burst_level: str
    input_tokens: int
    output_tokens: int
    rps: float
    cv: float
    seed: int
    repeat: int
    reference_rps: float | None

    @property
    def alpha(self) -> float:
        '''
        목표 도착 간격 CV를 Gamma 분포의 shape로 변환합니다.

        계산식은 alpha = 1 / CV²입니다.
        CV가 0.5/1/2이면 각각 4/1/0.25를 반환합니다.
        이 shape와 scale=1/(RPS×shape)로 Gamma 도착 간격을 직접 생성합니다.
        '''
        return 1.0 / self.cv**2

    @property
    def name(self) -> str:
        '''
        결과 저장과 로그에 사용할 조건 이름을 만듭니다.

        예: LS-HIGH-BURSTY-rep01-seed42.
        입력/출력 등급, 도착률, 버스트 수준, 반복 번호와 seed를 포함합니다.
        rep는 1부터 시작하며 두 자리로 표시합니다.
        '''
        return (f"{self.input_class}{self.output_class}-{self.rate_level}-"
                f"{self.burst_level}-rep{self.repeat:02d}-seed{self.seed}")


@dataclass
class Config:
    '''
    한 번의 프로그램 실행에 적용할 전체 설정을 보관합니다.

    모델·서버 주소·HTTP timeout·출력 경로와 실행 제어 옵션을 담습니다.
    cases에는 실제 실행할 Case 목록이 들어갑니다.
    from_env()가 환경변수 해석, 유효성 검사, 조합 생성을 수행합니다.
    이 클래스의 max_model_len은 로컬 검증용이며 서버 설정을 바꾸지 않습니다.
    '''
    model: str
    tokenizer: str
    served_model_name: str
    base_url: str
    request_timeout: float
    result_root: Path
    dry_run: bool
    num_prompts: int
    num_warmups: int
    cooldown: float
    timeout: float
    max_concurrency: int
    max_model_len: int
    disable_prefix_cache: bool
    continue_on_error: bool
    cases: list[Case]

    @classmethod
    def from_env(cls) -> Config:
        '''
        환경변수에서 전체 설정을 읽고 실행할 조건 목록을 생성합니다.

        1. RUN_MODE, MODEL, BASE_URL과 선택할 네 실험 축을 검사합니다.
        2. S/M/L의 입력·출력 토큰 수와 RPS·CV 수준을 읽습니다.
        3. fixed이면 절대 RPS, normalized이면 기준 용량 × 배율을 사용합니다.
           기준 용량은 CAPACITY_FILE이 REFERENCE_RPS보다 우선하며 자동 측정하지 않습니다.
        4. 반복 × 입력 × 출력 × RPS × CV의 모든 조합을 생성합니다.
           네 축이 모두 3수준이고 REPEATS=1이면 81개입니다.
        5. 각 반복의 seed를 SEED + 반복 인덱스로 정하고 필요하면 조건 순서를 섞습니다.
        6. 입력+출력 예산을 검사한 뒤 Config 객체를 반환합니다.

        single의 기본 조건은 MM-MEDIUM-POISSON입니다.
        matrix에서도 축 선택값을 지정하면 해당 수준으로 필터링됩니다.
        잘못된 설정은 ValueError로 중단합니다.
        '''
        mode = os.getenv("RUN_MODE", "single").lower()
        if mode not in ("single", "matrix"):
            raise ValueError("RUN_MODE must be single or matrix")
        model = os.getenv("MODEL", "").strip()
        if not model:
            raise ValueError("Set MODEL to the model/tokenizer ID or local path")
        base_url = os.getenv("BASE_URL", "http://127.0.0.1:8000").rstrip("/")
        url = urlsplit(base_url)
        if (url.scheme not in ("http", "https") or not url.netloc or
                url.username or url.password or url.query or url.fragment):
            raise ValueError("BASE_URL must be an HTTP(S) URL without embedded credentials/query")
        # --endpoint supplies /v1/completions; avoid accidentally duplicating /v1.
        if url.path not in ("", "/"):
            raise ValueError("BASE_URL must be the server origin, without /v1 or another path")
        ins = selection("INPUT_CLASS", SIZES, mode, "M")
        outs = selection("OUTPUT_CLASS", SIZES, mode, "M")
        rates = selection("RATE_LEVEL", RATES, mode, "MEDIUM")
        bursts = selection("BURST_LEVEL", BURSTS, mode, "POISSON")
        input_lengths = dict(zip(SIZES, [integer(f"INPUT_TOKENS_{s}", n)
                                        for s, n in zip(SIZES, (128, 512, 4096))]))
        output_lengths = dict(zip(SIZES, [integer(f"OUTPUT_TOKENS_{s}", n)
                                         for s, n in zip(SIZES, (32, 256, 1024))]))
        for label, values in (("INPUT", input_lengths), ("OUTPUT", output_lengths)):
            if not values["S"] < values["M"] < values["L"]:
                raise ValueError(f"{label}_TOKENS must satisfy S < M < L")
        rate_mode = os.getenv("RATE_MODE", "fixed").lower()
        if rate_mode not in ("fixed", "normalized"):
            raise ValueError("RATE_MODE must be fixed or normalized")
        fixed = {s: number(f"RPS_{s}", n) for s, n in zip(RATES, (1, 2, 3))}
        factors = {s: number(f"RATE_FACTOR_{s}", n) for s, n in zip(RATES, (.3, .6, .9))}
        chosen_rates = fixed if rate_mode == "fixed" else factors
        if not chosen_rates["LOW"] < chosen_rates["MEDIUM"] < chosen_rates["HIGH"]:
            raise ValueError("Rate levels must satisfy LOW < MEDIUM < HIGH")
        cvs = {s: number(f"CV_{s}", n) for s, n in zip(BURSTS, (.5, 1, 2))}
        if not 0 < cvs["SMOOTH"] < 1 or cvs["POISSON"] != 1 or cvs["BURSTY"] <= 1:
            raise ValueError("CV_SMOOTH must be <1, CV_POISSON=1, CV_BURSTY>1")
        for cv in cvs.values():
            squared = cv * cv
            if squared == 0 or not math.isfinite(squared) or not math.isfinite(1 / squared):
                raise ValueError("CV is outside the numerically supported range")
        capacity: dict[str, float] = {}
        if rate_mode == "normalized":
            if os.getenv("CAPACITY_FILE"):
                raw = json.loads(Path(os.environ["CAPACITY_FILE"]).read_text(encoding="utf-8"))
                if not isinstance(raw, dict):
                    raise ValueError("CAPACITY_FILE must contain an object like {\"SS\": 20, ...}")
                for profile, value in raw.items():
                    if profile not in {a + b for a in SIZES for b in SIZES}:
                        raise ValueError(f"Unknown capacity profile: {profile}")
                    if isinstance(value, bool) or not isinstance(value, (int, float)):
                        raise ValueError(f"Capacity {profile} must be a numeric RPS")
                    capacity[profile] = float(value)
                    if not math.isfinite(capacity[profile]) or capacity[profile] <= 0:
                        raise ValueError(f"Invalid capacity for {profile}")
            elif os.getenv("REFERENCE_RPS"):
                ref = number("REFERENCE_RPS", 1)
                capacity = {a + b: ref for a in SIZES for b in SIZES}
            else:
                raise ValueError("normalized mode needs measured REFERENCE_RPS or CAPACITY_FILE")
        seed = integer("SEED", 42, allow_zero=True)
        repeats = integer("REPEATS", 1)
        if seed + repeats - 1 >= 2**32:
            raise ValueError("SEED + REPEATS - 1 must be below 2**32 (compatibility seed limit)")
        cases = []
        for rep, i, o, r, b in itertools.product(range(repeats), ins, outs, rates, bursts):
            ref = capacity.get(i + o)
            if rate_mode == "normalized" and ref is None:
                raise ValueError(f"CAPACITY_FILE is missing {i + o}")
            rps = fixed[r] if rate_mode == "fixed" else ref * factors[r]
            if not math.isfinite(rps) or rps <= 0:
                raise ValueError("Computed RPS must be finite and >0")
            cases.append(Case(i, o, r, b, input_lengths[i], output_lengths[o],
                              rps, cvs[b], seed + rep, rep + 1, ref))
        if boolean("SHUFFLE_CASES"):
            random.Random(integer("ORDER_SEED", 2026, allow_zero=True)).shuffle(cases)
        cfg = cls(
            model=model,
            tokenizer=os.getenv("TOKENIZER", ""),
            served_model_name=os.getenv("SERVED_MODEL_NAME", ""),
            base_url=base_url,
            request_timeout=number("HTTP_TIMEOUT_SECONDS", 600),
            result_root=Path(os.getenv("RESULT_DIR", "results")).expanduser().resolve(),
            dry_run=boolean("DRY_RUN"),
            num_prompts=integer("NUM_PROMPTS", 1000),
            num_warmups=integer("NUM_WARMUPS", 0, allow_zero=True),
            cooldown=number("COOLDOWN_SECONDS", 10, allow_zero=True),
            timeout=number("RUN_TIMEOUT_SECONDS", 0, allow_zero=True),
            max_concurrency=integer("MAX_CONCURRENCY", 0, allow_zero=True),
            max_model_len=integer("MAX_MODEL_LEN", 0, allow_zero=True),
            disable_prefix_cache=boolean("DISABLE_PREFIX_CACHE", True),
            continue_on_error=boolean("CONTINUE_ON_ERROR"),
            cases=cases,
        )
        for case in cases:
            if cfg.max_model_len and case.input_tokens + case.output_tokens > cfg.max_model_len:
                raise ValueError(f"{case.name}: input+output exceeds MAX_MODEL_LEN")
        return cfg


def write_json(path: Path, value: object) -> None:
    '''중단 중에도 기존 설정·상태·결과 파일이 잘리지 않도록 교체합니다.'''
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    fd, temporary = tempfile.mkstemp(prefix=f'.{path.name}.', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as sink:
            sink.write(text)
            sink.flush()
            os.fsync(sink.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def arrival_schedule(case: Case, count: int) -> list[float]:
    '''
    첫 요청을 0초로 두고 Gamma 도착 간격을 누적한 예정 시각 목록을 만듭니다.
    shape=1/CV², scale=1/(RPS×shape)이므로 평균 간격은 1/RPS입니다.
    요청 데이터용 RNG와 분리하여 prompt 생성이 도착 스케줄을 바꾸지 않게 합니다.
    유한 표본의 관측 CV/RPS는 목표와 다를 수 있습니다.
    '''
    rng = random.Random(case.seed + 10_000_019)
    scale = 1.0 / (case.rps * case.alpha)
    offsets = [0.0]
    for _ in range(count - 1):
        next_offset = offsets[-1] + rng.gammavariate(case.alpha, scale)
        if not math.isfinite(next_offset):
            raise ValueError("Arrival schedule overflow; check RPS and CV")
        offsets.append(next_offset)
    return offsets


def percentile(values: list[float], percent: float) -> float | None:
    '''정렬한 값에 선형 보간을 적용해 percentile을 계산합니다. 빈 표본은 None입니다.'''
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * percent / 100
    left = math.floor(position)
    right = math.ceil(position)
    return ordered[left] + (ordered[right] - ordered[left]) * (position - left)


def timing_stats(offsets: list[float]) -> dict[str, float | int | None]:
    '''
    요청 시각에서 평균 RPS와 도착 간격 CV를 구합니다.
    시간순 정렬 후 (요청 수-1)/(마지막-첫 시각)을 RPS 추정값으로 사용합니다.
    이는 client에서 관측한 시각이며 서버 ingress 시각을 대신하지 않습니다.
    '''
    ordered = sorted(offsets)
    intervals = [b - a for a, b in zip(ordered, ordered[1:])]
    mean = statistics.fmean(intervals) if intervals else 0
    return {"count": len(ordered),
            "rps": 1 / mean if mean > 0 else None,
            "iat_cv": statistics.pstdev(intervals) / mean if mean > 0 else None}


async def api_json(session: Any, cfg: Config, method: str, path: str,
                   payload: dict | None = None) -> dict:
    '''
    모델 조회·tokenize 등 측정 전의 JSON API를 호출합니다.
    인증은 session의 OPENAI_API_KEY header를 사용하며 자동 재시도하지 않습니다.
    HTTP 오류는 응답 일부와 endpoint를 포함해 알려줍니다.
    '''
    try:
        async with session.request(method, cfg.base_url + path, json=payload) as response:
            if response.status != 200:
                body = (await response.text())[:2000]
                raise RuntimeError(f"{method} {path}: HTTP {response.status}: {body}")
            data = await response.json()
            if not isinstance(data, dict):
                raise ValueError(f"{path}: expected a JSON object")
            return data
    except (RuntimeError, ValueError):
        raise
    except Exception as exc:
        raise RuntimeError(f"{method} {cfg.base_url}{path}: {type(exc).__name__}: {exc}. "
                           "Check BASE_URL, Docker port publishing, and server availability.") from exc


async def prepare_server(session: Any, cfg: Config) -> tuple[list[int], dict]:
    '''
    API 모델 이름을 확인하고 서버 tokenizer로 유효한 입력 token ID pool을 만듭니다.
    MODEL 대신 SERVED_MODEL_NAME이 있으면 해당 API 이름을 우선 사용합니다.
    MODEL=auto이고 모델이 정확히 하나이면 자동 선택합니다.
    로컬 tokenizer/transformers/vLLM 설치 없이 /tokenize를 한 번 호출합니다.
    이후 측정 요청에는 문자열 대신 정확한 길이의 token ID 목록을 보냅니다.
    '''
    info = await api_json(session, cfg, "GET", "/v1/models")
    names = [item["id"] for item in info.get("data", []) if isinstance(item, dict) and "id" in item]
    selected = cfg.served_model_name or cfg.model
    if selected.lower() == "auto" and len(names) == 1:
        selected = names[0]
    if selected not in names:
        raise ValueError(f"Requested model '{selected}' not found. Server models: {names}. "
                         "Set MODEL or SERVED_MODEL_NAME to an API model ID; MODEL=auto selects one model.")
    cfg.served_model_name = selected
    for item in info.get("data", []):
        limit = item.get("max_model_len") if item.get("id") == selected else None
        if isinstance(limit, int) and limit > 0:
            for case in cfg.cases:
                if case.input_tokens + case.output_tokens > limit:
                    raise ValueError(f"{case.name}: input+output exceeds server max_model_len={limit}")
    words = ("server request analysis memory compute token latency network queue batch "
             "research measurement workload input output schedule science model system "
             "experiment data processor cache timing observation performance record").split()
    rng = random.Random(20261209)
    # A modest pool of normal text tokens is sufficient for synthetic length tests.
    text = " ".join(rng.choices(words, k=2048))
    tokenized = await api_json(session, cfg, "POST", "/tokenize",
                               {"model": selected, "prompt": text, "add_special_tokens": False})
    pool = tokenized.get("tokens")
    if (not isinstance(pool, list) or not pool or
            any(isinstance(t, bool) or not isinstance(t, int) or t < 0 for t in pool)):
        raise ValueError("/tokenize did not return a nonempty integer 'tokens' list")
    return pool, info


def build_requests(cfg: Config, case: Case, pool: list[int], prefix: str) -> list[dict]:
    '''
    측정 시작 전에 모든 prompt와 JSON payload를 만들어 전송 중 생성 비용을 줄입니다.
    동일 seed·입력 길이이면 같은 token pool에서 같은 prompt 목록을 재현합니다.
    내용의 정답률 평가가 아닌 고정 길이의 synthetic workload입니다.
    min_tokens=max_tokens와 ignore_eos로 출력 길이를 지정하고 usage로 검증합니다.
    DISABLE_PREFIX_CACHE=1이면 요청마다 고유 cache_salt로 prefix 재사용을 방지합니다.
    '''
    rng = random.Random(case.seed)
    prepared = []
    for index in range(cfg.num_prompts):
        tokens = rng.choices(pool, k=case.input_tokens)
        request_id = f"{prefix}-{index:07d}"
        body = {"model": cfg.served_model_name or cfg.model, "prompt": tokens,
                "add_special_tokens": False, "max_tokens": case.output_tokens,
                "min_tokens": case.output_tokens, "ignore_eos": True,
                "temperature": 0, "n": 1, "stream": True,
                "stream_options": {"include_usage": True}, "seed": case.seed}
        if cfg.disable_prefix_cache:
            body["cache_salt"] = request_id
        prompt_json = json.dumps(tokens, separators=(",", ":"))
        prepared.append({"request_id": request_id,
                         "prompt_sha256": hashlib.sha256(prompt_json.encode()).hexdigest(),
                         "body": json.dumps(body, separators=(",", ":")).encode("utf-8")})
    return prepared


async def sse_events(content: Any) -> AsyncIterator[str]:
    '''
    aiohttp 응답에서 SSE data 이벤트를 읽습니다.
    TCP chunk 경계를 SSE 이벤트나 토큰 경계로 취급하지 않습니다.
    빈 줄을 이벤트 구분자로 사용하고 여러 data 줄과 CRLF, 주석을 처리합니다.
    스트림이 불완전하면 호출자가 [DONE] 존재 여부로 실패를 판정합니다.
    '''
    data = []
    async for raw in content:
        line = raw.decode("utf-8").rstrip("\r\n")
        if not line:
            if data:
                yield "\n".join(data)
                data = []
        elif line.startswith("data:"):
            value = line[5:]
            data.append(value[1:] if value.startswith(" ") else value)
    if data:
        yield "\n".join(data)


async def send_request(session: Any, cfg: Config, prepared: dict, scheduled: float,
                       origin: float, semaphore: Any, sink: Any = None,
                       records: list[dict] | None = None) -> dict:
    '''
    한 요청을 비동기로 보내고 SSE·usage·클라이언트 시각을 수집합니다.
    semaphore가 있으면 획득 대기를 client_queue_ms로 별도 기록합니다.
    실제 header 전송 시각은 aiohttp TraceConfig callback이 기록합니다.
    TTFT는 첫 nonempty text 수신까지의 시간이며 TTFT/TPOT는 client 관측값입니다.
    하나의 이벤트가 여러 토큰일 수 있어 chunk 시각을 ITL로 표기하지 않습니다.
    실패·timeout도 JSONL에 기록하고 자동 재시도하여 부하를 바꾸지 않습니다.
    '''
    row = {"request_id": prepared["request_id"],
           "prompt_sha256": prepared["prompt_sha256"], "scheduled_offset_s": scheduled,
           "task_started_offset_s": time.perf_counter() - origin, "success": False,
           "http_status": None, "headers_sent_offset_s": None, "http_start_offset_s": None,
           "first_event_offset_s": None, "first_content_offset_s": None,
           "last_content_offset_s": None, "chunk_times_s": [],
           "input_tokens": None, "output_tokens": None, "finish_reason": None,
           "error": "", "client_queue_ms": 0.0}
    acquired = False
    cancelled = False
    try:
        queue_start = time.perf_counter()
        if semaphore is not None:
            await semaphore.acquire()
            acquired = True
        row["client_queue_ms"] = (time.perf_counter() - queue_start) * 1000
        row["http_start_offset_s"] = time.perf_counter() - origin
        done = False
        usage = None
        async with session.post(cfg.base_url + "/v1/completions", data=prepared["body"],
                                headers={"Content-Type": "application/json",
                                         "X-Request-Id": prepared["request_id"]},
                                trace_request_ctx={"row": row, "origin": origin}) as response:
            row["http_status"] = response.status
            if response.status != 200:
                raise RuntimeError(f"HTTP {response.status}: {(await response.text())[:2000]}")
            async for event in sse_events(response.content):
                now = time.perf_counter() - origin
                if event.strip() == "[DONE]":
                    done = True
                    break
                chunk = json.loads(event)
                if not isinstance(chunk, dict):
                    raise ValueError("SSE data must be a JSON object")
                if chunk.get("error"):
                    raise RuntimeError(f"Streaming API error: {chunk['error']}")
                if row["first_event_offset_s"] is None:
                    row["first_event_offset_s"] = now
                if isinstance(chunk.get("usage"), dict):
                    usage = chunk["usage"]
                for choice in chunk.get("choices", []):
                    if choice.get("index", 0) != 0:
                        continue
                    if choice.get("text"):
                        if row["first_content_offset_s"] is None:
                            row["first_content_offset_s"] = now
                        row["last_content_offset_s"] = now
                        row["chunk_times_s"].append(now)
                    if choice.get("finish_reason") is not None:
                        row["finish_reason"] = choice["finish_reason"]
        if not done:
            raise ValueError("Incomplete SSE stream: missing [DONE]")
        if row["finish_reason"] in (None, "error", "abort"):
            raise ValueError(f"Missing or unsuccessful finish_reason: {row['finish_reason']}")
        if usage is None:
            raise ValueError("No streamed usage received; cannot verify token lengths")
        for field, usage_name in (("input_tokens", "prompt_tokens"),
                                  ("output_tokens", "completion_tokens")):
            value = usage.get(usage_name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"Missing/invalid usage.{usage_name}")
            row[field] = value
        row["success"] = True
    except asyncio.CancelledError:
        row["error"] = "cancelled: condition timeout or user interruption"
        cancelled = True
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if acquired:
            semaphore.release()
        row["completed_offset_s"] = time.perf_counter() - origin
        start = row["http_start_offset_s"]
        first, last = row["first_content_offset_s"], row["last_content_offset_s"]
        row["dispatch_lag_ms"] = (start - scheduled) * 1000 if start is not None else None
        sent = row["headers_sent_offset_s"]
        row["send_lag_ms"] = (sent - scheduled) * 1000 if sent is not None else None
        row["ttft_ms"] = (first - start) * 1000 if first is not None and start is not None else None
        row["e2e_ms"] = ((row["completed_offset_s"] - start) * 1000
                         if start is not None else None)
        row["scheduled_e2e_ms"] = (row["completed_offset_s"] - scheduled) * 1000
        count = row["output_tokens"]
        row["tpot_estimate_ms"] = ((last - first) * 1000 / (count - 1)
                                   if first is not None and last is not None and count and count > 1 else None)
        if sink is not None:
            sink.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            sink.flush()
        if records is not None:
            records.append(row)
    if cancelled:
        raise asyncio.CancelledError
    return row


def summarize(case: Case, rows: list[dict], schedule: list[float], duration: float,
              timed_out: bool) -> dict:
    '''
    요청 기록을 합쳐 조건별 benchmark.json/summary.csv에 넣을 지표를 계산합니다.
    목표 RPS, 예정 시각의 표본 RPS, 실제 header 전송 RPS, 성공 처리량을 구별합니다.
    실패 요청을 지연 percentile에서 제외하되 개수·오류는 별도로 보존합니다.
    길이 불일치도 별도 상태로 처리해 연구에서 다른 길이를 같은 조건으로 섞지 않습니다.
    '''
    successful = [row for row in rows if row["success"]]
    mismatch = sum(row["input_tokens"] != case.input_tokens or row["output_tokens"] != case.output_tokens
                   for row in successful)
    sent = [row["headers_sent_offset_s"] for row in rows if row["headers_sent_offset_s"] is not None]
    completed = len(successful)
    failed = len(rows) - completed
    not_started = len(schedule) - len(rows)
    result = {"status": "ok", "duration": duration, "completed": completed, "failed": failed,
              "not_started": not_started, "requests_sent": len(sent), "length_mismatch_count": mismatch,
              "offered_rps": case.rps, "target_cv": case.cv, "gamma_shape": case.alpha,
              "scheduled_arrivals": timing_stats(schedule), "client_header_sends": timing_stats(sent),
              "total_input_tokens": sum(row["input_tokens"] for row in successful),
              "total_output_tokens": sum(row["output_tokens"] for row in successful),
              "request_throughput": completed / duration if duration > 0 else None}
    result["output_throughput"] = result["total_output_tokens"] / duration if duration > 0 else None
    result["total_token_throughput"] = ((result["total_input_tokens"] + result["total_output_tokens"]) / duration
                                        if duration > 0 else None)
    for key in ("ttft_ms", "tpot_estimate_ms", "e2e_ms", "scheduled_e2e_ms",
                "client_queue_ms", "dispatch_lag_ms", "send_lag_ms"):
        values = [row[key] for row in successful if row[key] is not None]
        result["mean_" + key] = statistics.fmean(values) if values else None
        for p in (50, 95, 99):
            result[f"p{p}_{key}"] = percentile(values, p)
    chunk_gaps = [(b - a) * 1000 for row in successful
                  for a, b in zip(row["chunk_times_s"], row["chunk_times_s"][1:])]
    result["p99_inter_chunk_ms"] = percentile(chunk_gaps, 99)
    # Load-generator lag must also include requests that later fail at the server.
    lags = [row["send_lag_ms"] for row in rows if row["send_lag_ms"] is not None]
    result["p99_all_send_lag_ms"] = percentile(lags, 99)
    if timed_out:
        result["status"] = "timeout"
    elif failed or not_started:
        result["status"] = "request_failures"
    elif mismatch:
        result["status"] = "length_mismatch"
    return result


async def run_case(session: Any, cfg: Config, case: Case, pool: list[int],
                   directory: Path, *, progress_interval: float = 10.0,
                   on_measurement: Callable[[dict], None] | None = None) -> dict:
    '''
    prompt 준비와 warmup 뒤 open-loop 도착 스케줄로 측정 요청을 전송합니다.
    응답을 기다린 뒤 다음 요청을 보내지 않고 예정 시각마다 별도 task를 만듭니다.
    MAX_CONCURRENCY가 양수이면 task 안에서 제한하되 대기·전송 지연을 기록합니다.
    RUN_TIMEOUT_SECONDS는 prompt 준비 후의 주입+응답 완료 대기에 적용합니다.
    timeout/중단에서는 모든 client task를 취소하고 이미 수집한 결과를 보관합니다.
    '''
    prefix = "loadgen-" + uuid.uuid4().hex
    prepared = build_requests(cfg, case, pool, prefix)
    schedule = arrival_schedule(case, cfg.num_prompts)
    for index in range(cfg.num_warmups):
        body = json.loads(prepared[0]["body"])
        warmup_id = f"{prefix}-warmup-{index}"
        if cfg.disable_prefix_cache:
            body["cache_salt"] = warmup_id
        warmup = {**prepared[0], "request_id": warmup_id, "body": json.dumps(body).encode()}
        row = await send_request(session, cfg, warmup, 0, time.perf_counter(), None)
        if not row["success"]:
            raise RuntimeError(f"Warmup failed: {row['error']}")
    tasks: list[asyncio.Task] = []
    records: list[dict] = []
    semaphore = asyncio.Semaphore(cfg.max_concurrency) if cfg.max_concurrency else None
    measurement_started_at = datetime.now(timezone.utc).isoformat()
    origin = time.perf_counter()
    timed_out = False
    interrupted = False
    failure = None
    total = len(schedule)

    def report_progress(stage: str) -> None:
        # Client tasks can still be waiting for MAX_CONCURRENCY; these counts
        # do not represent HTTP requests sent or server-side running requests.
        launched = len(tasks)
        finished = len(records)
        succeeded = sum(row["success"] for row in records)
        pending = sum(not task.done() for task in tasks)
        percent = finished / total * 100 if total else 100.0
        print(
            f"[{log_timestamp()}] {case.name}: measurement {stage} "
            f"elapsed={time.perf_counter() - origin:.1f}s "
            f"launched={launched}/{total} finished={finished}/{total} ({percent:.1f}%) "
            f"ok={succeeded} failed={finished - succeeded} "
            f"client_pending={pending} not_launched={total - launched}",
            flush=True,
        )

    async def periodic_progress() -> None:
        while True:
            await asyncio.sleep(progress_interval)
            report_progress("injecting" if len(tasks) < total else "draining")

    print(
        f"[{log_timestamp()}] {case.name}: measurement START "
        f"requests={total} target_rps={case.rps:g} "
        f"planned_last_arrival={schedule[-1] if schedule else 0:.1f}s",
        flush=True,
    )
    with (directory / "requests.jsonl").open("w", encoding="utf-8") as sink:
        if on_measurement:
            on_measurement(dict(measurement_started_at_utc=measurement_started_at,
                                measurement_status='running'))
        async def produce() -> None:
            '''절대 예정 시각 기준으로 task를 만들고 마지막에 전체 응답 완료를 기다립니다.'''
            for index, offset in enumerate(schedule):
                remaining = origin + offset - time.perf_counter()
                if remaining > 0:
                    await asyncio.sleep(remaining)
                # Late requests keep their original schedule; lag is measured rather than hidden.
                tasks.append(asyncio.create_task(send_request(
                    session, cfg, prepared[index], offset, origin, semaphore, sink, records)))
                await asyncio.sleep(0)
            report_progress("injection_complete")
            await asyncio.gather(*tasks)
        progress_task = (asyncio.create_task(periodic_progress())
                         if progress_interval > 0 else None)
        try:
            if cfg.timeout:
                await asyncio.wait_for(produce(), timeout=cfg.timeout)
            else:
                await produce()
        except asyncio.TimeoutError:
            timed_out = True
        except asyncio.CancelledError:
            interrupted = True
        except Exception as exc:
            failure = exc
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            if progress_task is not None:
                progress_task.cancel()
                await asyncio.gather(progress_task, return_exceptions=True)
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            # 응답/취소 정리까지만 측정합니다. 결과 직렬화와 서버 유휴 확인은 제외합니다.
            measurement_finished_at = datetime.now(timezone.utc).isoformat()
            duration = time.perf_counter() - origin
            if on_measurement:
                on_measurement(dict(measurement_finished_at_utc=measurement_finished_at,
                                    measurement_duration_seconds=round(duration, 6)))
    result = summarize(case, records, schedule, duration, timed_out)
    result["measurement_started_at_utc"] = measurement_started_at
    result["measurement_finished_at_utc"] = measurement_finished_at
    result["measurement_duration_seconds"] = round(duration, 6)
    if interrupted:
        result["status"] = "interrupted"
    elif failure:
        result["status"] = "failed"
    result["measurement_status"] = result["status"]
    result["errors_sample"] = [row["error"] for row in records if row["error"]][:5]
    if failure:
        result["errors_sample"].append(f'{type(failure).__name__}: {failure}')
    write_json(directory / "benchmark.json", result)
    if on_measurement:
        on_measurement({key: value for key, value in result.items() if key.startswith('measurement_')})
    report_progress(f"END status={result['status']}")
    if interrupted:
        raise asyncio.CancelledError
    if failure:
        raise failure
    return result


async def run_experiments(cfg: Config, root: Path) -> int:
    '''
    aiohttp session을 공유해 모든 조건을 순차 실행하고 요약 CSV를 저장합니다.
    연결 풀의 기본 100개 제한을 없애고 MAX_CONCURRENCY만 명시적 제한으로 사용합니다.
    OPENAI_API_KEY는 header에만 사용하며 manifest나 요청 본문에 저장하지 않습니다.
    dry run에서는 aiohttp import, 서버 접속, prompt 생성 없이 계획만 기록합니다.
    '''
    session = None
    pool: list[int] = []
    if not cfg.dry_run:
        try:
            import aiohttp
        except ImportError as exc:
            raise RuntimeError("Install dependency: python -m pip install aiohttp") from exc
        async def on_headers_sent(_session: Any, context: Any, _params: Any) -> None:
            '''측정 요청의 실제 client HTTP header 전송 시각을 기록합니다.'''
            trace = context.trace_request_ctx
            if trace and "row" in trace:
                trace["row"]["headers_sent_offset_s"] = time.perf_counter() - trace["origin"]
        trace_config = aiohttp.TraceConfig()
        trace_config.on_request_headers_sent.append(on_headers_sent)
        headers = {}
        if os.getenv("OPENAI_API_KEY"):
            headers["Authorization"] = "Bearer " + os.environ["OPENAI_API_KEY"]
        session = aiohttp.ClientSession(
            connector=aiohttp.TCPConnector(limit=0),
            timeout=aiohttp.ClientTimeout(total=cfg.request_timeout),
            headers=headers, trace_configs=[trace_config])
    fields = ["case", "status", "input_tokens", "output_tokens", "offered_rps", "target_cv",
              "gamma_shape", "seed", "completed", "failed", "not_started", "requests_sent",
              "length_mismatch_count", "duration", "client_send_rps", "client_send_iat_cv",
              "request_throughput", "output_throughput", "total_token_throughput",
              "mean_ttft_ms", "p95_ttft_ms", "p99_ttft_ms", "mean_tpot_estimate_ms",
              "p99_tpot_estimate_ms", "p99_inter_chunk_ms", "p99_e2e_ms",
              "p99_all_send_lag_ms", "case_dir", "error"]
    any_failure = False
    try:
        if session is not None:
            pool, server_info = await prepare_server(session, cfg)
            write_json(root / "server-info.json", server_info)
            print(f"HTTP API model: {cfg.served_model_name}; token pool: {len(pool)}", flush=True)
        with (root / "summary.csv").open("w", encoding="utf-8", newline="") as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fields)
            writer.writeheader()
            for index, case in enumerate(cfg.cases):
                directory = root / case.name
                directory.mkdir()
                record = {**asdict(case), "gamma_shape": case.alpha,
                          "endpoint": cfg.base_url + "/v1/completions",
                          "api_model": cfg.served_model_name or cfg.model,
                          "started_at": datetime.now(timezone.utc).isoformat(),
                          "status": "planned" if cfg.dry_run else "running"}
                write_json(directory / "config.json", record)
                print(f"[{index + 1}/{len(cfg.cases)}] {case.name}: "
                      f"input={case.input_tokens}, output={case.output_tokens}, "
                      f"RPS={case.rps:g}, CV={case.cv:g}", flush=True)
                error = ""
                stop = False
                result = {"status": "planned"}
                try:
                    if not cfg.dry_run:
                        result = await run_case(
                            session, cfg, case, pool, directory,
                            progress_interval=number("PROGRESS_INTERVAL_SECONDS", 10, allow_zero=True))
                        if result["status"] != "ok":
                            error = (f"completed={result['completed']}/{cfg.num_prompts}; "
                                     f"length_mismatch={result['length_mismatch_count']}; "
                                     f"errors={result['errors_sample']}")
                        stop = result["status"] == "timeout"
                except asyncio.CancelledError:
                    result = json.loads((directory / "benchmark.json").read_text()) if (
                        directory / "benchmark.json").exists() else {"status": "interrupted"}
                    result["status"] = "interrupted"
                    error, stop = "Interrupted; server may still be draining requests", True
                except (OSError, ValueError, RuntimeError) as exc:
                    result, error = {"status": "failed"}, str(exc)
                record.update(status=result["status"], error=error,
                              finished_at=datetime.now(timezone.utc).isoformat())
                write_json(directory / "config.json", record)
                row = {key: result[key] for key in fields if key in result}
                observed = result.get("client_header_sends", {})
                row.update(case=case.name, input_tokens=case.input_tokens, output_tokens=case.output_tokens,
                           offered_rps=case.rps, target_cv=case.cv, gamma_shape=case.alpha,
                           seed=case.seed, client_send_rps=observed.get("rps"),
                           client_send_iat_cv=observed.get("iat_cv"), case_dir=str(directory), error=error)
                writer.writerow(row)
                csvfile.flush()
                print(f"  status={result['status']} completed={result.get('completed', '-')} "
                      f"p99_ttft_ms={result.get('p99_ttft_ms')}", flush=True)
                if result["status"] not in ("ok", "planned"):
                    any_failure = True
                    print(f"ERROR: {error}", file=sys.stderr, flush=True)
                    if stop or not cfg.continue_on_error:
                        return 130 if result["status"] == "interrupted" else 1
                if not cfg.dry_run and index + 1 < len(cfg.cases) and cfg.cooldown:
                    await asyncio.sleep(cfg.cooldown)
        return int(any_failure)
    finally:
        if session is not None:
            await session.close()


def main() -> int:
    '''
    기존 .env 설정을 읽어 HTTP 실험을 실행하는 프로그램 진입 함수입니다.
    고유 결과 폴더와 전체 실행 설정을 저장한 뒤 asyncio event loop를 시작합니다.
    VLLM_BIN/FIXED_LENGTH_RATIO/TOKENIZER는 호환을 위해 남겨 둬도 사용하지 않습니다.
    기본값 single과 기존 81조건 선택 방식은 이전 버전과 동일합니다.
    '''
    env_file = os.getenv("ENV_FILE")
    load_dotenv(Path(env_file) if env_file else Path(".env"), required=env_file is not None)
    cfg = Config.from_env()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    root = cfg.result_root / f"{stamp}-{os.getpid()}"
    root.mkdir(parents=True, exist_ok=False)
    settings = asdict(cfg)
    settings["result_root"] = str(cfg.result_root)
    settings["transport"] = "aiohttp-direct-completions"
    settings["python_version"] = sys.version
    if not cfg.dry_run:
        try:
            settings["aiohttp_version"] = importlib.metadata.version("aiohttp")
        except importlib.metadata.PackageNotFoundError:
            raise RuntimeError("Install dependency: python -m pip install aiohttp")
    settings["metric_notes"] = {
        "ttft_ms": "client HTTP start to first nonempty text chunk; not server prefill time",
        "tpot_estimate_ms": "(last text chunk - first text chunk)/(usage completion_tokens - 1)",
        "inter_chunk_ms": "text chunk gaps; NOT exact token ITL",
        "client_header_sends": "client header send observations; NOT server ingress timestamps",
        "request_throughput": "successful completions / elapsed injection+drain seconds"}
    write_json(root / "manifest.json", settings)
    print(f"Conditions: {len(cfg.cases)}; dry_run={cfg.dry_run}; results={root}", flush=True)
    ignored = [key for key in ("VLLM_BIN", "FIXED_LENGTH_RATIO", "TOKENIZER") if os.getenv(key)]
    if ignored:
        print(f"HTTP mode: unused legacy settings: {', '.join(ignored)}", flush=True)
    if cfg.max_concurrency:
        print("MAX_CONCURRENCY is active: check client_queue/send_lag and observed send RPS/CV.", flush=True)
    return asyncio.run(run_experiments(cfg, root))


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"Configuration/HTTP error: {exc}", file=sys.stderr)
        raise SystemExit(2)
    except KeyboardInterrupt:
        print("Interrupted; server may still be draining requests", file=sys.stderr)
        raise SystemExit(130)
