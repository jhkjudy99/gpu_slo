#!/usr/bin/env python3
'''
환경변수로 81가지 부하 조건을 구성하고 vllm bench serve를 실행하는 프로그램입니다.

입력 길이 3수준 × 출력 길이 3수준 × 도착률 3수준 × 도착 간격 CV 3수준을 조합합니다.
요청 전송·Gamma 도착 간격 생성·스트리밍 처리는 자식 vLLM client가 담당합니다.
이 파일은 설정 검증, 조건 생성, 순차 실행, 로그 저장, 결과 검사를 담당합니다.
Python 3.10 이상과 별도로 설치된 vLLM CLI, 실행 중인 서버가 필요합니다.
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
import signal
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from urllib.parse import urlsplit

SIZES = ("S", "M", "L")
RATES = ("LOW", "MEDIUM", "HIGH")
BURSTS = ("SMOOTH", "POISSON", "BURSTY")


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
    alpha는 vLLM에 전달할 Gamma shape, name은 결과 폴더에 사용할 조건명입니다.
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
        vLLM의 --burstiness에는 CV 자체가 아니라 이 값을 전달합니다.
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

    모델·서버 주소·CLI 실행 파일·출력 경로와 실행 제어 옵션을 담습니다.
    cases에는 실제 실행할 Case 목록이 들어갑니다.
    from_env()가 환경변수 해석, 유효성 검사, 조합 생성을 수행합니다.
    이 클래스의 max_model_len은 로컬 검증용이며 서버 설정을 바꾸지 않습니다.
    '''
    model: str
    tokenizer: str
    served_model_name: str
    base_url: str
    executable: str
    result_root: Path
    dry_run: bool
    num_prompts: int
    num_warmups: int
    cooldown: float
    timeout: float
    max_concurrency: int
    max_model_len: int
    fixed_length_ratio: str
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
            raise ValueError("SEED + REPEATS - 1 must be below 2**32 (NumPy seed limit)")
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
        fixed_ratio = os.getenv("FIXED_LENGTH_RATIO", "auto").lower()
        if fixed_ratio not in ("auto", "0", "1"):
            raise ValueError("FIXED_LENGTH_RATIO must be auto, 0 (modern), or 1 (legacy)")
        cfg = cls(model, os.getenv("TOKENIZER", ""), os.getenv("SERVED_MODEL_NAME", ""),
                  base_url, os.getenv("VLLM_BIN", "vllm"),
                  Path(os.getenv("RESULT_DIR", "results")).expanduser().resolve(),
                  boolean("DRY_RUN"), integer("NUM_PROMPTS", 1000),
                  integer("NUM_WARMUPS", 0, allow_zero=True),
                  number("COOLDOWN_SECONDS", 10, allow_zero=True),
                  number("RUN_TIMEOUT_SECONDS", 0, allow_zero=True),
                  integer("MAX_CONCURRENCY", 0, allow_zero=True),
                  integer("MAX_MODEL_LEN", 0, allow_zero=True), fixed_ratio,
                  boolean("CONTINUE_ON_ERROR"), cases)
        for case in cases:
            if cfg.max_model_len and case.input_tokens + case.output_tokens > cfg.max_model_len:
                raise ValueError(f"{case.name}: input+output exceeds MAX_MODEL_LEN")
        return cfg


def fixed_ratio_from_help(help_text: str) -> str:
    # Only inspect the option's own help section, not a different option's default.
    '''
    설치된 vLLM 도움말에서 고정 길이에 필요한 ratio 값을 판별합니다.

    --random-range-ratio의 설명 구간을 추출합니다.
    새로운 대칭 범위 규칙 또는 기본값 0이면 문자열 0을 반환합니다.
    이전 규칙의 기본값 1이면 문자열 1을 반환합니다.
    판별할 수 없으면 추측하지 않고 FIXED_LENGTH_RATIO 명시를 요구합니다.
    도움말 형식에 의존하는 호환성 처리이며 실제 토큰 길이 검증은 아닙니다.
    '''
    sections = []
    for match in re.finditer(r"--random-range-ratio\b", help_text):
        section = help_text[match.end():]
        sections.append(re.split(r"\n\s*--[a-z]", section, maxsplit=1)[0])
    for section in sections:
        normalized = " ".join(section.lower().split())
        if (re.search(r"\[0,\s*1\)", normalized) or "symmetric" in normalized or
                re.search(r"default\s*[:=]\s*0(?:\.0+)?\b", normalized)):
            return "0"
        if re.search(r"default\s*[:=]\s*1(?:\.0+)?\b", normalized):
            return "1"
    raise ValueError("Cannot detect fixed-length ratio from installed CLI help. "
                     "Check your vLLM version and set FIXED_LENGTH_RATIO=0 (modern) "
                     "or =1 (legacy) explicitly.")


def command(cfg: Config, case: Case, directory: Path, ratio: str) -> list[str]:
    '''
    조건 하나에 해당하는 vllm bench serve의 실행 인자 목록을 만듭니다.

    cfg는 전체 설정, case는 실행할 조건, directory는 결과 폴더입니다.
    ratio는 설치된 버전에서 고정 길이를 뜻하는 0 또는 1입니다.
    random dataset, 입력/출력 길이, 목표 RPS, Gamma shape와 seed를 전달합니다.
    EOS 무시와 상세 결과 저장을 켜고 지연의 P50/P95/P99를 요청합니다.
    선택 설정의 값이 비어 있거나 0이면 해당 CLI 옵션을 생략합니다.

    이 함수는 명령을 실행하지 않고 list[str]만 반환합니다.
    shell 문자열로 실행하지 않으므로 경로의 공백과 특수문자를 인자로 보존합니다.
    '''
    argv = [cfg.executable, "bench", "serve", "--backend", "vllm",
            "--base-url", cfg.base_url, "--endpoint", "/v1/completions",
            "--model", cfg.model, "--dataset-name", "random",
            "--random-input-len", str(case.input_tokens),
            "--random-output-len", str(case.output_tokens),
            "--random-prefix-len", "0", "--random-range-ratio", ratio,
            "--request-rate", format(case.rps, ".12g"),
            "--burstiness", format(case.alpha, ".12g"),
            "--num-prompts", str(cfg.num_prompts), "--seed", str(case.seed),
            "--ignore-eos", "--save-result", "--save-detailed",
            "--percentile-metrics", "ttft,tpot,itl,e2el", "--metric-percentiles", "50,95,99",
            "--result-dir", str(directory), "--result-filename", "benchmark.json"]
    for flag, value in (("--tokenizer", cfg.tokenizer),
                        ("--served-model-name", cfg.served_model_name),
                        ("--max-concurrency", cfg.max_concurrency),
                        ("--num-warmups", cfg.num_warmups)):
        if value:
            argv.extend((flag, str(value)))
    return argv


def probe_cli(cfg: Config) -> tuple[str, str]:
    '''
    실제 부하 전송 전에 설치된 vLLM CLI의 지원 옵션을 확인합니다.

    --help를 먼저 읽고 필요하면 --help=all을 시도합니다.
    첫 조건의 명령에 필요한 옵션이 도움말에 있는지 검사합니다.
    FIXED_LENGTH_RATIO=auto이면 고정 길이 ratio도 판별합니다.
    반환값은 확정한 ratio와 저장할 도움말 문자열입니다.

    도움말 호출당 제한 시간은 90초이며 여기서는 측정 요청을 보내지 않습니다.
    옵션 존재를 확인하는 검사로, 서버의 실제 API 호환성까지 보장하지는 않습니다.
    '''
    help_text = ""
    for help_arg in ("--help", "--help=all"):
        result = subprocess.run([cfg.executable, "bench", "serve", help_arg],
                                capture_output=True, text=True, timeout=90)
        if result.returncode == 0:
            help_text += result.stdout + result.stderr
        if "--random-range-ratio" in help_text and "--burstiness" in help_text:
            break
    if not help_text:
        raise ValueError("vllm bench serve --help failed; check the installed vLLM CLI")
    required = {arg for arg in command(cfg, cfg.cases[0], Path("."), "0")
                if arg.startswith("--")}
    missing = sorted(flag for flag in required if flag not in help_text)
    if missing:
        raise ValueError(f"Installed CLI does not advertise required options: {missing}")
    ratio = cfg.fixed_length_ratio
    return (fixed_ratio_from_help(help_text) if ratio == "auto" else ratio), help_text


def write_json(path: Path, value: object) -> None:
    '''
    설정 또는 상태 객체를 읽기 쉬운 JSON 파일로 저장합니다.

    한글을 그대로 보존하고 두 칸 들여쓰기와 마지막 줄바꿈을 사용합니다.
    기존 파일은 덮어쓰며 파일 교체의 원자성을 보장하는 구현은 아닙니다.
    객체 안의 Path 등은 호출하는 쪽에서 먼저 문자열로 바꿔야 합니다.
    '''
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def terminate_child(proc: subprocess.Popen) -> None:
    '''
    중단 또는 timeout이 발생한 부하발생 client 프로세스를 정리합니다.

    이미 종료된 프로세스이면 바로 돌아갑니다.
    POSIX에서는 새로 만든 client 프로세스 그룹에 SIGTERM을 보냅니다.
    최대 5초 기다린 뒤 끝나지 않으면 SIGKILL로 강제 종료하고 회수합니다.
    그 밖의 운영체제에서는 개별 자식의 terminate/kill을 사용합니다.

    대상은 부하발생 client이며 vLLM 서버 자체를 종료하지 않습니다.
    서버에 이미 전달된 요청은 중단 후에도 처리 중일 수 있습니다.
    '''
    if proc.poll() is not None:
        return
    if os.name == "posix":
        os.killpg(proc.pid, signal.SIGTERM)
    else:
        proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        if os.name == "posix":
            os.killpg(proc.pid, signal.SIGKILL)
        else:
            proc.kill()
        proc.wait()


def execute(argv: list[str], logfile: Path, timeout: float) -> int:
    '''
    CLI를 실행하고 출력을 화면과 console.log에 동시에 기록합니다.

    argv는 command()가 만든 인자 배열이며 shell을 거치지 않습니다.
    stdout/stderr를 합쳐 pipe로 받고 별도 스레드가 계속 읽습니다.
    메인 스레드는 client 종료 또는 timeout을 기다립니다.
    timeout=0이면 client 전체 실행 시간을 제한하지 않습니다.

    정상 종료 시 client의 종료코드를 반환합니다.
    timeout과 Ctrl-C에서는 client를 정리하고 예외를 상위 main()으로 전달합니다.
    마지막에는 로그 스레드를 기다리고 pipe와 파일을 닫습니다.
    '''
    with logfile.open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding="utf-8", errors="replace", bufsize=1,
                                start_new_session=(os.name == "posix"))

        def tee() -> None:
            '''
            자식 프로세스 출력 한 줄을 로그 파일과 화면에 복제합니다.

            execute() 안에서만 사용하는 내부 함수이며 별도 스레드로 실행됩니다.
            출력할 때마다 flush하여 진행 중인 로그가 버퍼에 오래 남지 않게 합니다.
            이 함수는 요청 전송이나 지표 계산을 수행하지 않습니다.
            '''
            assert proc.stdout is not None
            for line in proc.stdout:
                log.write(line)
                log.flush()
                sys.stdout.write(line)
                sys.stdout.flush()

        reader = threading.Thread(target=tee, daemon=True)
        reader.start()
        try:
            return proc.wait(timeout=timeout or None)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            terminate_child(proc)
            raise
        finally:
            reader.join()
            if proc.stdout is not None:
                proc.stdout.close()


def inspect_result(path: Path, case: Case, expected: int) -> tuple[str, dict, list[str]]:
    '''
    vLLM 원본 결과 JSON을 읽고 요청 성공 여부와 관측 길이를 검사합니다.

    path는 benchmark.json, case는 목표 조건, expected는 목표 측정 요청 수입니다.
    completed가 유효한 정수이고 목표 요청 수와 일치하는지 확인합니다.
    완료 수가 부족하거나 failed가 있으면 request_failures로 판정합니다.
    input_lens/output_lens가 있으면 양수 관측값을 목표 길이와 비교합니다.
    길이 차이는 경고로 기록하며 현재 구현에서는 그 자체로 실패 처리하지 않습니다.

    반환값은 상태 문자열, 원본 결과 dict, 길이 경고 목록입니다.
    상세 길이 배열이 없으면 길이 검사는 생략됩니다.
    '''
    result = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(result, dict):
        raise ValueError("benchmark.json must contain one JSON object")
    completed = result.get("completed")
    if not isinstance(completed, int) or isinstance(completed, bool) or not 0 <= completed <= expected:
        raise ValueError("Missing or invalid completed count in benchmark.json")
    status = "ok" if completed == expected else "request_failures"
    warnings = []
    # Tokenizer decode/encode round trips can change the *actual* input length.
    # Report differences instead of claiming target lengths were exactly achieved.
    for field, target in (("input_lens", case.input_tokens), ("output_lens", case.output_tokens)):
        values = result.get(field, [])
        positive = [v for v in values if isinstance(v, (int, float)) and v > 0]
        if positive and any(v != target for v in positive):
            warnings.append(f"{field}: target={target}, observed min={min(positive)}, "
                            f"max={max(positive)}; inspect per-request data")
    if result.get("failed", 0):
        status = "request_failures"
    return status, result, warnings


def main() -> int:
    '''
    설정 로드부터 모든 실험 조건의 실행·결과 저장까지 관리합니다.

    1. ENV_FILE 또는 현재 작업 디렉터리의 .env를 읽습니다.
    2. Config.from_env()로 전체 조건을 생성하고 검증합니다.
    3. 실제 실행에서는 CLI를 검사하고 dry run에서는 실행 계획만 만듭니다.
    4. 시각+PID로 고유 폴더를 만들고 manifest와 CLI 도움말을 보관합니다.
    5. 조건별 config를 먼저 저장한 뒤 client를 순차 실행합니다.
    6. 종료코드와 요청 완료 수를 검사하고 결과를 summary.csv에 추가합니다.
    7. 다음 조건 전에는 COOLDOWN_SECONDS만큼 기다립니다.

    CONTINUE_ON_ERROR=1이면 일반 실패 이후 계속할 수 있습니다.
    timeout/Ctrl-C에서는 다음 조건으로 진행하지 않습니다.
    정상은 0, 실행 실패는 1, 조건 실행 중 Ctrl-C는 130을 반환합니다.
    이 함수에서 처리되지 않은 설정 오류 등은 파일 끝의 진입점에서 처리합니다.
    '''
    env_file = os.getenv("ENV_FILE")
    load_dotenv(Path(env_file) if env_file else Path(".env"), required=env_file is not None)
    cfg = Config.from_env()
    if cfg.dry_run:
        ratio = "0" if cfg.fixed_length_ratio == "auto" else cfg.fixed_length_ratio
        help_text = "Dry run: CLI not inspected; auto ratio preview assumes modern vLLM (0)."
    else:
        ratio, help_text = probe_cli(cfg)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    root = cfg.result_root / f"{stamp}-{os.getpid()}"
    root.mkdir(parents=True, exist_ok=False)
    (root / "cli-help.txt").write_text(help_text, encoding="utf-8")
    # Only explicit non-secret settings are saved; never dump os.environ/API keys.
    settings = asdict(cfg)
    settings["result_root"] = str(cfg.result_root)
    settings["resolved_fixed_length_ratio"] = ratio
    settings["argv"] = sys.argv
    write_json(root / "manifest.json", settings)
    print(f"Conditions: {len(cfg.cases)}; dry_run={cfg.dry_run}; results={root}", flush=True)
    if cfg.max_concurrency:
        print("NOTE: MAX_CONCURRENCY can reshape arrivals at the server.", flush=True)
    fields = ["case", "status", "input_tokens", "output_tokens", "offered_rps", "target_cv",
              "gamma_shape", "seed", "completed", "failed", "duration",
              "request_throughput", "output_throughput", "total_token_throughput",
              "mean_ttft_ms", "p95_ttft_ms", "p99_ttft_ms", "mean_tpot_ms", "p99_tpot_ms",
              "p99_itl_ms", "p99_e2el_ms", "case_dir", "error"]
    has_failures = False
    with (root / "summary.csv").open("w", encoding="utf-8", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fields)
        writer.writeheader()
        for index, case in enumerate(cfg.cases):
            directory = root / case.name
            directory.mkdir()
            argv = command(cfg, case, directory, ratio)
            record = {**asdict(case), "gamma_shape": case.alpha, "command": argv,
                      "started_at": datetime.now(timezone.utc).isoformat(), "status": "running"}
            write_json(directory / "config.json", record)
            print(f"[{index + 1}/{len(cfg.cases)}] {case.name}\n{shlex.join(argv)}", flush=True)
            error, result = "", {}
            stop = False
            status = "planned" if cfg.dry_run else "running"
            try:
                if not cfg.dry_run:
                    code = execute(argv, directory / "console.log", cfg.timeout)
                    record["returncode"] = code
                    if code:
                        raise RuntimeError(f"vllm bench serve exited with status {code}")
                    status, result, warnings = inspect_result(directory / "benchmark.json", case,
                                                              cfg.num_prompts)
                    record["warnings"] = warnings
                    for warning in warnings:
                        print(f"WARNING: {warning}", flush=True)
                    if status != "ok":
                        error = f"Only {result.get('completed')}/{cfg.num_prompts} requests completed"
            except subprocess.TimeoutExpired:
                status, error, stop = "timeout", "Client timed out; server may still be draining requests", True
            except KeyboardInterrupt:
                status, error, stop = "interrupted", "Interrupted; server may still be draining requests", True
            except (OSError, ValueError, RuntimeError) as exc:
                status, error = "failed", str(exc)
            record.update(status=status, error=error, finished_at=datetime.now(timezone.utc).isoformat())
            write_json(directory / "config.json", record)
            row = {k: result[k] for k in fields if k in result and not isinstance(result[k], (list, dict))}
            row.update(case=case.name, status=status, input_tokens=case.input_tokens,
                       output_tokens=case.output_tokens, offered_rps=case.rps, target_cv=case.cv,
                       gamma_shape=case.alpha, seed=case.seed, case_dir=str(directory), error=error)
            writer.writerow(row)
            csvfile.flush()
            if status not in ("ok", "planned"):
                has_failures = True
                print(f"ERROR: {error}", file=sys.stderr, flush=True)
                if stop or not cfg.continue_on_error:
                    return 130 if status == "interrupted" else 1
            if not cfg.dry_run and index + 1 < len(cfg.cases) and cfg.cooldown:
                time.sleep(cfg.cooldown)
    return int(has_failures)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        print(f"Configuration/CLI error: {exc}", file=sys.stderr)
        raise SystemExit(2)
    except KeyboardInterrupt:
        raise SystemExit(130)
