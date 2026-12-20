#!/usr/bin/env python3
'''실험 설정 검증·공통 warmup·유휴 확인·측정 구간 기록을 담당합니다.'''
from __future__ import annotations
import argparse
import asyncio
import csv
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import sys
import tempfile
import time
import uuid
import loadgen as lg


def now():
    '''외부 모니터링과 연결할 UTC ISO 시각을 반환합니다.'''
    return datetime.now(timezone.utc).isoformat()


def digest(value):
    '''워크로드·스케줄이 동일한지 비교하는 SHA256입니다.'''
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def int_list(name, default):
    '''쉼표로 나눈 양의 정수 목록을 읽습니다.'''
    values = [int(x.strip()) for x in os.getenv(name, default).split(',')]
    if not values or any(x <= 0 for x in values) or len(set(values)) != len(values):
        raise ValueError(f'{name}: unique positive integers required')
    return values


def plan(args):
    '''호스트 표준 라이브러리만으로 설정을 읽고 전체 케이스와 공통 warmup을 고정합니다.'''
    lg.load_dotenv(Path(args.env_file), required=True)
    if args.single_case:
        os.environ['RUN_MODE'] = 'single'
        os.environ['REPEATS'] = '1'
    os.environ.setdefault('RUN_MODE', 'matrix')
    os.environ.setdefault('MODEL', 'openai/gpt-oss-120b')
    os.environ.setdefault('BASE_URL', 'http://127.0.0.1:9000')
    os.environ.setdefault('RESULT_DIR', str(Path(args.here) / 'runs'))
    cfg = lg.Config.from_env()
    if args.single_case and len(cfg.cases) != 1:
        raise ValueError('Single-case execution requires exactly one case')
    # warmup은 아래 독립 설정으로만 수행합니다. 케이스별 NUM_WARMUPS와 cooldown은 사용하지 않습니다.
    cfg.num_warmups = 0
    cfg.cooldown = 0
    model_dir = str(Path(os.getenv('MODEL_DIR', '/data/vllm-models/gpt-oss-120b')).expanduser().resolve())
    server_port = lg.integer('SERVER_PORT', 9000)
    if server_port > 65535 or cfg.base_url not in (f'http://127.0.0.1:{server_port}', f'http://localhost:{server_port}'):
        raise ValueError('BASE_URL must be http://127.0.0.1:SERVER_PORT or http://localhost:SERVER_PORT')
    server_limit = lg.integer('SERVER_MAX_MODEL_LEN', cfg.max_model_len or 16384)
    warm = dict(input_lengths=int_list('WARMUP_INPUT_LENGTHS', '128,512,4096'),
                output_lengths=int_list('WARMUP_OUTPUT_LENGTHS', '32,256,1024'),
                requests_per_pair=lg.integer('WARMUP_REQUESTS_PER_PAIR', 4),
                rps=lg.number('WARMUP_RPS', 2), seed=lg.integer('WARMUP_SEED', 12345, allow_zero=True),
                timeout_seconds=lg.number('WARMUP_TIMEOUT_SECONDS', 1800),
                concurrent_requests=lg.integer('WARMUP_CONCURRENCY', 4))
    for i in warm['input_lengths']:
        for o in warm['output_lengths']:
            if i + o > server_limit:
                raise ValueError(f'Warmup {i}+{o} exceeds SERVER_MAX_MODEL_LEN')
    if any(c.input_tokens + c.output_tokens > server_limit for c in cfg.cases):
        raise ValueError('A test input+output exceeds SERVER_MAX_MODEL_LEN')
    controls = dict(
        SERVER_IMAGE=os.getenv('SERVER_IMAGE', 'vllm/vllm-openai:v0.19.0'),
        LOADGEN_IMAGE=os.getenv('LOADGEN_IMAGE', 'vllm/vllm-openai:v0.19.0'),
        MODEL_DIR=model_dir, MODEL=cfg.model, SERVER_PORT=server_port,
        GPU_DEVICES=os.getenv('GPU_DEVICES', 'all'),
        TENSOR_PARALLEL_SIZE=lg.integer('TENSOR_PARALLEL_SIZE', 1),
        PIPELINE_PARALLEL_SIZE=lg.integer('PIPELINE_PARALLEL_SIZE', 1),
        GPU_MEMORY_UTILIZATION=lg.number('GPU_MEMORY_UTILIZATION', .9),
        SERVER_MAX_MODEL_LEN=server_limit,
        KEEP_LOADGEN=int(lg.boolean('KEEP_LOADGEN', True)),
        CONTINUE_ON_ERROR=int(cfg.continue_on_error), DRY_RUN=int(cfg.dry_run),
        STOP_TIMEOUT_SECONDS=lg.integer('STOP_TIMEOUT_SECONDS', 30),
        CASE_COOLDOWN_SECONDS=lg.number('CASE_COOLDOWN_SECONDS', 10, allow_zero=True),
        EXISTING_SERVER_CONTAINER=os.getenv('EXISTING_SERVER_CONTAINER', 'vllm-gpt-120b'))
    if not 0 < controls['GPU_MEMORY_UTILIZATION'] < 1:
        raise ValueError('GPU_MEMORY_UTILIZATION must be between 0 and 1')
    if controls['GPU_DEVICES'] != 'all' and not re.fullmatch(r'\d+(,\d+)*', controls['GPU_DEVICES']):
        raise ValueError('GPU_DEVICES must be all or GPU indices such as 0,1')
    extra = json.loads(os.getenv('SERVER_ARGS_JSON', '[]'))
    if not isinstance(extra, list) or any(not isinstance(x, str) or not x for x in extra):
        raise ValueError('SERVER_ARGS_JSON must be a JSON array of nonempty strings')
    reserved = {'--model', '--served-model-name', '--port', '--host', '--enable-prefix-caching',
                '--no-enable-prefix-caching', '--api-key', '--tensor-parallel-size',
                '--pipeline-parallel-size', '--gpu-memory-utilization', '--max-model-len'}
    if any(x.split('=')[0] in reserved for x in extra):
        raise ValueError('SERVER_ARGS_JSON overrides a managed option; use the dedicated env setting')
    if not args.single_case and not cfg.dry_run and not Path(model_dir).is_dir():
        raise ValueError(f'MODEL_DIR is not a directory: {model_dir}')
    rid = os.getenv('RUN_ID') or datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S') + f'-{os.getpid()}'
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,70}', rid):
        raise ValueError('RUN_ID must contain only letters, digits, dot, underscore, hyphen')
    root = cfg.result_root / rid
    root.mkdir(parents=True, exist_ok=False)
    root.chmod(0o700)
    runtime = root / 'runtime'
    runtime.mkdir()
    for name in ('loadgen.py', 'case_worker.py'):
        shutil.copyfile(Path(args.bundle) / name, runtime / name)
    config = asdict(cfg)
    config['result_root'] = str(root)
    data = dict(run_id=rid, config=config, server=controls, server_extra_args=extra, warmup=warm,
                execution_mode='existing_server_single' if args.single_case else 'fresh_server_per_case',
                ready_timeout=lg.number('READY_TIMEOUT_SECONDS', 1800),
                idle_timeout=lg.number('IDLE_TIMEOUT_SECONDS', 300),
                idle_stable_seconds=lg.number('IDLE_STABLE_SECONDS', 3),
                idle_poll_seconds=lg.number('IDLE_POLL_SECONDS', 1),
                baseline_settle_seconds=lg.number('BASELINE_SETTLE_SECONDS', 2, allow_zero=True),
                progress_interval_seconds=lg.number('PROGRESS_INTERVAL_SECONDS', 10, allow_zero=True),
                created_at_utc=now())
    # 캐시 재사용은 서버 시작 옵션에서 비활성화합니다. request salt는 추가 격리 수단입니다.
    data['warmup_spec_sha256'] = digest(warm)
    lg.write_json(root / 'plan.json', data)
    import shlex
    (root / 'control.env').write_text(''.join(f'{k}={shlex.quote(str(v))}\n' for k, v in controls.items()) +
                                    f'RUN_ID={shlex.quote(rid)}\n')
    (root / 'server_args.bin').write_bytes(b''.join(x.encode() + b'\0' for x in extra))
    with (root / 'cases.tsv').open('w', newline='') as out:
        for index, case in enumerate(cfg.cases):
            out.write(f'{index}\t{case.name}\n')
    # 비밀값은 별도 권한 파일로만 전달하며 plan/control/명령행에 저장하지 않습니다.
    key = os.getenv('OPENAI_API_KEY', '')
    if '\n' in key or '\r' in key:
        raise ValueError('OPENAI_API_KEY must not contain newlines')
    for file, contents in (('client.env', 'PYTHONUNBUFFERED=1\n' + (f'OPENAI_API_KEY={key}\n' if key else '')),
                           ('server.env', 'VLLM_CACHE_ROOT=/cache/vllm\nTORCHINDUCTOR_CACHE_DIR=/cache/inductor\n'
                            'TRITON_CACHE_DIR=/cache/triton\nCUDA_CACHE_PATH=/cache/cuda\n' +
                            (f'VLLM_API_KEY={key}\n' if key else ''))):
        p = root / file
        p.write_text(contents)
        p.chmod(0o600)
    summary(argparse.Namespace(root=root))
    print(root)


def request_gauges(text):
    '''Prometheus text의 모든 엔진 running/waiting 값을 합산합니다. 누락은 0으로 간주하지 않습니다.'''
    result = {}
    for kind in ('running', 'waiting'):
        name = 'vllm:num_requests_' + kind
        values = []
        for line in text.splitlines():
            match = re.fullmatch(re.escape(name) + r'(?:\{.*\})?\s+(\S+)(?:\s+\d+)?', line)
            if match:
                value = float(match.group(1))
                if not math.isfinite(value) or value < 0:
                    raise ValueError(f'Invalid {name} sample')
                values.append(value)
        if not values:
            raise ValueError(f'Missing {name}; idle is unverified')
        result[kind] = sum(values)
    return result


def success_counter(text):
    '''완료 counter를 모든 엔진·finish_reason에 대해 합산합니다. 누락은 None입니다.'''
    for name in ('vllm:request_success_total', 'vllm:request_success'):
        values = []
        for line in text.splitlines():
            match = re.fullmatch(re.escape(name) + r'(?:\{.*\})?\s+(\S+)(?:\s+\d+)?', line)
            if match:
                value = float(match.group(1))
                if not math.isfinite(value) or value < 0:
                    raise ValueError(f'Invalid {name}')
                values.append(value)
        if values:
            return sum(values)
    return None


async def metrics(session, cfg):
    '''서버 /metrics를 읽습니다. HTTP 오류는 유휴 상태로 처리하지 않습니다.'''
    import aiohttp
    async with session.get(cfg.base_url + '/metrics', timeout=aiohttp.ClientTimeout(total=10)) as r:
        if r.status != 200:
            raise RuntimeError(f'/metrics HTTP {r.status}')
        return await r.text()


async def wait_idle(session, cfg, plan_data, log, phase, min_successes=0):
    '''완료 counter가 목표를 반영하고 running/waiting=0이 연속 유지되는지 확인합니다.'''
    started = time.monotonic()
    zero_since = None
    last_error = ''
    while time.monotonic() - started < plan_data['idle_timeout']:
        try:
            text = await metrics(session, cfg)
            gauges = request_gauges(text)
        except Exception as exc:
            # startup 직후 아직 gauge가 없거나 조회 실패이면 idle로 추측하지 않고 다시 확인합니다.
            zero_since = None
            last_error = str(exc)
            log.write(json.dumps(dict(at_utc=now(), phase=phase, error=last_error)) + '\n')
            log.flush()
            await asyncio.sleep(plan_data['idle_poll_seconds'])
            continue
        completed = success_counter(text)
        log.write(json.dumps(dict(at_utc=now(), phase=phase, request_success=completed,
                                  min_successes=min_successes, **gauges)) + '\n')
        log.flush()
        reflected = not min_successes or (completed is not None and completed >= min_successes)
        if not reflected:
            last_error = f'request_success counter not reflected: {completed} < {min_successes}'
        if gauges['running'] == 0 and gauges['waiting'] == 0 and reflected:
            zero_since = zero_since or time.monotonic()
            if time.monotonic() - zero_since >= plan_data['idle_stable_seconds']:
                return
        else:
            zero_since = None
        await asyncio.sleep(plan_data['idle_poll_seconds'])
    raise RuntimeError(f'{phase}: server idle verification timed out; {last_error}')



async def wait_ready(session, cfg, plan_data):
    '''서버 준비 완료를 제한 시간 동안 기다립니다. /health 성공을 warmup 완료로 보지 않습니다.'''
    import aiohttp
    deadline = time.monotonic() + plan_data['ready_timeout']
    last = ''
    while time.monotonic() < deadline:
        try:
            async with session.get(cfg.base_url + '/health', timeout=aiohttp.ClientTimeout(total=5)) as r:
                if r.status == 200:
                    return
                last = f'HTTP {r.status}'
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            last = str(exc)
        await asyncio.sleep(1)
    raise RuntimeError(f'Server readiness timeout: {last}')


def common_warmup(plan_data, pool):
    '''token pool과 고정 seed로 모든 케이스에 공통인 prompt·출력 길이·예정 시각을 만듭니다.'''
    import random
    spec = plan_data['warmup']
    rng = random.Random(spec['seed'])
    rows = []
    for i in spec['input_lengths']:
        for o in spec['output_lengths']:
            for _ in range(spec['requests_per_pair']):
                rows.append(dict(prompt=rng.choices(pool, k=i), output_tokens=o,
                                 scheduled_offset_s=len(rows) / spec['rps']))
    # 고정 간격의 공통 스케줄입니다. 측정 케이스의 RPS/CV는 사용하지 않습니다.
    return rows


async def run_warmup(session, cfg, plan_data, workload, directory):
    '''측정 조건과 분리된 공통 요청 목록을 재생하고 모든 요청 성공·길이를 검사합니다.'''
    semaphore = asyncio.Semaphore(plan_data['warmup']['concurrent_requests'])
    origin = time.perf_counter()
    records = []
    tasks = []
    expected = {}
    with (directory / 'warmup_requests.jsonl').open('w') as sink:
        async def produce():
            '''고정 예정 시각에 warmup task를 생성합니다. 완료 후 다음 task를 만드는 방식이 아닙니다.'''
            for index, spec in enumerate(workload):
                request_id = 'warmup-' + uuid.uuid4().hex
                body = dict(model=cfg.served_model_name, prompt=spec['prompt'], add_special_tokens=False,
                            max_tokens=spec['output_tokens'], min_tokens=spec['output_tokens'],
                            ignore_eos=True, temperature=0, seed=plan_data['warmup']['seed'], n=1,
                            stream=True, stream_options={'include_usage': True}, cache_salt=request_id)
                expected[request_id] = spec
                prepared = dict(request_id=request_id, prompt_sha256=digest(spec['prompt']),
                                body=json.dumps(body, separators=(',', ':')).encode())
                remaining = origin + spec['scheduled_offset_s'] - time.perf_counter()
                if remaining > 0:
                    await asyncio.sleep(remaining)
                tasks.append(asyncio.create_task(lg.send_request(
                    session, cfg, prepared, spec['scheduled_offset_s'], origin, semaphore, sink, records)))
                await asyncio.sleep(0)
            await asyncio.gather(*tasks)
        try:
            await asyncio.wait_for(produce(), timeout=plan_data['warmup']['timeout_seconds'])
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
    errors = []
    for row in records:
        target = expected[row['request_id']]
        if (not row['success'] or row['input_tokens'] != len(target['prompt']) or
                row['output_tokens'] != target['output_tokens']):
            errors.append(row['error'] or 'warmup token length mismatch')
    report = dict(expected=len(workload), completed=len(records), errors=errors[:10],
                  workload_sha256=digest(workload), finished_at_utc=now())
    lg.write_json(directory / 'warmup_summary.json', report)
    if len(records) != len(workload) or errors:
        raise RuntimeError(f'Warmup invalid: {report}')


async def perform_case(args):
    '''선택한 서버에서 공통 warmup·서버 유휴 검증·본 측정·후처리를 수행합니다.'''
    import aiohttp
    root = Path(args.root)
    data = json.loads((root / 'plan.json').read_text())
    config = dict(data['config'])
    config['cases'] = [lg.Case(**x) for x in config['cases']]
    config['result_root'] = root
    cfg = lg.Config(**config)
    case = cfg.cases[args.index]
    directory = root / case.name
    directory.mkdir(exist_ok=True)
    (directory / 'worker.pid').write_text(str(os.getpid()))
    case_started = time.monotonic()
    phase_started = case_started
    case_label = f'[{args.index + 1}/{len(cfg.cases)}] {case.name}'
    status = dict(case=case.name, index=args.index, status='preparing', events=[],
                  started_at_utc=now(), warmup_spec_sha256=data['warmup_spec_sha256'])
    state = {'phase': 'readiness', 'cancel_requested': False}
    trace = aiohttp.TraceConfig()
    async def on_headers_sent(_session, context, _params):
        '''실제 client header 전송 시각을 기존 요청 기록에 연결합니다.'''
        if context.trace_request_ctx and 'row' in context.trace_request_ctx:
            ctx = context.trace_request_ctx
            ctx['row']['headers_sent_offset_s'] = time.perf_counter() - ctx['origin']
    trace.on_request_headers_sent.append(on_headers_sent)
    headers = {'Authorization': 'Bearer ' + os.environ['OPENAI_API_KEY']} if os.getenv('OPENAI_API_KEY') else {}
    result = None
    loop = asyncio.get_running_loop()
    owner = asyncio.current_task()
    def request_cancel():
        # 반복 신호가 요청 정리와 측정 종료 기록을 다시 취소하지 않게 합니다.
        if not state['cancel_requested']:
            state['cancel_requested'] = True
            owner.cancel()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, request_cancel)
    def record_measurement(values):
        '''loadgen이 알려 준 실제 측정 경계를 즉시 보존합니다.'''
        status.update(values)
        status['status'] = 'running'
        lg.write_json(directory / 'status.json', status)
        summary(args)
    def event(phase):
        '''상태 전환 시각을 즉시 파일에 기록합니다.'''
        nonlocal phase_started
        current = time.monotonic()
        previous = (f" prev_phase={state['phase']} prev_elapsed={current - phase_started:.1f}s"
                    if status['events'] else '')
        state['phase'] = phase
        phase_started = current
        status['events'].append(dict(phase=phase, at_utc=now(),
                                     case_elapsed_seconds=round(current - case_started, 3)))
        lg.write_json(directory / 'status.json', status)
        print(f'[{lg.log_timestamp()}] {case_label}: {phase} '
              f'case_elapsed={current - case_started:.1f}s{previous}', flush=True)
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0), headers=headers,
                                    timeout=aiohttp.ClientTimeout(total=cfg.request_timeout),
                                    trace_configs=[trace]) as session:
        with (directory / 'idle_checks.jsonl').open('w') as idle_log:
            try:
                event('readiness')
                summary(args)
                await wait_ready(session, cfg, data)
                pool, server_info = await lg.prepare_server(session, cfg)
                if not (root / 'server-info.json').exists():
                    lg.write_json(root / 'server-info.json', server_info)
                event('initial_idle')
                await wait_idle(session, cfg, data, idle_log, state['phase'])
                baseline_successes = success_counter(await metrics(session, cfg))
                if baseline_successes is None:
                    # 첫 성공 전에는 label이 있는 counter 표본이 아직 없을 수 있습니다.
                    # warmup 이후에는 wait_idle이 실제 counter와 증가분을 반드시 확인합니다.
                    baseline_successes = 0
                status['request_success_baseline'] = baseline_successes
                workload = common_warmup(data, pool)
                common = dict(workload=workload, workload_sha256=digest(workload),
                              token_pool_sha256=digest(pool), spec_sha256=data['warmup_spec_sha256'])
                common_path = root / 'common_warmup.json'
                if common_path.exists():
                    saved = json.loads(common_path.read_text())
                    if saved['workload_sha256'] != common['workload_sha256'] or saved['token_pool_sha256'] != common['token_pool_sha256']:
                        raise RuntimeError('Server tokenizer/common warmup changed between cases')
                    workload = saved['workload']
                else:
                    lg.write_json(common_path, common)
                status['warmup_workload_sha256'] = common['workload_sha256']
                event('common_warmup')
                await run_warmup(session, cfg, data, workload, directory)
                event('after_warmup_idle')
                warmup_target = baseline_successes + len(workload)
                await wait_idle(session, cfg, data, idle_log, state['phase'], min_successes=warmup_target)
                event('baseline_settle')
                await asyncio.sleep(data['baseline_settle_seconds'])
                await wait_idle(session, cfg, data, idle_log, state['phase'], min_successes=warmup_target)
                # 이 스냅샷과 측정 완료 후 스냅샷의 counter 차분으로 warmup을 제외할 수 있습니다.
                (directory / 'metrics_before.prom').write_text(await metrics(session, cfg))
                event('measurement_setup_and_run')
                result = await lg.run_case(
                    session, cfg, case, pool, directory,
                    progress_interval=data.get('progress_interval_seconds', 10),
                    on_measurement=record_measurement)
                status.update({k: v for k, v in result.items() if k.startswith('measurement_')})
                status['measurement_status'] = result['status']
                event('after_measurement_idle')
                await wait_idle(session, cfg, data, idle_log, state['phase'],
                                min_successes=warmup_target + result['completed'])
                (directory / 'metrics_after.prom').write_text(await metrics(session, cfg))
                if result['status'] != 'ok':
                    raise RuntimeError(f"Measurement status={result['status']}: {result['errors_sample']}")
                status['status'] = 'ok'
            except asyncio.CancelledError:
                status.update(status='interrupted', error='worker cancelled')
            except Exception as exc:
                status.update(status='failed', error=f"{state['phase']}: {type(exc).__name__}: {exc}")
                print(f"[{lg.log_timestamp()}] {case_label}: {status['error']}",
                      file=sys.stderr, flush=True)
            finally:
                benchmark = directory / 'benchmark.json'
                if benchmark.exists():
                    result = json.loads(benchmark.read_text())
                    status.update({k: v for k, v in result.items() if k.startswith('measurement_')})
                    status['measurement_status'] = result['status']
                if status.get('measurement_status') == 'running':
                    status['measurement_status'] = status['status']
                    status.setdefault('measurement_finished_at_utc', now())
                status.update(finished_at_utc=now(),
                              elapsed_seconds=round(time.monotonic() - case_started, 3))
                lg.write_json(directory / 'status.json', status)
                summary(args)
                for sig in (signal.SIGTERM, signal.SIGINT):
                    loop.remove_signal_handler(sig)
                print(f"[{lg.log_timestamp()}] {case_label}: END status={status['status']} "
                      f"case_elapsed={status['elapsed_seconds']:.1f}s", flush=True)
    return 0 if status['status'] == 'ok' else 130 if status['status'] == 'interrupted' else 1


def cancel_case(args):
    '''트랩에서 중단한 경우 현재 케이스의 worker만 종료합니다. 다른 컨테이너는 건드리지 않습니다.'''
    root = Path(args.root)
    data = json.loads((root / 'plan.json').read_text())
    directory = root / lg.Case(**data['config']['cases'][args.index]).name
    pidfile = directory / 'worker.pid'
    if not pidfile.exists():
        return
    pid = int(pidfile.read_text())
    def owned():
        '''PID 재사용으로 다른 프로세스를 종료하지 않도록 cmdline을 확인합니다.'''
        try:
            command = Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0', b' ').decode()
            return 'case_worker.py' in command and ' case ' in command and f'--index {args.index}' in command
        except OSError:
            return False
    if owned():
        os.kill(pid, signal.SIGTERM)
        deadline = time.monotonic() + 5
        while owned() and time.monotonic() < deadline:
            time.sleep(.1)
        if owned():
            os.kill(pid, signal.SIGKILL)


def measurement_columns(values):
    '''정밀 UTC 경계와 함께 CLI용 KST 시각·측정 소요시간을 만듭니다.'''
    start = values.get('measurement_started_at_utc')
    end = values.get('measurement_finished_at_utc')
    first = datetime.fromisoformat(start) if start else None
    last = datetime.fromisoformat(end) if end else None
    kst = timezone(timedelta(hours=9))
    # 14자리 시각을 직접 써도 warmup/후처리 표본이 섞이지 않도록 안쪽으로 반올림합니다.
    lo = first.replace(microsecond=0) + timedelta(seconds=bool(first.microsecond)) if first else None
    hi = last.replace(microsecond=0) if last else None
    duration = values.get('measurement_duration_seconds')
    if duration is None and first and last:
        duration = round((last - first).total_seconds(), 6)
    if lo and hi and lo > hi:
        lo = hi = None  # 1초보다 짧은 구간은 정밀 UTC 경계를 사용합니다.
    return dict(measurement_start=lo.astimezone(kst).strftime('%Y%m%d%H%M%S') if lo else '',
                measurement_end=hi.astimezone(kst).strftime('%Y%m%d%H%M%S') if hi else '',
                measurement_duration_seconds=duration if duration is not None else '')


def summary(args):
    '''계획·진행·완료·실패 시도를 한 CSV로 모아 원자적으로 교체합니다.'''
    root = Path(args.root)
    data = json.loads((root / 'plan.json').read_text())
    fields = ['case', 'attempt', 'case_dir', 'execution_mode', 'status', 'measurement_status',
              'measurement_start', 'measurement_end', 'measurement_duration_seconds',
              'input_tokens', 'output_tokens', 'offered_rps', 'target_cv',
              'completed', 'failed', 'not_started', 'length_mismatch_count',
              'mean_ttft_ms', 'p99_ttft_ms', 'p99_tpot_estimate_ms', 'p99_inter_chunk_ms',
              'request_throughput', 'output_throughput', 'p99_all_send_lag_ms',
              'measurement_started_at_utc', 'measurement_finished_at_utc',
              'warmup_workload_sha256', 'error']
    fd, temporary = tempfile.mkstemp(prefix='.summary.', suffix='.csv', dir=root)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='') as sink:
            writer = csv.DictWriter(sink, fieldnames=fields)
            writer.writeheader()
            for spec in data['config']['cases']:
                case = lg.Case(**spec)
                directories = sorted((root / '_failed_attempts').glob(case.name + '-*'))
                for directory in [*directories, root / case.name]:
                    status_path, benchmark_path = directory / 'status.json', directory / 'benchmark.json'
                    status = json.loads(status_path.read_text()) if status_path.exists() else {}
                    b = json.loads(benchmark_path.read_text()) if benchmark_path.exists() else {}
                    values = {**status, **b}
                    row = {k: values.get(k, '') for k in fields}
                    mode = directory / 'execution_mode.txt'
                    row.update(case=case.name, attempt=directory.name, case_dir=str(directory.relative_to(root)),
                               execution_mode=mode.read_text().strip() if mode.exists() else data.get('execution_mode', ''),
                               status=status.get('status', b.get('status', 'not_started')),
                               measurement_status=b.get('status', status.get('measurement_status', 'not_started')),
                               input_tokens=case.input_tokens, output_tokens=case.output_tokens,
                               offered_rps=case.rps, target_cv=case.cv,
                               warmup_workload_sha256=status.get('warmup_workload_sha256', ''),
                               error=status.get('error', ''), **measurement_columns(values))
                    writer.writerow(row)
            sink.flush()
            os.fsync(sink.fileno())
        os.replace(temporary, root / 'summary.csv')
    finally:
        Path(temporary).unlink(missing_ok=True)


def main():
    '''호스트 계획 생성과 컨테이너 내부 case 실행을 서브커맨드로 분리합니다.'''
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest='command', required=True)
    p = commands.add_parser('plan')
    p.add_argument('--single-case', action='store_true',
                   help='Use an existing server and plan exactly one condition with one repeat')
    p.add_argument('--env-file', required=True)
    p.add_argument('--root', default='')
    p.add_argument('--bundle', required=True)
    p.add_argument('--here', required=True)
    for name in ('case', 'cancel', 'summary'):
        p = commands.add_parser(name)
        p.add_argument('--root', required=True)
        if name in ('case', 'cancel'):
            p.add_argument('--index', type=int, required=True)
    args = parser.parse_args()
    if args.command == 'plan':
        plan(args)
    elif args.command == 'case':
        return asyncio.run(perform_case(args))
    elif args.command == 'cancel':
        cancel_case(args)
    else:
        summary(args)
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (ValueError, OSError, RuntimeError) as exc:
        print(f'Runner error: {exc}', file=sys.stderr)
        raise SystemExit(2)
    except KeyboardInterrupt:
        raise SystemExit(130)
