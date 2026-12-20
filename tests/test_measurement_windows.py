"""측정 경계·중단 기록을 실제 worker/loadgen 흐름에서 검증합니다."""
import asyncio
import contextlib
import csv
from dataclasses import asdict, replace
from datetime import datetime
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import AsyncMock, patch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
import case_worker as worker


class Session:
    """HTTP 대신 정상 SSE를 반환하거나, 취소/timeout까지 응답을 보류합니다."""
    def __init__(self, *, stalled=False, entered=None):
        self.stalled = stalled
        self.entered = entered

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    def post(self, _url, *, data, **_kwargs):
        body = json.loads(data)
        session = self

        class Response:
            status = 200

            async def __aenter__(self):
                if session.entered:
                    session.entered.set()
                if session.stalled:
                    await asyncio.Event().wait()
                return self

            async def __aexit__(self, *args):
                return False

            @property
            def content(self):
                async def lines():
                    event = {'choices': [{'index': 0, 'text': 'ok', 'finish_reason': 'length'}],
                             'usage': {'prompt_tokens': len(body['prompt']),
                                       'completion_tokens': body['max_tokens']}}
                    yield ('data: ' + json.dumps(event) + '\n').encode()
                    yield b'\n'
                    yield b'data: [DONE]\n'
                    yield b'\n'
                return lines()

        return Response()


class MeasurementWindowTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        with patch.dict(os.environ, {'MODEL': 'mock-model', 'INPUT_CLASS': 'S',
                                   'OUTPUT_CLASS': 'S', 'RATE_LEVEL': 'LOW',
                                   'BURST_LEVEL': 'SMOOTH', 'NUM_PROMPTS': '1'}, clear=True):
            cfg = worker.lg.Config.from_env()
        cfg.num_warmups = 0
        cfg.timeout = 0
        config = asdict(cfg)
        config['result_root'] = str(self.root)
        self.case = cfg.cases[0]
        self.data = dict(config=config, execution_mode='existing_server_single',
                         warmup=dict(input_lengths=[1], output_lengths=[1],
                                     requests_per_pair=1, seed=42, rps=1),
                         warmup_spec_sha256='test-warmup', baseline_settle_seconds=0,
                         progress_interval_seconds=0)
        self.save_plan()

    def save_plan(self):
        (self.root / 'plan.json').write_text(json.dumps(self.data))

    def rows(self):
        with (self.root / 'summary.csv').open(newline='') as source:
            return list(csv.DictReader(source))

    @contextlib.contextmanager
    def mocked_server(self, session=None, *, warmup=None, idle=None, server_info=None):
        session = session or Session()
        aiohttp = types.SimpleNamespace(
            TraceConfig=lambda: types.SimpleNamespace(on_request_headers_sent=[]),
            TCPConnector=lambda **_kwargs: None, ClientTimeout=lambda **_kwargs: None,
            ClientSession=lambda **_kwargs: session)
        with contextlib.ExitStack() as stack:
            stack.enter_context(patch.dict(sys.modules, aiohttp=aiohttp))
            stack.enter_context(patch.object(worker, 'wait_ready', AsyncMock()))
            stack.enter_context(patch.object(worker.lg, 'prepare_server', AsyncMock(
                return_value=([1, 2, 3], server_info or {'data': [{'id': 'mock-model'}]}))))
            stack.enter_context(patch.object(worker, 'wait_idle', idle or AsyncMock()))
            stack.enter_context(patch.object(worker, 'run_warmup', warmup or AsyncMock()))
            stack.enter_context(patch.object(worker, 'metrics', AsyncMock(return_value=(
                'vllm:num_requests_running 0\nvllm:num_requests_waiting 0\n'
                'vllm:request_success_total 100\n'))))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
            yield

    async def run_worker(self, index=0):
        return await worker.perform_case(types.SimpleNamespace(root=str(self.root), index=index))

    def assert_closed_interval(self, row):
        start = datetime.fromisoformat(row['measurement_started_at_utc'])
        end = datetime.fromisoformat(row['measurement_finished_at_utc'])
        self.assertGreaterEqual(end, start)
        self.assertAlmostEqual(float(row['measurement_duration_seconds']),
                               (end - start).total_seconds(), delta=0.002)

    def test_success_excludes_warmup_and_prompt_preparation(self):
        preparation = {}
        build_requests = worker.lg.build_requests

        def prepare(*args):
            requests = build_requests(*args)
            preparation['done'] = datetime.fromisoformat(worker.now())
            return requests

        with self.mocked_server(), patch.object(worker.lg, 'build_requests', side_effect=prepare):
            code = asyncio.run(self.run_worker())
        row = self.rows()[0]
        self.assertEqual(code, 0)
        self.assertEqual((row['status'], row['measurement_status']), ('ok', 'ok'))
        self.assertGreaterEqual(datetime.fromisoformat(row['measurement_started_at_utc']),
                                preparation['done'])
        self.assert_closed_interval(row)
        directory = self.root / self.case.name
        self.assertTrue((self.root / 'server-info.json').exists())
        for name in ('server-info.json', 'metrics_all.jsonl', 'metrics_measurement.jsonl'):
            self.assertFalse((directory / name).exists(), name)
        self.assertTrue((directory / 'metrics_before.prom').exists())
        self.assertTrue((directory / 'metrics_after.prom').exists())

    def test_cancellation_persists_started_row_then_closes_interval(self):
        async def scenario():
            entered = asyncio.Event()
            with self.mocked_server(Session(stalled=True, entered=entered)):
                task = asyncio.create_task(self.run_worker())
                try:
                    await asyncio.wait_for(entered.wait(), timeout=2)
                    row = self.rows()[0]
                    self.assertEqual(row['measurement_status'], 'running')
                    self.assertTrue(row['measurement_started_at_utc'])
                    self.assertEqual(row['measurement_finished_at_utc'], '')
                finally:
                    task.cancel()
                return await task

        self.assertEqual(asyncio.run(scenario()), 130)
        row = self.rows()[0]
        self.assertEqual((row['status'], row['measurement_status']), ('interrupted', 'interrupted'))
        self.assert_closed_interval(row)
        with (self.root / self.case.name / 'requests.jsonl').open() as source:
            request = json.loads(source.readline())
        self.assertFalse(request['success'])
        self.assertIn('cancelled', request['error'])

    def test_timeout_retains_partial_measurement(self):
        self.data['config']['timeout'] = 0.01
        self.save_plan()
        with self.mocked_server(Session(stalled=True)):
            code = asyncio.run(self.run_worker())
        row = self.rows()[0]
        self.assertEqual(code, 1)
        self.assertEqual(row['measurement_status'], 'timeout')
        self.assert_closed_interval(row)

    def test_unexpected_measurement_error_keeps_end_time(self):
        with self.mocked_server(), patch.object(worker.lg, 'send_request', AsyncMock(
                side_effect=RuntimeError('injected measurement failure'))):
            code = asyncio.run(self.run_worker())
        row = self.rows()[0]
        self.assertEqual(code, 1)
        self.assertEqual((row['status'], row['measurement_status']), ('failed', 'failed'))
        self.assert_closed_interval(row)

    def test_warmup_failure_has_no_measurement_window(self):
        with self.mocked_server(warmup=AsyncMock(side_effect=RuntimeError('warmup failed'))):
            code = asyncio.run(self.run_worker())
        row = self.rows()[0]
        self.assertEqual(code, 1)
        self.assertEqual(row['status'], 'failed')
        for field in ('measurement_started_at_utc', 'measurement_finished_at_utc',
                      'measurement_start', 'measurement_end', 'measurement_duration_seconds'):
            self.assertEqual(row[field], '', field)

    def test_post_measurement_idle_failure_keeps_successful_window(self):
        async def idle(_session, _cfg, _data, _log, phase, **_kwargs):
            if phase == 'after_measurement_idle':
                raise RuntimeError('post-idle failed')

        with self.mocked_server(idle=idle):
            code = asyncio.run(self.run_worker())
        row = self.rows()[0]
        self.assertEqual(code, 1)
        self.assertEqual((row['status'], row['measurement_status']), ('failed', 'ok'))
        self.assert_closed_interval(row)
        benchmark = json.loads((self.root / self.case.name / 'benchmark.json').read_text())
        self.assertEqual(row['measurement_finished_at_utc'], benchmark['measurement_finished_at_utc'])

    def test_two_cases_keep_one_root_server_info_and_both_rows(self):
        other = replace(self.case, repeat=2, seed=self.case.seed + 1)
        self.data['config']['cases'].append(asdict(other))
        self.save_plan()
        first_info = {'data': [{'id': 'mock-model', 'created': 1}]}
        with self.mocked_server(server_info=first_info):
            self.assertEqual(asyncio.run(self.run_worker()), 0)
        with self.mocked_server(server_info={'data': [{'id': 'mock-model', 'created': 2}]}):
            self.assertEqual(asyncio.run(self.run_worker(1)), 0)
        self.assertEqual(json.loads((self.root / 'server-info.json').read_text()), first_info)
        self.assertEqual([row['case'] for row in self.rows()], [self.case.name, other.name])
        self.assertEqual(list(self.root.glob('*/server-info.json')), [])

    def test_summary_rounds_compact_bounds_inward_and_keeps_incomplete_rows(self):
        other = replace(self.case, repeat=2, seed=self.case.seed + 1)
        self.data['config']['cases'].append(asdict(other))
        self.save_plan()
        directory = self.root / self.case.name
        directory.mkdir()
        (directory / 'status.json').write_text(json.dumps(dict(status='ok')))
        (directory / 'benchmark.json').write_text(json.dumps(dict(
            status='ok', measurement_started_at_utc='2026-12-19T14:58:00.250000+00:00',
            measurement_finished_at_utc='2026-12-19T15:06:00.750000+00:00')))
        pending = self.root / other.name
        pending.mkdir()
        (pending / 'status.json').write_text(json.dumps(dict(
            status='preparing', measurement_status='running',
            measurement_started_at_utc='2026-12-19T15:07:00.250000+00:00')))
        worker.summary(types.SimpleNamespace(root=str(self.root)))
        complete, running = self.rows()
        self.assertEqual(complete['measurement_start'], '20261219235801')
        self.assertEqual(complete['measurement_end'], '20261220000600')
        self.assert_closed_interval(complete)
        self.assertEqual(running['measurement_status'], 'running')
        self.assertTrue(running['measurement_started_at_utc'])
        self.assertEqual(running['measurement_finished_at_utc'], '')
        self.assertEqual(running['measurement_end'], '')

    def test_summary_keeps_archived_failed_measurement_after_retry(self):
        with self.mocked_server(Session(stalled=True)):
            self.data['config']['timeout'] = 0.01
            self.save_plan()
            self.assertEqual(asyncio.run(self.run_worker()), 1)
        directory = self.root / self.case.name
        archive = self.root / '_failed_attempts' / (self.case.name + '-12345')
        archive.parent.mkdir()
        directory.rename(archive)
        self.data['config']['timeout'] = 0
        self.save_plan()
        with self.mocked_server():
            self.assertEqual(asyncio.run(self.run_worker()), 0)
        rows = self.rows()
        self.assertEqual(len(rows), 2)
        self.assertEqual({row['measurement_status'] for row in rows}, {'ok', 'timeout'})
        self.assertEqual({row['case'] for row in rows}, {self.case.name})
        self.assertEqual({row['case_dir'] for row in rows},
                         {self.case.name, f'_failed_attempts/{archive.name}'})
        self.assertEqual(len({row['attempt'] for row in rows}), 2)


if __name__ == '__main__':
    unittest.main()
