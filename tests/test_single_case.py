"""단일 조건 계획과 외부 서버를 보존하는 실행 경로의 회귀 검사."""
import asyncio
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import AsyncMock, patch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
import case_worker as worker


class SingleCaseTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.config = self.directory / 'matrix.env'
        self.config.write_text('RUN_MODE=matrix\nREPEATS=3\nINPUT_CLASS=ALL\n'
                               'OUTPUT_CLASS=ALL\nRATE_LEVEL=ALL\nBURST_LEVEL=ALL\n')
        self.docker = self.directory / 'docker_mock'
        self.docker.write_text('''#!/usr/bin/env python3
import json, os, sys
from pathlib import Path
args = sys.argv[1:]
with open(os.environ['MOCK_LOG'], 'a') as out:
    out.write(json.dumps(args) + '\\n')
if args[:2] == ['image', 'inspect']:
    print('mock-image-id')
elif args[0] == 'run':
    print('mock-loadgen')
elif args[0] == 'exec' and 'case' in args:
    root = Path(os.environ['RESULT_DIR']) / os.environ['RUN_ID']
    data = json.loads((root / 'plan.json').read_text())
    assert len(data['config']['cases']) == 1
    case = data['config']['cases'][0]
    name = (f"{case['input_class']}{case['output_class']}-{case['rate_level']}-"
            f"{case['burst_level']}-rep{case['repeat']:02d}-seed{case['seed']}")
    code = int(os.environ.get('MOCK_CASE_EXIT', '0'))
    (root / name / 'status.json').write_text(json.dumps(
        dict(status='ok' if code == 0 else 'failed')))
    sys.exit(code)
''')
        self.docker.chmod(0o700)
        self.environment = dict(PATH=os.environ['PATH'], PYTHONDONTWRITEBYTECODE='1',
                                RESULT_DIR=str(self.directory / 'results'), RUN_ID='test-run',
                                DOCKER_BIN=str(self.docker), MOCK_LOG=str(self.directory / 'docker.jsonl'),
                                MODEL_DIR=str(self.directory / 'missing-model'), KEEP_LOADGEN='0')

    def run_script(self, args=(), *, script='run_one_exp.sh', **environment):
        return subprocess.run(['bash', str(PROJECT / script), str(self.config), *args],
                              cwd=self.directory, env={**self.environment, **environment},
                              text=True, capture_output=True, timeout=15)

    def plan(self):
        return json.loads((Path(self.environment['RESULT_DIR']) / 'test-run' / 'plan.json').read_text())

    def calls(self):
        log = Path(self.environment['MOCK_LOG'])
        return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []

    def test_single_dry_run_overrides_matrix_and_repeats(self):
        result = self.run_script(['L', 'S', 'HIGH', 'BURSTY'], DRY_RUN='1', REPEATS='7')
        self.assertEqual(result.returncode, 0, result.stderr)
        data = self.plan()
        self.assertEqual(data['execution_mode'], 'existing_server_single')
        self.assertEqual(len(data['config']['cases']), 1)
        case = data['config']['cases'][0]
        self.assertEqual((case['input_class'], case['output_class'], case['rate_level'],
                          case['burst_level'], case['repeat']), ('L', 'S', 'HIGH', 'BURSTY', 1))
        self.assertEqual(self.calls(), [])

    def test_environment_selection(self):
        result = self.run_script(DRY_RUN='1', INPUT_CLASS='S', OUTPUT_CLASS='L',
                                 RATE_LEVEL='LOW', BURST_LEVEL='POISSON')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.plan()['config']['cases'][0]['input_class'], 'S')

    def test_config_file_selection(self):
        self.config.write_text('RUN_MODE=matrix\nREPEATS=5\nINPUT_CLASS=M\n'
                               'OUTPUT_CLASS=S\nRATE_LEVEL=MEDIUM\nBURST_LEVEL=SMOOTH\n')
        result = self.run_script(DRY_RUN='1')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(self.plan()['config']['cases']), 1)

    def test_matrix_selection_rejected_before_docker_or_results(self):
        result = self.run_script(DRY_RUN='0')
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn('single mode requires exactly one value', result.stderr)
        self.assertFalse(Path(self.environment['RESULT_DIR']).exists())
        self.assertEqual(self.calls(), [])

    def test_invalid_and_multiple_selection_rejected(self):
        for selection in ('S,L', 'invalid'):
            with self.subTest(selection=selection):
                result = self.run_script([selection, 'S', 'HIGH', 'BURSTY'], DRY_RUN='1')
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertEqual(self.calls(), [])

    def test_partial_arguments_rejected(self):
        result = self.run_script(['L', 'S'], DRY_RUN='1')
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(self.calls(), [])

    def test_whole_matrix_remains_81_conditions(self):
        result = self.run_script(script='run_whole_exp.sh', DRY_RUN='1', REPEATS='1')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.plan()['execution_mode'], 'fresh_server_per_case')
        self.assertEqual(len(self.plan()['config']['cases']), 81)
        self.assertEqual(self.calls(), [])

    def test_existing_server_untouched_and_only_one_worker(self):
        result = self.run_script(['M', 'M', 'MEDIUM', 'POISSON'], DRY_RUN='0')
        self.assertEqual(result.returncode, 0, result.stderr)
        calls = self.calls()
        self.assertEqual(sum(call[0] == 'run' for call in calls), 1)
        self.assertEqual(sum(call[0] == 'exec' and 'case' in call for call in calls), 1)
        self.assertFalse(any(call[0] in ('stop', 'inspect') for call in calls))
        self.assertEqual([call for call in calls if call[0] == 'rm'], [['rm', '-f', 'mock-loadgen']])
        self.assertFalse(any('--gpus' in call for call in calls))
        self.assertTrue((Path(self.environment['RESULT_DIR']) / 'test-run' / 'summary.csv').exists())

    def test_failed_and_interrupted_worker_return_code(self):
        for code in ('7', '130'):
            with self.subTest(code=code):
                result = self.run_script(['L', 'S', 'HIGH', 'BURSTY'], DRY_RUN='0',
                                         MOCK_CASE_EXIT=code, RUN_ID=f'failure-{code}')
                self.assertEqual(result.returncode, int(code), result.stderr)
        self.assertEqual(sum(call[0] == 'exec' and 'case' in call for call in self.calls()), 2)
        self.assertFalse(any(call[0] == 'stop' for call in self.calls()))

    def test_keep_loadgen(self):
        result = self.run_script(['S', 'S', 'LOW', 'SMOOTH'], DRY_RUN='0', KEEP_LOADGEN='1')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(any(call[0] == 'rm' for call in self.calls()))
        self.assertIn('docker rm -f mock-loadgen', result.stdout)

    def test_existing_run_is_not_overwritten(self):
        first = self.run_script(['S', 'S', 'LOW', 'SMOOTH'], DRY_RUN='1')
        self.assertEqual(first.returncode, 0, first.stderr)
        original = self.plan()
        second = self.run_script(['L', 'L', 'HIGH', 'BURSTY'], DRY_RUN='1')
        self.assertEqual(second.returncode, 2, second.stderr)
        self.assertEqual(self.plan(), original)

    def test_worker_completion_target_includes_existing_counter(self):
        self.check_worker_completion_target(100)

    def test_worker_accepts_uninitialized_success_counter(self):
        self.check_worker_completion_target(None)

    def check_worker_completion_target(self, initial_counter):
        result = self.run_script(['M', 'M', 'MEDIUM', 'POISSON'], DRY_RUN='1')
        self.assertEqual(result.returncode, 0, result.stderr)
        root = Path(self.environment['RESULT_DIR']) / 'test-run'
        data = self.plan()
        data['baseline_settle_seconds'] = 0
        (root / 'plan.json').write_text(json.dumps(data))

        class Session:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

        fake_aiohttp = types.SimpleNamespace(
            TraceConfig=lambda: types.SimpleNamespace(on_request_headers_sent=[]),
            TCPConnector=lambda **kwargs: None, ClientTimeout=lambda **kwargs: None,
            ClientSession=lambda **kwargs: Session())
        idle = AsyncMock()
        measurement = dict(status='ok', completed=5, measurement_started_at_utc='2026-01-01T00:00:00+00:00',
                           measurement_finished_at_utc='2026-01-01T00:00:01+00:00')
        metrics_text = ('vllm:num_requests_running 0\nvllm:num_requests_waiting 0\n'
                        if initial_counter is None else f'vllm:request_success_total {initial_counter}\n')
        with patch.dict(sys.modules, aiohttp=fake_aiohttp), \
             patch.object(worker, 'wait_ready', AsyncMock()), \
             patch.object(worker.lg, 'prepare_server', AsyncMock(return_value=([1, 2, 3], {}))), \
             patch.object(worker, 'wait_idle', idle), \
             patch.object(worker, 'run_warmup', AsyncMock()), \
             patch.object(worker.lg, 'run_case', AsyncMock(return_value=measurement)), \
             patch.object(worker, 'metrics', AsyncMock(return_value=metrics_text)), \
             contextlib.redirect_stdout(io.StringIO()):
            code = asyncio.run(worker.perform_case(types.SimpleNamespace(root=str(root), index=0)))
        self.assertEqual(code, 0)
        baseline = initial_counter or 0
        self.assertEqual([call.kwargs.get('min_successes', 0) for call in idle.await_args_list],
                         [0, baseline + 36, baseline + 36, baseline + 41])
        status = json.loads(next(root.glob('*/status.json')).read_text())
        self.assertEqual(status['request_success_baseline'], baseline)


if __name__ == '__main__':
    unittest.main()
