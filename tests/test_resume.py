"""기존 서버 재개 시 소스 고정, 실패 보존과 중단 후 CSV 갱신을 검증합니다."""
import csv
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest


PROJECT = Path(__file__).resolve().parents[1]


class ResumeTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        config = self.directory / 'experiment.env'
        config.write_text('RUN_MODE=single\nINPUT_CLASS=S\nOUTPUT_CLASS=S\n'
                          'RATE_LEVEL=LOW\nBURST_LEVEL=SMOOTH\n')
        self.environment = dict(PATH=os.environ['PATH'], PYTHONDONTWRITEBYTECODE='1',
                                RESULT_DIR=str(self.directory / 'runs'), RUN_ID='resume-test',
                                DRY_RUN='1', CASE_COOLDOWN_SECONDS='0', KEEP_LOADGEN='0')
        plan = subprocess.run(
            [sys.executable, str(PROJECT / 'case_worker.py'), 'plan', '--single-case',
             '--env-file', str(config), '--bundle', str(PROJECT), '--here', str(PROJECT)],
            env=self.environment, text=True, capture_output=True, timeout=10)
        self.assertEqual(plan.returncode, 0, plan.stderr)
        self.root = Path(plan.stdout.strip())
        self.case_name = (self.root / 'cases.tsv').read_text().strip().split('\t')[1]
        (self.root / 'images.txt').write_text('loadgen_image_id=mock-image\n')
        (self.root / 'loadgen_container_id.txt').write_text('reused-loadgen\n')
        self.old_source = 'raise SystemExit("old runtime must not execute")\n'
        (self.root / 'runtime' / 'case_worker.py').write_text(self.old_source)

        self.docker = self.directory / 'docker_mock'
        self.docker.write_text('''#!/usr/bin/env python3
import json, os, sys, time
from pathlib import Path
args = sys.argv[1:]
root = Path(os.environ['MOCK_ROOT'])
with open(os.environ['MOCK_LOG'], 'a') as out:
    out.write(json.dumps(args) + '\\n')
if args[0] == 'inspect':
    if 'State.Running' in args[2]:
        print('false' if os.environ.get('MOCK_CREATE') == '1' else 'true')
    else:
        print(root)
elif args[0] == 'run':
    print('new-loadgen')
elif args[0] == 'exec' and 'cancel' in args:
    (root / 'cancelled').touch()
elif args[0] == 'exec' and 'case' in args:
    script = args[3]
    assert script.startswith('/work/runtime/resume-'), script
    case_name = (root / 'cases.tsv').read_text().strip().split('\\t')[1]
    case = root / case_name
    started = '2026-12-20T13:00:00.100000+00:00'
    state = dict(case=case_name, status='running',
                 measurement_status='running', measurement_started_at_utc=started)
    (case / 'status.json').write_text(json.dumps(state))
    (root / 'worker-started').touch()
    if os.environ.get('MOCK_WAIT') == '1':
        deadline = time.monotonic() + 10
        while not (root / 'cancelled').exists() and time.monotonic() < deadline:
            time.sleep(.01)
        if not (root / 'cancelled').exists():
            sys.exit(99)
        code, result = 130, 'interrupted'
    else:
        code = int(os.environ.get('MOCK_CASE_EXIT', '0'))
        result = 'failed' if code else 'ok'
    state.update(status=result, measurement_status=result,
                 measurement_finished_at_utc='2026-12-20T13:00:02.900000+00:00',
                 measurement_duration_seconds=2.8)
    (case / 'status.json').write_text(json.dumps(state))
    (case / 'benchmark.json').write_text(json.dumps(state))
    sys.exit(code)
''')
        self.docker.chmod(0o700)
        curl = self.directory / 'curl'
        curl.write_text('#!/usr/bin/env bash\nexit 0\n')
        curl.chmod(0o700)
        self.environment.update(
            PATH=str(self.directory) + os.pathsep + os.environ['PATH'],
            DOCKER_BIN=str(self.docker), MOCK_ROOT=str(self.root),
            MOCK_LOG=str(self.directory / 'docker.jsonl'))

    def command(self):
        return ['bash', str(PROJECT / 'run_existing_exp.sh'), str(self.root), '1']

    def calls(self):
        return [json.loads(line) for line in
                (self.directory / 'docker.jsonl').read_text().splitlines()]

    def rows(self):
        with (self.root / 'summary.csv').open(newline='') as source:
            return list(csv.DictReader(source))

    def test_resume_uses_current_snapshot_and_preserves_failed_attempt(self):
        case = self.root / self.case_name
        case.mkdir()
        old = dict(case=self.case_name, status='failed',
                   measurement_started_at_utc='2026-12-19T13:00:00+00:00',
                   measurement_finished_at_utc='2026-12-19T13:00:01+00:00')
        (case / 'status.json').write_text(json.dumps(old))
        (case / 'benchmark.json').write_text(json.dumps(old))
        result = subprocess.run(self.command(), env={**self.environment, 'MOCK_CASE_EXIT': '7'},
                                text=True, capture_output=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((self.root / 'runtime' / 'case_worker.py').read_text(), self.old_source)
        runtime = (case / 'runtime_path.txt').read_text().strip()
        self.assertEqual((self.root / runtime / 'case_worker.py').read_bytes(),
                         (PROJECT / 'case_worker.py').read_bytes())
        self.assertEqual(len(list((self.root / '_failed_attempts').glob('*/status.json'))), 1)
        self.assertTrue(any(row['case'] == self.case_name and row['status'] == 'failed'
                            for row in self.rows()))
        self.assertFalse(any(call[0] in ('stop', 'rm') for call in self.calls()))

    def test_term_cancels_worker_and_writes_partial_measurement(self):
        process = subprocess.Popen(self.command(), env={**self.environment, 'MOCK_WAIT': '1',
                                                         'MOCK_CREATE': '1'},
                                   text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   start_new_session=True)
        try:
            deadline = time.monotonic() + 8
            while not (self.root / 'worker-started').exists() and process.poll() is None:
                self.assertLess(time.monotonic(), deadline, 'worker did not start')
                time.sleep(.01)
            self.assertIsNone(process.poll())
            process.send_signal(signal.SIGTERM)
            stdout, stderr = process.communicate(timeout=10)
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.communicate()
        self.assertEqual(process.returncode, 143, stdout + stderr)
        self.assertTrue((self.root / 'cancelled').exists())
        row = next(row for row in self.rows() if row['case'] == self.case_name)
        self.assertEqual(row['status'], 'interrupted')
        self.assertEqual(row['measurement_started_at_utc'], '2026-12-20T13:00:00.100000+00:00')
        self.assertEqual(row['measurement_finished_at_utc'], '2026-12-20T13:00:02.900000+00:00')
        calls = self.calls()
        self.assertTrue(any('cancel' in call for call in calls))
        self.assertIn(['rm', '-f', 'new-loadgen'], calls)
        self.assertFalse(any(call[0] == 'stop' for call in calls))


if __name__ == '__main__':
    unittest.main()
