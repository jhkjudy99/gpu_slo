"""측정 경계, CSV 일괄 추출과 기존 결과 보존을 모의 Prometheus로 검증한다."""
import contextlib
import csv
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.parse import parse_qs, urlparse


PROJECT = Path(__file__).resolve().parents[1]
HAS_PANDAS = all(importlib.util.find_spec(name) for name in ("pandas", "numpy"))
if HAS_PANDAS:
    spec = importlib.util.spec_from_file_location("metrics_export", PROJECT / "metrics_python/getting_metrics_all.py")
    exporter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exporter)


@unittest.skipUnless(HAS_PANDAS, "metrics exporter requires pandas and numpy")
class MetricsExportTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.stdout, self.stderr = io.StringIO(), io.StringIO()
        contexts = contextlib.ExitStack()
        self.addCleanup(contexts.close)
        contexts.enter_context(contextlib.redirect_stdout(self.stdout))
        contexts.enter_context(contextlib.redirect_stderr(self.stderr))

    def write_summary(self, rows, fields=None):
        fields = fields or list(dict.fromkeys(key for row in rows for key in row))
        path = self.root / "summary.csv"
        with path.open("w", encoding="utf-8-sig", newline="") as sink:
            writer = csv.DictWriter(sink, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        return path

    def test_single_range_filters_warmup_and_trailing_samples(self):
        start, end = "2026-12-20T13:00:00.123456Z", "2026-12-20T13:00:02.456789Z"
        origin = exporter.to_ms(exporter.parse_time("20261220220000"))
        stamps = [origin + value for value in (123, 124, 1124, 2456, 2457)]
        payload = {"status": "success", "data": {"result": [
            {"metric": {"__name__": "vllm:num_requests_running"},
             "values": [[stamp / 1000, str(value)] for stamp, value in zip(stamps, (99, 1, 2, 3, 88))]},
            {"metric": {"__name__": "vllm:request_success_total"},
             "values": [[stamp / 1000, str(value)] for stamp, value in zip(stamps, (1000, 1005, 1008, 1012, 2000))]},
        ]}}
        out = self.root / "one.csv"
        # Returning samples outside every chunk exercises client-side boundary filtering too.
        with patch.object(exporter, "urlopen", side_effect=lambda *args, **kwargs: io.BytesIO(json.dumps(payload).encode())) as request:
            result = exporter.main(["--start", start, "--end", end, "--out", str(out), "--chunk", "0.02"])
        self.assertEqual(result, 0)
        with out.open(newline="") as source:
            rows = list(csv.DictReader(source))
        self.assertEqual([float(row["vllm:num_requests_running"]) for row in rows], [1, 2, 3])
        self.assertEqual(rows[0]["vllm:request_success_total:rate"], "")
        self.assertAlmostEqual(float(rows[1]["vllm:request_success_total:rate"]), 3)
        self.assertAlmostEqual(float(rows[2]["vllm:request_success_total:rate"]), 4 / 1.332)
        self.assertEqual(request.call_count, 2)
        final_query = parse_qs(urlparse(request.call_args.args[0]).query)
        self.assertEqual(final_query["time"], [f"{(origin + 2456) / 1000:.3f}"])
        self.assertIn("http://localhost:9090/api/v1/query?", request.call_args.args[0])

    def test_batch_prefers_utc_and_preserves_interrupted_retries(self):
        row = dict(case="SS-MEDIUM-SMOOTH-rep01-seed42", status="failed",
                   measurement_status="interrupted", measurement_start="20261220220001",
                   measurement_end="20261220220002",
                   measurement_started_at_utc="2026-12-20T13:00:00.123456Z",
                   measurement_finished_at_utc="2026-12-20T13:00:02.456789Z")
        archived = {**row, "attempt": row["case"] + "-old", "case_dir": "_failed_attempts/old"}
        summary = self.write_summary([archived, {**row, "status": "ok", "measurement_status": "ok"}])
        with patch.object(exporter, "export_range") as export:
            result = exporter.main(["--csv", str(summary)])
        self.assertEqual(result, 0)
        self.assertEqual(export.call_count, 2)
        _, start, end, out = export.call_args_list[0].args
        self.assertEqual(start, exporter.parse_time(row["measurement_started_at_utc"]))
        self.assertEqual(end, exporter.parse_time(row["measurement_finished_at_utc"]))
        self.assertEqual(out, self.root / "metrics_all" / (archived["attempt"] + "_1s.csv"))
        self.assertNotEqual(out, export.call_args_list[1].args[3])

    def test_compact_csv_and_custom_destination(self):
        summary = self.write_summary([dict(case="MM", measurement_start="20261218235800",
                                          measurement_end="20261219000600")])
        destination = self.root / "custom"
        with patch.object(exporter, "export_range") as export:
            self.assertEqual(exporter.main(["--csv", str(summary), "--out-dir", str(destination)]), 0)
        _, start, end, out = export.call_args.args
        self.assertEqual(start.isoformat(), "2026-12-18T14:58:00+00:00")
        self.assertEqual(end.isoformat(), "2026-12-18T15:06:00+00:00")
        self.assertEqual(out, destination / "MM_1s.csv")

    def test_batch_skips_unstarted_and_incomplete_utc(self):
        summary = self.write_summary([
            dict(case="warmup", status="failed"),
            dict(case="running", measurement_status="running",
                 measurement_started_at_utc="2026-12-20T13:00:00Z",
                 measurement_finished_at_utc="", measurement_start="20261220220000",
                 measurement_end="20261220221000"),
        ])
        with patch.object(exporter, "export_range") as export:
            self.assertEqual(exporter.main(["--csv", str(summary)]), 0)
        export.assert_not_called()
        self.assertIn("SKIP warmup", self.stderr.getvalue())
        self.assertIn("SKIP running", self.stderr.getvalue())

    def test_batch_continues_after_bad_time_path_and_fetch_error(self):
        row = dict(case="good", measurement_start="20261220220000", measurement_end="20261220221000")
        summary = self.write_summary([
            {**row, "case": "bad-time", "measurement_start": "invalid"},
            {**row, "case": "bad-path", "attempt": "../escape"},
            {**row, "case": "unavailable"},
            row,
        ])
        with patch.object(exporter, "export_range", side_effect=[OSError("Prometheus unavailable"), None]) as export:
            self.assertEqual(exporter.main(["--csv", str(summary)]), 1)
        self.assertEqual(export.call_count, 2)
        self.assertEqual(export.call_args.args[3].name, "good_1s.csv")
        self.assertIn("성공 1, 건너뜀 0, 실패 3", self.stdout.getvalue())

    def test_existing_output_preserved_without_query(self):
        out = self.root / "already.csv"
        out.write_text("original result\n")
        with patch.object(exporter, "fetch_all") as fetch, self.assertRaises(FileExistsError):
            exporter.main(["--start", "20261220220000", "--end", "20261220221000", "--out", str(out)])
        fetch.assert_not_called()
        self.assertEqual(out.read_text(), "original result\n")

    def test_mixed_and_missing_cli_inputs_rejected(self):
        for args in ([], ["--start", "20261220220000"],
                     ["--csv", "summary.csv", "--start", "20261220220000"],
                     ["--csv", "summary.csv", "--out", "one.csv"],
                     ["--start", "20261220220000", "--end", "20261220221000", "--out-dir", "output"]):
            with self.subTest(args=args), patch.object(exporter, "fetch_all") as fetch, self.assertRaises(SystemExit) as raised:
                exporter.main(args)
            self.assertEqual(raised.exception.code, 2)
            fetch.assert_not_called()

    def test_missing_csv_columns_rejected(self):
        summary = self.write_summary([dict(case="MM", status="ok")])
        with self.assertRaisesRegex(ValueError, "측정 시작/종료"):
            exporter.main(["--csv", str(summary)])

    def test_empty_prometheus_range_does_not_create_file(self):
        out = self.root / "empty.csv"
        with patch.object(exporter, "query", return_value=[]), self.assertRaisesRegex(ValueError, "샘플이 없습니다"):
            exporter.main(["--start", "20261220220000", "--end", "20261220221000", "--out", str(out)])
        self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
