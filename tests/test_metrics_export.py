"""측정 경계, 케이스별 지표를 합친 단일 CSV와 기존 결과 보존을 검증한다."""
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

    def sample_frame(self, stamp="2026-12-20 22:00:00"):
        return exporter.pd.DataFrame({"vllm:num_requests_running": [1]},
                                     index=exporter.pd.Index([stamp], name="time_kst"))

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
        urls = [call.args[0] for call in request.call_args_list]
        query_times = [parse_qs(urlparse(url).query)["time"][0] for url in urls]
        self.assertEqual(max(query_times), f"{(origin + 2456) / 1000:.3f}")
        self.assertTrue(all(url.startswith("http://localhost:9090/api/v1/query?") for url in urls))

    def test_batch_writes_one_csv_with_case_column_and_separate_counter_deltas(self):
        cases = ["SS-MEDIUM-SMOOTH-rep01-seed42", "LL-HIGH-BURSTY-rep01-seed42"]
        summary = self.write_summary([
            dict(case=cases[0], measurement_started_at_utc="2026-12-20T13:00:00.250000Z",
                 measurement_finished_at_utc="2026-12-20T13:00:02.750000Z",
                 status="ok", completed=1000, p99_ttft_ms=123),
            dict(case=cases[1], measurement_started_at_utc="2026-12-20T13:05:00.125000Z",
                 measurement_finished_at_utc="2026-12-20T13:05:01.875000Z",
                 status="failed", completed=800, p99_ttft_ms=456),
        ])
        original_summary = summary.read_bytes()
        first = exporter.to_ms(exporter.parse_time("20261220220000"))
        second = exporter.to_ms(exporter.parse_time("20261220220500"))

        def response(url, **kwargs):
            at_ms = round(float(parse_qs(urlparse(url).query)["time"][0]) * 1000)
            if at_ms < second:
                stamps = [first + value for value in (249, 250, 1250, 2750, 2751)]
                gauge, values = "vllm:num_requests_running", (99, 1, 2, 3, 88)
                counter = (1000, 1005, 1008, 1014, 2000)
            else:
                stamps = [second + value for value in (124, 125, 1875, 1876)]
                gauge, values = "DCGM_FI_DEV_GPU_UTIL", (99, 80, 90, 88)
                counter = (4000, 5000, 5007, 9000)
            payload = {"status": "success", "data": {"result": [
                {"metric": {"__name__": gauge},
                 "values": [[stamp / 1000, str(value)] for stamp, value in zip(stamps, values)]},
                {"metric": {"__name__": "vllm:request_success_total"},
                 "values": [[stamp / 1000, str(value)] for stamp, value in zip(stamps, counter)]},
            ]}}
            return io.BytesIO(json.dumps(payload).encode())

        with patch.object(exporter, "urlopen", side_effect=response) as request:
            self.assertEqual(exporter.main(["--csv", str(summary)]), 0)
        out = self.root / "metrics_all.csv"
        with out.open(newline="") as source:
            reader = csv.DictReader(source)
            rows = list(reader)
            columns = reader.fieldnames
        self.assertEqual(columns[:2], ["case", "time_kst"])
        self.assertEqual(set(columns[2:]), {"vllm:num_requests_running", "DCGM_FI_DEV_GPU_UTIL",
                                           "vllm:request_success_total:rate"})
        self.assertEqual([row["case"] for row in rows], [cases[0]] * 3 + [cases[1]] * 2)
        self.assertEqual([row["time_kst"] for row in rows], [
            "2026-12-20 22:00:00", "2026-12-20 22:00:01", "2026-12-20 22:00:02",
            "2026-12-20 22:05:00", "2026-12-20 22:05:01",
        ])
        self.assertEqual([row["DCGM_FI_DEV_GPU_UTIL"] for row in rows[:3]], [""] * 3)
        self.assertEqual([row["vllm:num_requests_running"] for row in rows[3:]], [""] * 2)
        rate = "vllm:request_success_total:rate"
        self.assertEqual(rows[0][rate], "")
        self.assertEqual(rows[3][rate], "")
        self.assertEqual([float(rows[index][rate]) for index in (1, 2, 4)], [3, 4, 4])
        self.assertEqual(request.call_count, 2)
        self.assertEqual(summary.read_bytes(), original_summary)
        self.assertEqual({path.name for path in self.root.iterdir()}, {"summary.csv", "metrics_all.csv"})

    def test_batch_prefers_utc_and_preserves_interrupted_retries(self):
        row = dict(case="SS-MEDIUM-SMOOTH-rep01-seed42", status="failed",
                   measurement_status="interrupted", measurement_start="20261220220001",
                   measurement_end="20261220220002",
                   measurement_started_at_utc="2026-12-20T13:00:00.123456Z",
                   measurement_finished_at_utc="2026-12-20T13:00:02.456789Z")
        archived = {**row, "attempt": row["case"] + "-old", "case_dir": "_failed_attempts/old"}
        current = {**row, "status": "ok", "measurement_status": "ok",
                   "measurement_started_at_utc": "2026-12-20T13:10:00.123456Z",
                   "measurement_finished_at_utc": "2026-12-20T13:10:02.456789Z"}
        summary = self.write_summary([archived, current])
        with patch.object(exporter, "read_range", side_effect=[self.sample_frame(),
                          self.sample_frame("2026-12-20 22:10:00")]) as read:
            result = exporter.main(["--csv", str(summary)])
        self.assertEqual(result, 0)
        self.assertEqual(read.call_count, 2)
        _, start, end = read.call_args_list[0].args
        self.assertEqual(start, exporter.parse_time(row["measurement_started_at_utc"]))
        self.assertEqual(end, exporter.parse_time(row["measurement_finished_at_utc"]))
        self.assertEqual(read.call_args_list[1].args[1], exporter.parse_time(current["measurement_started_at_utc"]))
        with (self.root / "metrics_all.csv").open(newline="") as source:
            reader = csv.DictReader(source)
            rows = list(reader)
            self.assertEqual(reader.fieldnames, ["case", "time_kst", "vllm:num_requests_running"])
        self.assertEqual([entry["case"] for entry in rows], [row["case"], row["case"]])
        self.assertEqual([entry["time_kst"] for entry in rows], ["2026-12-20 22:00:00", "2026-12-20 22:10:00"])

    def test_compact_csv_and_custom_destination(self):
        summary = self.write_summary([dict(case="MM", measurement_start="20261218235800",
                                          measurement_end="20261219000600")])
        destination = self.root / "custom" / "combined.csv"
        with patch.object(exporter, "read_range", return_value=self.sample_frame("2026-12-18 23:58:00")) as read:
            self.assertEqual(exporter.main(["--csv", str(summary), "--out", str(destination)]), 0)
        _, start, end = read.call_args.args
        self.assertEqual(start.isoformat(), "2026-12-18T14:58:00+00:00")
        self.assertEqual(end.isoformat(), "2026-12-18T15:06:00+00:00")
        self.assertTrue(destination.is_file())
        self.assertFalse((self.root / "metrics_all.csv").exists())
        with destination.open(newline="") as source:
            self.assertEqual(next(csv.DictReader(source))["case"], "MM")

    def test_batch_skips_unstarted_and_incomplete_utc(self):
        summary = self.write_summary([
            dict(case="warmup", status="failed"),
            dict(case="running", measurement_status="running",
                 measurement_started_at_utc="2026-12-20T13:00:00Z",
                 measurement_finished_at_utc="", measurement_start="20261220220000",
                 measurement_end="20261220221000"),
        ])
        with patch.object(exporter, "read_range") as read:
            self.assertEqual(exporter.main(["--csv", str(summary)]), 0)
        read.assert_not_called()
        self.assertFalse((self.root / "metrics_all.csv").exists())
        self.assertIn("SKIP warmup", self.stderr.getvalue())
        self.assertIn("SKIP running", self.stderr.getvalue())

    def test_batch_saves_partial_success_after_bad_time_and_fetch_error(self):
        row = dict(case="good", measurement_start="20261220220000", measurement_end="20261220221000")
        summary = self.write_summary([
            {**row, "case": "bad-time", "measurement_start": "invalid"},
            {**row, "case": "unavailable"},
            row,
        ])
        with patch.object(exporter, "read_range", side_effect=[OSError("Prometheus unavailable"), self.sample_frame()]) as read:
            self.assertEqual(exporter.main(["--csv", str(summary)]), 1)
        self.assertEqual(read.call_count, 2)
        with (self.root / "metrics_all.csv").open(newline="") as source:
            rows = list(csv.DictReader(source))
        self.assertEqual([entry["case"] for entry in rows], ["good"])
        self.assertIn("성공 1, 건너뜀 0, 실패 2", self.stdout.getvalue())

    def test_existing_output_preserved_without_query(self):
        out = self.root / "already.csv"
        out.write_text("original result\n")
        default = self.root / "metrics_all.csv"
        default.write_text("original batch result\n")
        summary = self.write_summary([dict(case="MM", measurement_start="20261220220000",
                                          measurement_end="20261220221000")])
        for args in (["--start", "20261220220000", "--end", "20261220221000", "--out", str(out)],
                     ["--csv", str(summary), "--out", str(out)], ["--csv", str(summary)]):
            with self.subTest(args=args), patch.object(exporter, "fetch_all") as fetch, self.assertRaises(FileExistsError):
                exporter.main(args)
            fetch.assert_not_called()
        self.assertEqual(out.read_text(), "original result\n")
        self.assertEqual(default.read_text(), "original batch result\n")

    def test_mixed_and_missing_cli_inputs_rejected(self):
        for args in ([], ["--start", "20261220220000"],
                     ["--csv", "summary.csv", "--start", "20261220220000"],
                     ["--csv", "summary.csv", "--end", "20261220221000"],
                     ["--csv", "summary.csv", "--out-dir", "output"],
                     ["--start", "20261220220000", "--end", "20261220221000", "--out-dir", "output"]):
            with self.subTest(args=args), patch.object(exporter, "fetch_all") as fetch, self.assertRaises(SystemExit) as raised:
                exporter.main(args)
            self.assertEqual(raised.exception.code, 2)
            fetch.assert_not_called()

    def test_missing_csv_columns_rejected(self):
        summary = self.write_summary([dict(case="MM", status="ok")])
        with self.assertRaisesRegex(ValueError, "측정 시작/종료"):
            exporter.main(["--csv", str(summary)])

    def test_empty_prometheus_ranges_do_not_create_files(self):
        out = self.root / "empty.csv"
        with patch.object(exporter, "query", return_value=[]), self.assertRaisesRegex(ValueError, "샘플이 없습니다"):
            exporter.main(["--start", "20261220220000", "--end", "20261220221000", "--out", str(out)])
        self.assertFalse(out.exists())
        summary = self.write_summary([dict(case="MM", measurement_start="20261220220000",
                                          measurement_end="20261220221000")])
        with patch.object(exporter, "query", return_value=[]):
            self.assertEqual(exporter.main(["--csv", str(summary)]), 1)
        self.assertFalse((self.root / "metrics_all.csv").exists())


if __name__ == "__main__":
    unittest.main()
