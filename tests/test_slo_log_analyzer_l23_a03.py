import json
import unittest

from repo_ready.slo_log_analyzer_l23_a03 import (
    PAGE_BURN_RATE,
    SEVERITY_PAGE,
    SEVERITY_TICKET,
    TICKET_BURN_RATE,
    LogAnalyzer,
    evaluate_alerts,
    parse_record,
    render_json,
    render_markdown,
)
from repo_ready.slo_windows_l23_a03 import (
    SlidingWindowTracker,
    WindowStats,
    burn_rate,
    nearest_rank,
)


def _line(ts, latency=10.0, status=200, service="api", route="/x"):
    return json.dumps(
        {"service": service, "route": route, "ts": ts, "latency_ms": latency, "status": status}
    )


def _stats(short, medium, long):
    def make(name, rate):
        return WindowStats(name, 1, 1, 0, 1.0, 1.0, 1.0, rate)

    return [make("5m", short), make("1h", medium), make("6h", long)]


class TestNearestRank(unittest.TestCase):
    def test_exact_ranks(self):
        values = [float(v) for v in range(1, 11)]
        self.assertEqual(nearest_rank(values, 50), 5.0)
        self.assertEqual(nearest_rank(values, 95), 10.0)
        self.assertEqual(nearest_rank(values, 99), 10.0)
        self.assertEqual(nearest_rank(values, 10), 1.0)

    def test_single_value(self):
        self.assertEqual(nearest_rank([7.0], 99), 7.0)

    def test_empty_returns_none(self):
        self.assertIsNone(nearest_rank([], 50))

    def test_invalid_percentile(self):
        with self.assertRaises(ValueError):
            nearest_rank([1.0], 0)
        with self.assertRaises(ValueError):
            nearest_rank([1.0], 101)


class TestBurnRate(unittest.TestCase):
    def test_exact_value(self):
        self.assertAlmostEqual(burn_rate(1, 100, 0.99), 1.0)
        self.assertAlmostEqual(burn_rate(10, 100, 0.99), 10.0)

    def test_zero_traffic_is_zero(self):
        self.assertEqual(burn_rate(0, 0, 0.999), 0.0)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            burn_rate(0, 0, 1.0)
        with self.assertRaises(ValueError):
            burn_rate(2, 1, 0.99)
        with self.assertRaises(ValueError):
            burn_rate(-1, 5, 0.99)


class TestTracker(unittest.TestCase):
    def test_windows_and_percentiles(self):
        tracker = SlidingWindowTracker(slo_target=0.99)
        for i in range(100):
            tracker.add(1000.0 + i, float(i + 1), i < 2)
        stats = {s.window: s for s in tracker.snapshot(1099.0)}
        self.assertEqual(stats["5m"].total, 100)
        self.assertEqual(stats["5m"].errors, 2)
        self.assertEqual(stats["5m"].p50_ms, 50.0)
        self.assertEqual(stats["5m"].p95_ms, 95.0)
        self.assertEqual(stats["5m"].p99_ms, 99.0)
        self.assertAlmostEqual(stats["5m"].burn_rate, 2.0)

    def test_window_boundary_is_half_open(self):
        tracker = SlidingWindowTracker(slo_target=0.99)
        tracker.add(0.0, 1.0, False)
        tracker.add(300.0, 1.0, False)
        stats = {s.window: s for s in tracker.snapshot(300.0)}
        self.assertEqual(stats["5m"].total, 1)
        self.assertEqual(stats["1h"].total, 2)

    def test_out_of_order_within_lateness_accepted(self):
        tracker = SlidingWindowTracker(slo_target=0.99, lateness_seconds=30)
        self.assertTrue(tracker.add(100.0, 1.0, False))
        self.assertTrue(tracker.add(200.0, 1.0, False))
        self.assertTrue(tracker.add(180.0, 5.0, True))
        stats = {s.window: s for s in tracker.snapshot(200.0)}
        self.assertEqual(stats["5m"].total, 3)
        self.assertEqual(stats["5m"].errors, 1)
        self.assertEqual(stats["5m"].p99_ms, 5.0)

    def test_beyond_lateness_dropped(self):
        tracker = SlidingWindowTracker(lateness_seconds=30)
        tracker.add(200.0, 1.0, False)
        self.assertFalse(tracker.add(100.0, 1.0, False))
        self.assertEqual(tracker.late_dropped, 1)
        self.assertEqual(tracker.snapshot()[0].total, 1)

    def test_empty_tracker_snapshot(self):
        stats = SlidingWindowTracker().snapshot()
        self.assertEqual([s.window for s in stats], ["5m", "1h", "6h"])
        for item in stats:
            self.assertEqual(item.total, 0)
            self.assertIsNone(item.p50_ms)
            self.assertEqual(item.burn_rate, 0.0)

    def test_invalid_values_raise(self):
        tracker = SlidingWindowTracker()
        with self.assertRaises(ValueError):
            tracker.add(float("nan"), 1.0, False)
        with self.assertRaises(ValueError):
            tracker.add(1.0, -1.0, False)
        with self.assertRaises(ValueError):
            SlidingWindowTracker(slo_target=1.5)
        with self.assertRaises(ValueError):
            SlidingWindowTracker(lateness_seconds=-1)


class TestParseRecord(unittest.TestCase):
    def test_valid_record(self):
        self.assertEqual(
            parse_record(_line(5.0, 12.5, 503)), ("api", "/x", 5.0, 12.5, True)
        )

    def test_malformed_reasons(self):
        cases = {
            "{not json": "invalid_json",
            "[1, 2]": "not_object",
            json.dumps({"route": "/x", "ts": 1, "latency_ms": 1, "status": 200}): "missing_service",
            json.dumps({"service": "", "route": "/x", "ts": 1, "latency_ms": 1, "status": 200}): "invalid_service",
            json.dumps({"service": "a", "route": "/x", "ts": "1", "latency_ms": 1, "status": 200}): "invalid_ts",
            json.dumps({"service": "a", "route": "/x", "ts": 1, "latency_ms": -1, "status": 200}): "invalid_latency_ms",
            json.dumps({"service": "a", "route": "/x", "ts": 1, "latency_ms": 1, "status": 42}): "invalid_status",
            json.dumps({"service": "a", "route": "/x", "ts": 1, "latency_ms": 1}): "missing_status",
        }
        for line, reason in cases.items():
            with self.subTest(reason=reason):
                with self.assertRaises(ValueError) as ctx:
                    parse_record(line)
                self.assertEqual(ctx.exception.reason, reason)


class TestLogAnalyzer(unittest.TestCase):
    def test_malformed_lines_counted_without_crash(self):
        analyzer = LogAnalyzer()
        lines = [_line(1.0), "garbage", "", "[]", _line(2.0, status=500)]
        accepted = analyzer.ingest_lines(lines)
        self.assertEqual(accepted, 2)
        self.assertEqual(analyzer.malformed, 2)
        self.assertEqual(analyzer.malformed_reasons, {"invalid_json": 1, "not_object": 1})

    def test_groups_per_service_and_route(self):
        analyzer = LogAnalyzer()
        analyzer.ingest_line(_line(1.0, service="b", route="/y"))
        analyzer.ingest_line(_line(1.0, service="a", route="/x"))
        report = analyzer.report(now=1.0)
        self.assertEqual(
            [(g["service"], g["route"]) for g in report["groups"]],
            [("a", "/x"), ("b", "/y")],
        )

    def test_late_events_counted(self):
        analyzer = LogAnalyzer(lateness_seconds=5)
        analyzer.ingest_line(_line(100.0))
        self.assertFalse(analyzer.ingest_line(_line(10.0)))
        self.assertEqual(analyzer.late_dropped, 1)
        self.assertEqual(analyzer.report()["late_dropped"], 1)

    def test_alert_page_and_ticket(self):
        self.assertEqual(evaluate_alerts(_stats(PAGE_BURN_RATE, PAGE_BURN_RATE, 0.0)), SEVERITY_PAGE)
        self.assertEqual(
            evaluate_alerts(_stats(0.0, TICKET_BURN_RATE, TICKET_BURN_RATE)), SEVERITY_TICKET
        )

    def test_alert_thresholds_are_inclusive_and_strict_below(self):
        just_below = PAGE_BURN_RATE - 0.01
        self.assertEqual(
            evaluate_alerts(_stats(PAGE_BURN_RATE, just_below, TICKET_BURN_RATE)), SEVERITY_TICKET
        )
        self.assertIsNone(evaluate_alerts(_stats(just_below, just_below, TICKET_BURN_RATE - 0.01)))

    def test_zero_traffic_no_alert(self):
        analyzer = LogAnalyzer()
        self.assertEqual(analyzer.report()["groups"], [])
        self.assertIsNone(evaluate_alerts(SlidingWindowTracker().snapshot()))

    def test_evaluate_requires_windows(self):
        with self.assertRaises(ValueError):
            evaluate_alerts([WindowStats("5m", 300, 0, 0, None, None, None, 0.0)])

    def test_report_and_digest_are_deterministic(self):
        def build():
            analyzer = LogAnalyzer(slo_target=0.99)
            lines = [_line(float(i), status=500 if i % 2 else 200, service="svc") for i in range(20)]
            analyzer.ingest_lines(lines)
            analyzer.ingest_line("bad")
            report = analyzer.report(now=19.0)
            return render_json(report), render_markdown(report)

        first = build()
        second = build()
        self.assertEqual(first, second)
        payload = json.loads(first[0])
        self.assertEqual(payload["accepted"], 20)
        self.assertEqual(payload["malformed"], 1)
        self.assertEqual(payload["groups"][0]["windows"][0]["errors"], 10)
        self.assertEqual(payload["groups"][0]["severity"], SEVERITY_PAGE)
        self.assertIn("[PAGE] svc /x", first[1])
        self.assertIn("Malformed lines: 1", first[1])

    def test_digest_without_alerts(self):
        analyzer = LogAnalyzer()
        analyzer.ingest_line(_line(1.0))
        text = render_markdown(analyzer.report(now=1.0))
        self.assertIn("No burn-rate alerts.", text)


if __name__ == "__main__":
    unittest.main()
