import json
import unittest

from repo_ready.slo_log_analyzer_l23_a03 import (
    SEVERITY_OK,
    SEVERITY_PAGE,
    SEVERITY_TICKET,
    LogAnalyzer,
    evaluate_alert,
    render_json,
    render_markdown,
)
from repo_ready.slo_windows_l23_a03 import (
    SlidingWindowAggregator,
    burn_rate,
    nearest_rank,
)


def _line(ts, service="api", route="/a", latency=10, status=200):
    return json.dumps(
        {"ts": ts, "service": service, "route": route, "latency_ms": latency, "status": status}
    )


class NearestRankTests(unittest.TestCase):
    def test_exact_ranks(self):
        values = [float(v) for v in range(1, 101)]
        self.assertEqual(nearest_rank(values, 50), 50.0)
        self.assertEqual(nearest_rank(values, 95), 95.0)
        self.assertEqual(nearest_rank(values, 99), 99.0)
        self.assertEqual(nearest_rank(values, 100), 100.0)

    def test_small_sample_rounds_rank_up(self):
        values = [10.0, 20.0, 30.0, 40.0]
        self.assertEqual(nearest_rank(values, 50), 20.0)
        self.assertEqual(nearest_rank(values, 95), 40.0)

    def test_empty_is_none(self):
        self.assertIsNone(nearest_rank([], 50))

    def test_invalid_percentile_raises(self):
        for bad in (0, -1, 100.5, float("nan"), True):
            with self.assertRaises(ValueError):
                nearest_rank([1.0], bad)


class BurnRateTests(unittest.TestCase):
    def test_burn_rate_value(self):
        # 1% errors against a 99.9% SLO burns the budget at 10x.
        self.assertAlmostEqual(burn_rate(0.01, 0.999), 10.0)

    def test_zero_errors_zero_burn(self):
        self.assertEqual(burn_rate(0.0, 0.999), 0.0)

    def test_invalid_inputs_raise(self):
        with self.assertRaises(ValueError):
            burn_rate(0.1, 1.0)
        with self.assertRaises(ValueError):
            burn_rate(1.5, 0.99)


class SlidingWindowTests(unittest.TestCase):
    def test_window_counts_and_percentiles(self):
        agg = SlidingWindowAggregator(slo_target=0.99)
        for i in range(100):
            agg.add(1000 + i, float(i + 1), i % 10 != 0)  # 10 errors out of 100
        stats = agg.window("5m")
        self.assertEqual(stats.requests, 100)
        self.assertEqual(stats.errors, 10)
        self.assertAlmostEqual(stats.error_rate, 0.1)
        self.assertAlmostEqual(stats.burn_rate, 10.0)
        self.assertEqual(stats.p50_ms, 50.0)
        self.assertEqual(stats.p95_ms, 95.0)
        self.assertEqual(stats.p99_ms, 99.0)

    def test_window_boundary_is_half_open(self):
        agg = SlidingWindowAggregator()
        agg.add(0, 1.0, True)
        agg.add(300, 1.0, True)
        stats = agg.window("5m", end=300)
        # start = 0 is excluded (exactly 5m old), end = 300 is included.
        self.assertEqual(stats.requests, 1)
        self.assertEqual(agg.window("5m", end=299).requests, 1)

    def test_old_events_leave_short_window(self):
        agg = SlidingWindowAggregator()
        agg.add(0, 5.0, False)
        agg.add(1000, 5.0, True)
        self.assertEqual(agg.window("5m").requests, 1)
        self.assertEqual(agg.window("5m").errors, 0)
        # 1000s old event is outside 5m but inside 1h, so 1h sees both events.
        self.assertEqual(agg.window("1h").requests, 2)
        self.assertEqual(agg.window("1h").errors, 1)

    def test_zero_traffic_window_has_no_division_error(self):
        agg = SlidingWindowAggregator()
        stats = agg.window("6h", end=5000)
        self.assertEqual(stats.requests, 0)
        self.assertEqual(stats.error_rate, 0.0)
        self.assertEqual(stats.burn_rate, 0.0)
        self.assertIsNone(stats.p50_ms)
        self.assertIsNone(stats.p99_ms)

    def test_out_of_order_within_lateness_is_kept(self):
        agg = SlidingWindowAggregator(lateness_seconds=60)
        agg.add(1000, 1.0, True)
        agg.add(990, 2.0, True)  # 10s late, inside the 60s horizon
        self.assertEqual(agg.window("5m").requests, 2)
        self.assertEqual(agg.late_dropped, 0)

    def test_out_of_order_beyond_lateness_is_dropped(self):
        agg = SlidingWindowAggregator(lateness_seconds=60)
        agg.add(1000, 1.0, True)
        self.assertFalse(agg.add(939, 2.0, True))  # 61s late
        self.assertEqual(agg.window("5m").requests, 1)
        self.assertEqual(agg.late_dropped, 1)

    def test_invalid_observation_raises(self):
        agg = SlidingWindowAggregator()
        with self.assertRaises(ValueError):
            agg.add(float("nan"), 1.0, True)
        with self.assertRaises(ValueError):
            agg.add(1.0, -1.0, True)
        with self.assertRaises(ValueError):
            agg.add(1.0, 1.0, "yes")

    def test_unknown_window_raises(self):
        with self.assertRaises(ValueError):
            SlidingWindowAggregator().window("2h")


class AlertThresholdTests(unittest.TestCase):
    def test_page_requires_both_5m_and_1h(self):
        self.assertEqual(evaluate_alert(14.4, 14.4, 0.0), SEVERITY_PAGE)
        self.assertEqual(evaluate_alert(20.0, 1.0, 0.0), SEVERITY_OK)
        self.assertEqual(evaluate_alert(14.39, 14.4, 0.0), SEVERITY_OK)

    def test_ticket_requires_both_1h_and_6h(self):
        self.assertEqual(evaluate_alert(0.0, 6.0, 6.0), SEVERITY_TICKET)
        self.assertEqual(evaluate_alert(0.0, 6.0, 5.99), SEVERITY_OK)

    def test_page_takes_precedence_over_ticket(self):
        self.assertEqual(evaluate_alert(15.0, 15.0, 15.0), SEVERITY_PAGE)

    def test_invalid_inputs_raise(self):
        with self.assertRaises(ValueError):
            evaluate_alert(-1.0, 0.0, 0.0)
        with self.assertRaises(ValueError):
            evaluate_alert(0.0, 0.0, 0.0, page_burn=0)


class LogAnalyzerTests(unittest.TestCase):
    def test_malformed_lines_are_counted_not_raised(self):
        analyzer = LogAnalyzer()
        lines = [
            _line(1000),
            "not json",
            "[1, 2]",
            json.dumps({"ts": 1, "service": "", "route": "/a", "latency_ms": 1, "status": 200}),
            json.dumps({"ts": 1, "service": "api", "route": "/a", "latency_ms": -1, "status": 200}),
            json.dumps({"ts": 1, "service": "api", "route": "/a", "latency_ms": 1, "status": True}),
            "",
            "   ",
        ]
        analyzer.ingest_lines(lines)
        self.assertEqual(analyzer.accepted, 1)
        self.assertEqual(analyzer.malformed, 5)
        self.assertEqual(analyzer.lines, 6)
        self.assertEqual(len(analyzer.errors), 5)

    def test_groups_by_service_and_route(self):
        analyzer = LogAnalyzer()
        analyzer.ingest_lines([
            _line(1000, service="web", route="/b"),
            _line(1001, service="api", route="/a"),
            _line(1002, service="api", route="/a", status=503),
        ])
        reports = analyzer.reports()
        self.assertEqual([(r.service, r.route) for r in reports], [("api", "/a"), ("web", "/b")])
        self.assertEqual(reports[0].windows["5m"].requests, 2)
        self.assertEqual(reports[0].windows["5m"].errors, 1)

    def test_status_500_is_error_and_499_is_not(self):
        analyzer = LogAnalyzer()
        analyzer.ingest_lines([_line(1, status=499), _line(2, status=500)])
        stats = analyzer.reports()[0].windows["5m"]
        self.assertEqual(stats.errors, 1)

    def test_empty_input_produces_empty_report(self):
        analyzer = LogAnalyzer()
        analyzer.ingest_lines([])
        self.assertEqual(analyzer.reports(), [])
        self.assertEqual(analyzer.summary()["accepted"], 0)

    def test_out_of_order_late_record_is_counted(self):
        analyzer = LogAnalyzer(lateness_seconds=10)
        analyzer.ingest_lines([_line(1000), _line(900)])
        self.assertEqual(analyzer.late, 1)
        self.assertEqual(analyzer.accepted, 1)

    def test_page_severity_from_error_burst(self):
        analyzer = LogAnalyzer(slo_target=0.999)
        # 50% errors over 5m and 1h -> burn 500 on both, page.
        analyzer.ingest_lines(
            _line(1000 + i, status=500 if i % 2 else 200) for i in range(100)
        )
        report = analyzer.reports(end=1100)[0]
        self.assertEqual(report.severity, SEVERITY_PAGE)

    def test_healthy_traffic_is_ok(self):
        analyzer = LogAnalyzer()
        analyzer.ingest_lines(_line(1000 + i) for i in range(50))
        self.assertEqual(analyzer.reports()[0].severity, SEVERITY_OK)


class ReportDeterminismTests(unittest.TestCase):
    def _build(self):
        analyzer = LogAnalyzer()
        analyzer.ingest_lines([
            _line(1000, service="web", route="/b", latency=30),
            "bad line",
            _line(1010, service="api", route="/a", latency=10, status=503),
            _line(1005, service="api", route="/a", latency=20),
        ])
        return analyzer

    def test_json_output_is_identical_across_runs(self):
        first = render_json(self._build(), end=1010)
        second = render_json(self._build(), end=1010)
        self.assertEqual(first, second)
        payload = json.loads(first)
        self.assertEqual(payload["summary"]["malformed"], 1)
        self.assertEqual(payload["groups"][0]["service"], "api")

    def test_markdown_output_is_identical_and_sorted(self):
        first = render_markdown(self._build(), end=1010)
        second = render_markdown(self._build(), end=1010)
        self.assertEqual(first, second)
        rows = [
            line
            for line in first.splitlines()
            if line.startswith("| ") and "Service" not in line and not line.startswith("| ---")
        ]
        self.assertEqual(len(rows), 2)
        self.assertTrue(rows[0].startswith("| api | /a |"))
        self.assertTrue(rows[1].startswith("| web | /b |"))


if __name__ == "__main__":
    unittest.main()
