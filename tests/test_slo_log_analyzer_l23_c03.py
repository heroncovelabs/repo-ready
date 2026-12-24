import json
import unittest

from repo_ready.slo_log_analyzer_l23_c03 import (
    PAGE,
    TICKET,
    LogAnalyzer,
    analyze_lines,
    evaluate_alerts,
    parse_record,
    render_json,
    render_markdown,
)
from repo_ready.slo_windows_l23_c03 import (
    SlidingWindowAggregator,
    burn_rate,
    error_budget,
    nearest_rank,
)


def _line(ts, status=200, latency=10.0, service="api", route="/orders"):
    return json.dumps(
        {"ts": ts, "service": service, "route": route, "latency_ms": latency, "status": status}
    )


class TestNearestRank(unittest.TestCase):
    def test_exact_ranks(self):
        values = [float(v) for v in range(1, 11)]
        self.assertEqual(nearest_rank(values, 50), 5.0)
        self.assertEqual(nearest_rank(values, 95), 10.0)
        self.assertEqual(nearest_rank(values, 99), 10.0)
        self.assertEqual(nearest_rank(values, 10), 1.0)

    def test_single_value_and_empty(self):
        self.assertEqual(nearest_rank([7.0], 99), 7.0)
        self.assertIsNone(nearest_rank([], 50))

    def test_invalid_percentile(self):
        with self.assertRaises(ValueError):
            nearest_rank([1.0], 0)
        with self.assertRaises(ValueError):
            nearest_rank([1.0], 101)


class TestBurnRate(unittest.TestCase):
    def test_error_budget(self):
        self.assertAlmostEqual(error_budget(0.99), 0.01)

    def test_burn_rate_values(self):
        self.assertAlmostEqual(burn_rate(0.02, 0.99), 2.0)
        self.assertEqual(burn_rate(0.0, 0.99), 0.0)

    def test_invalid_inputs(self):
        for bad in (0, 1, 1.5, float("nan"), True):
            with self.assertRaises(ValueError):
                error_budget(bad)
        with self.assertRaises(ValueError):
            burn_rate(1.5, 0.99)


class TestSlidingWindowAggregator(unittest.TestCase):
    def _filled(self):
        agg = SlidingWindowAggregator(slo_target=0.99, lateness_seconds=0)
        for i in range(10):
            agg.add(1000 + i, float(i + 1), i == 9)
        return agg

    def test_window_percentiles_and_burn(self):
        stats = self._filled().window("5m", now=1009)
        self.assertEqual(stats.count, 10)
        self.assertEqual(stats.errors, 1)
        self.assertEqual(stats.p50_ms, 5.0)
        self.assertEqual(stats.p95_ms, 10.0)
        self.assertEqual(stats.p99_ms, 10.0)
        self.assertAlmostEqual(stats.error_rate, 0.1)
        self.assertAlmostEqual(stats.burn_rate, 10.0)

    def test_window_boundary_is_half_open(self):
        agg = SlidingWindowAggregator(slo_target=0.99, lateness_seconds=0)
        agg.add(0, 1.0, False)
        agg.add(1, 1.0, False)
        stats = agg.window("5m", now=300)
        self.assertEqual(stats.count, 1)

    def test_zero_traffic_window(self):
        agg = SlidingWindowAggregator()
        stats = agg.window("1h")
        self.assertEqual(stats.count, 0)
        self.assertIsNone(stats.p50_ms)
        self.assertIsNone(stats.p99_ms)
        self.assertEqual(stats.error_rate, 0.0)
        self.assertEqual(stats.burn_rate, 0.0)
        self.assertEqual(set(agg.windows()), {"5m", "1h", "6h"})

    def test_out_of_order_within_lateness_is_accepted(self):
        agg = SlidingWindowAggregator(lateness_seconds=5)
        self.assertTrue(agg.add(100, 1.0, False))
        self.assertTrue(agg.add(200, 1.0, False))
        self.assertTrue(agg.add(196, 1.0, False))
        self.assertFalse(agg.add(194, 1.0, False))
        self.assertEqual(agg.accepted, 3)
        self.assertEqual(agg.rejected_late, 1)
        self.assertEqual(agg.window("5m", now=200).count, 3)

    def test_invalid_event_fields(self):
        agg = SlidingWindowAggregator()
        with self.assertRaises(ValueError):
            agg.add(float("inf"), 1.0, False)
        with self.assertRaises(ValueError):
            agg.add(1, -1.0, False)
        with self.assertRaises(ValueError):
            agg.add(1, 1.0, "yes")
        with self.assertRaises(ValueError):
            agg.window("2h")
        with self.assertRaises(ValueError):
            SlidingWindowAggregator(lateness_seconds=-1)


class TestAnalyzerIngestion(unittest.TestCase):
    def test_malformed_lines_are_counted(self):
        lines = [
            _line(1000),
            "",
            "{bad",
            "[]",
            _line(1001, status=99),
            _line(1002),
        ]
        analyzer = analyze_lines(lines)
        self.assertEqual(analyzer.lines, 6)
        self.assertEqual(analyzer.blank, 1)
        self.assertEqual(analyzer.malformed, 3)
        self.assertEqual(analyzer.accepted, 2)

    def test_parse_record_errors(self):
        with self.assertRaises(ValueError):
            parse_record(json.dumps({"ts": True, "service": "a", "route": "/", "latency_ms": 1, "status": 200}))
        with self.assertRaises(ValueError):
            parse_record(json.dumps({"ts": 1, "service": " ", "route": "/", "latency_ms": 1, "status": 200}))
        with self.assertRaises(ValueError):
            parse_record(_line(1, latency=-1))

    def test_parse_record_error_flag(self):
        self.assertEqual(parse_record(_line(5, status=503)), ("api", "/orders", 5.0, 10.0, True))
        self.assertEqual(parse_record(_line(5, status=404))[4], False)

    def test_late_events_beyond_lateness_are_rejected(self):
        analyzer = LogAnalyzer(lateness_seconds=60)
        self.assertTrue(analyzer.ingest_line(_line(1000)))
        self.assertFalse(analyzer.ingest_line(_line(900)))
        self.assertEqual(analyzer.late_rejected, 1)

    def test_groups_per_service_and_route(self):
        analyzer = analyze_lines([_line(1, service="b", route="/x"), _line(2, service="a", route="/y")])
        self.assertEqual(analyzer.groups(), [("a", "/y"), ("b", "/x")])


class TestAlerts(unittest.TestCase):
    def test_page_and_ticket_fire_when_all_errors(self):
        lines = [_line(1000 + i, status=500) for i in range(10)]
        alerts = evaluate_alerts(analyze_lines(lines, slo_target=0.99))
        self.assertEqual([a.severity for a in alerts], [PAGE, TICKET])
        self.assertEqual(alerts[0].windows, ("1h", "5m"))
        self.assertEqual(alerts[1].windows, ("6h", "1h"))
        self.assertAlmostEqual(alerts[0].burn_rates[0], 100.0, places=6)

    def test_ticket_only_when_short_window_is_clean(self):
        lines = [_line(1000, status=500) for _ in range(10)]
        lines += [_line(3900 + i) for i in range(10)]
        alerts = evaluate_alerts(analyze_lines(lines, slo_target=0.99))
        self.assertEqual([a.severity for a in alerts], [TICKET])
        self.assertAlmostEqual(alerts[0].burn_rates[0], 50.0, places=6)
        self.assertAlmostEqual(alerts[0].burn_rates[1], 50.0, places=6)

    def test_no_alert_for_healthy_traffic(self):
        lines = [_line(1000 + i) for i in range(10)]
        analyzer = analyze_lines(lines, slo_target=0.99)
        self.assertEqual(evaluate_alerts(analyzer), [])
        self.assertIn("No burn-rate alerts firing.", render_markdown(analyzer))

    def test_no_alert_without_traffic(self):
        self.assertEqual(evaluate_alerts(analyze_lines([])), [])


class TestDeterministicReports(unittest.TestCase):
    def _lines(self):
        return [
            _line(1000, status=500, service="web", route="/a"),
            _line(1001, service="api", route="/b"),
            "garbage",
            _line(1002, status=502, service="api", route="/b"),
        ]

    def test_json_is_repeatable_and_structured(self):
        first = render_json(analyze_lines(self._lines()))
        second = render_json(analyze_lines(self._lines()))
        self.assertEqual(first, second)
        digest = json.loads(first)
        self.assertEqual(digest["counters"]["malformed"], 1)
        self.assertEqual(digest["counters"]["accepted"], 3)
        self.assertEqual([(g["service"], g["route"]) for g in digest["groups"]],
                         [("api", "/b"), ("web", "/a")])
        self.assertEqual(digest["groups"][0]["windows"]["5m"]["errors"], 1)

    def test_markdown_is_repeatable(self):
        first = render_markdown(analyze_lines(self._lines()))
        second = render_markdown(analyze_lines(self._lines()))
        self.assertEqual(first, second)
        self.assertIn("### api /b", first)
        self.assertTrue(first.startswith("# SLO incident digest"))

    def test_empty_report(self):
        analyzer = analyze_lines([])
        self.assertIn("No groups observed.", render_markdown(analyzer))
        self.assertEqual(json.loads(render_json(analyzer))["groups"], [])


if __name__ == "__main__":
    unittest.main()
