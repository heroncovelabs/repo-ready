import json
import unittest

from repo_ready.slo_log_analyzer_l23_d03 import (
    PAGE,
    TICKET,
    LogAnalyzer,
    MalformedRecord,
    SloPolicy,
    analyze_lines,
    parse_record,
    render_json,
    render_markdown,
)
from repo_ready.slo_windows_l23_d03 import (
    LatenessGate,
    SlidingWindowAggregator,
    burn_rate,
    nearest_rank_percentile,
)

T0 = 1_700_000_000


def line(ts, status=200, latency=10.0, service="api", route="/users"):
    return json.dumps(
        {"ts": ts, "service": service, "route": route, "latency_ms": latency, "status": status}
    )


def batch(ts, total, errors, **kwargs):
    return [line(ts, 500 if i < errors else 200, **kwargs) for i in range(total)]


class TestPercentilesAndBurnRate(unittest.TestCase):
    def test_nearest_rank_percentiles(self) -> None:
        values = [float(v) for v in range(1, 101)]
        self.assertEqual(nearest_rank_percentile(values, 50), 50.0)
        self.assertEqual(nearest_rank_percentile(values, 95), 95.0)
        self.assertEqual(nearest_rank_percentile(values, 99), 99.0)
        self.assertEqual(nearest_rank_percentile([1.0, 2.0, 3.0, 4.0, 5.0], 50), 3.0)
        self.assertEqual(nearest_rank_percentile([1.0, 2.0, 3.0, 4.0, 5.0], 95), 5.0)
        self.assertEqual(nearest_rank_percentile([7.0], 99), 7.0)

    def test_percentile_of_empty_is_none_and_range_is_checked(self) -> None:
        self.assertIsNone(nearest_rank_percentile([], 50))
        with self.assertRaises(ValueError):
            nearest_rank_percentile([1.0], 0)
        with self.assertRaises(ValueError):
            nearest_rank_percentile([1.0], 101)

    def test_burn_rate(self) -> None:
        self.assertAlmostEqual(burn_rate(1, 1000, 0.999), 1.0)
        self.assertAlmostEqual(burn_rate(20, 1000, 0.999), 20.0)
        self.assertEqual(burn_rate(0, 0, 0.999), 0.0)
        with self.assertRaises(ValueError):
            burn_rate(1, 10, 1.0)

    def test_window_bounds_are_half_open(self) -> None:
        agg = SlidingWindowAggregator()
        agg.add(T0 - 300, 100.0, True)
        agg.add(T0 - 299, 5.0, False)
        agg.add(T0, 15.0, False)
        five = agg.stats("5m", T0, 0.999)
        hour = agg.stats("1h", T0, 0.999)
        self.assertEqual((five.total, five.errors), (2, 0))
        self.assertEqual((hour.total, hour.errors), (3, 1))
        self.assertEqual((hour.p50, hour.p99), (15.0, 100.0))

    def test_prune_drops_events_outside_largest_window(self) -> None:
        agg = SlidingWindowAggregator()
        agg.add(T0 - 21600, 1.0, False)
        agg.add(T0 - 21599, 1.0, False)
        agg.prune(T0)
        self.assertEqual(len(agg), 1)


class TestBurnRateAlerts(unittest.TestCase):
    def test_page_and_ticket_fire_on_fast_burn(self) -> None:
        report = analyze_lines(batch(T0, 1000, 20))
        self.assertEqual({a.severity for a in report.alerts}, {PAGE, TICKET})
        self.assertEqual(report.status, PAGE)

    def test_page_threshold_boundary(self) -> None:
        below = analyze_lines(batch(T0, 1000, 14))
        above = analyze_lines(batch(T0, 1000, 15))
        self.assertNotIn(PAGE, {a.severity for a in below.alerts})
        self.assertIn(PAGE, {a.severity for a in above.alerts})

    def test_ticket_only_when_short_window_is_clean(self) -> None:
        lines = batch(T0 - 1800, 1000, 20) + batch(T0, 1000, 0)
        report = analyze_lines(lines)
        self.assertEqual([a.severity for a in report.alerts], [TICKET])
        windows = report.groups[0].windows
        self.assertAlmostEqual(windows["1h"].burn_rate, 10.0)
        self.assertEqual(windows["5m"].burn_rate, 0.0)

    def test_old_errors_outside_long_window_do_not_page(self) -> None:
        lines = batch(T0 - 7200, 1000, 100) + batch(T0, 1000, 0)
        report = analyze_lines(lines)
        self.assertNotIn(PAGE, {a.severity for a in report.alerts})

    def test_metrics_grouped_per_service_and_route(self) -> None:
        lines = batch(T0, 10, 5, route="/a") + batch(T0, 10, 0, route="/b", service="web")
        report = analyze_lines(lines)
        keys = [(g.service, g.route) for g in report.groups]
        self.assertEqual(keys, [("api", "/a"), ("web", "/b")])
        self.assertEqual([a.route for a in report.alerts], ["/a", "/a"])


class TestOutOfOrderEvents(unittest.TestCase):
    def test_late_events_within_horizon_are_accepted(self) -> None:
        analyzer = LogAnalyzer(SloPolicy(lateness_s=60))
        analyzer.ingest([line(T0, latency=1.0), line(T0 - 60, latency=2.0)])
        self.assertEqual(analyzer.records_accepted, 2)
        self.assertEqual(analyzer.records_late, 0)

    def test_events_beyond_horizon_are_dropped(self) -> None:
        analyzer = LogAnalyzer(SloPolicy(lateness_s=60))
        analyzer.ingest([line(T0), line(T0 - 61, status=500)])
        self.assertEqual(analyzer.records_late, 1)
        self.assertEqual(analyzer.evaluate().groups[0].windows["5m"].errors, 0)

    def test_arrival_order_does_not_change_results(self) -> None:
        ordered = [line(T0 + i, 500 if i % 3 == 0 else 200, latency=float(i)) for i in range(30)]
        shuffled = ordered[10:20] + ordered[:10] + ordered[20:]
        policy = SloPolicy(lateness_s=30)
        self.assertEqual(
            render_json(analyze_lines(ordered, policy)),
            render_json(analyze_lines(shuffled, policy)),
        )

    def test_lateness_gate_rejects_negative_horizon(self) -> None:
        with self.assertRaises(ValueError):
            LatenessGate(-1)


class TestMalformedLines(unittest.TestCase):
    def test_malformed_lines_are_counted_by_reason(self) -> None:
        lines = [
            "{not json",
            "[1, 2]",
            json.dumps({"ts": T0, "route": "/x", "latency_ms": 1, "status": 200}),
            json.dumps({"ts": T0, "service": "api", "route": "", "latency_ms": 1, "status": 200}),
            line(T0, latency=-1),
            '{"ts": 1, "service": "a", "route": "/", "latency_ms": NaN, "status": 200}',
            line(T0, status=True),
            line("yesterday"),
            "",
            "   ",
            line(T0),
        ]
        report = analyze_lines(lines)
        self.assertEqual(report.lines_total, 9)
        self.assertEqual(report.records_accepted, 1)
        self.assertEqual(
            report.malformed,
            {
                "invalid_json": 1,
                "invalid_latency": 2,
                "invalid_route": 1,
                "invalid_service": 1,
                "invalid_status": 1,
                "invalid_timestamp": 1,
                "not_an_object": 1,
            },
        )

    def test_iso_timestamps_are_parsed_as_utc(self) -> None:
        self.assertEqual(parse_record(line("2023-11-14T22:13:20Z")).timestamp, T0)
        self.assertEqual(parse_record(line("2023-11-14T22:13:20")).timestamp, T0)
        with self.assertRaises(MalformedRecord):
            parse_record(line(None))


class TestZeroTraffic(unittest.TestCase):
    def test_empty_input_produces_ok_report(self) -> None:
        report = analyze_lines([])
        self.assertEqual(report.status, "ok")
        self.assertIsNone(report.evaluated_at)
        self.assertIn("No alerts firing.", render_markdown(report))
        self.assertEqual(json.loads(render_json(report))["groups"], [])

    def test_quiet_windows_have_no_division_errors(self) -> None:
        analyzer = LogAnalyzer()
        analyzer.ingest(batch(T0, 100, 50))
        report = analyzer.evaluate(now=T0 + 7200)
        windows = report.groups[0].windows
        for name in ("5m", "1h"):
            self.assertEqual(windows[name].total, 0)
            self.assertEqual(windows[name].error_rate, 0.0)
            self.assertEqual(windows[name].burn_rate, 0.0)
            self.assertIsNone(windows[name].p99)
        self.assertEqual(windows["6h"].total, 100)
        self.assertEqual(report.alerts, [])
        self.assertIn("| api | /users | 5m | 0 | 0 | 0 | - | - | - |", render_markdown(report))


class TestDeterministicReport(unittest.TestCase):
    LINES = batch(T0, 100, 2, latency=12.5) + ["oops"] + batch(T0, 5, 0, route="/health")

    def test_reports_are_byte_identical_across_runs(self) -> None:
        first, second = analyze_lines(self.LINES), analyze_lines(self.LINES)
        self.assertEqual(render_json(first), render_json(second))
        self.assertEqual(render_markdown(first), render_markdown(second))

    def test_json_digest_content(self) -> None:
        data = json.loads(render_json(analyze_lines(self.LINES)))
        self.assertEqual(data["status"], PAGE)
        self.assertEqual(data["evaluated_at"], T0)
        self.assertEqual(data["malformed"], {"invalid_json": 1})
        self.assertEqual(
            data["groups"][1]["windows"]["5m"],
            {
                "burn_rate": 20.0,
                "error_rate": 0.02,
                "errors": 2,
                "p50_ms": 12.5,
                "p95_ms": 12.5,
                "p99_ms": 12.5,
                "total": 100,
            },
        )

    def test_markdown_digest_content(self) -> None:
        text = render_markdown(analyze_lines(self.LINES))
        self.assertTrue(text.startswith("# SLO incident digest\n"))
        self.assertIn("- Status: **PAGE**", text)
        self.assertIn("- Evaluated at: 2023-11-14T22:13:20+00:00", text)
        self.assertIn("- Lines: 106 total, 105 accepted, 0 late, 1 malformed", text)
        self.assertIn("| page | api | /users | 1h/5m | 20/20 | 14.4 |", text)
        self.assertIn("| api | /health | 6h | 5 | 0 | 0 | 10 | 10 | 10 |", text)


if __name__ == "__main__":
    unittest.main()
