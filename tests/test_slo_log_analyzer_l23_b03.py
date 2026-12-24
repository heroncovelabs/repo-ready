import io
import json
import unittest

from repo_ready.slo_log_analyzer_l23_b03 import (
    DEFAULT_ALERT_RULES,
    AlertRule,
    AnalyzerConfig,
    analyze_lines,
    build_digest,
    evaluate_alerts,
    render_json,
    render_markdown,
)
from repo_ready.slo_windows_l23_b03 import (
    WINDOWS,
    SlidingWindowAggregator,
    WindowStats,
    burn_rate,
    nearest_rank,
)

BASE = 1_700_000_000


def record(ts, service="api", route="/users", latency=100, status=200):
    return json.dumps(
        {"timestamp": ts, "service": service, "route": route, "latency_ms": latency, "status": status}
    )


def window(name, burn):
    return WindowStats(name, 0.0, 100, 0, 0.0, burn, None, None, None)


class NearestRankTests(unittest.TestCase):
    def test_exact_nearest_rank(self):
        values = list(range(1, 101))
        self.assertEqual(nearest_rank(values, 50), 50)
        self.assertEqual(nearest_rank(values, 95), 95)
        self.assertEqual(nearest_rank(values, 99), 99)
        self.assertEqual(nearest_rank(values, 100), 100)

    def test_small_samples_return_observed_values(self):
        self.assertEqual(nearest_rank([10, 20, 30, 40], 50), 20)
        self.assertEqual(nearest_rank([10, 20, 30, 40], 95), 40)
        self.assertEqual(nearest_rank([7], 1), 7)

    def test_empty_and_invalid(self):
        self.assertIsNone(nearest_rank([], 99))
        with self.assertRaises(ValueError):
            nearest_rank([1], 0)
        with self.assertRaises(ValueError):
            nearest_rank([1], 101)


class BurnRateTests(unittest.TestCase):
    def test_burn_rate(self):
        self.assertAlmostEqual(burn_rate(1, 1000, 0.999), 1.0)
        self.assertAlmostEqual(burn_rate(144, 10000, 0.999), 14.4)
        self.assertAlmostEqual(burn_rate(10, 100, 0.99), 10.0)

    def test_zero_traffic_has_zero_burn(self):
        self.assertEqual(burn_rate(0, 0, 0.999), 0.0)

    def test_invalid_target(self):
        for target in (0, 1, 1.5):
            with self.assertRaises(ValueError):
                burn_rate(1, 10, target)


class SlidingWindowAggregatorTests(unittest.TestCase):
    def test_windows_are_half_open_and_sized(self):
        agg = SlidingWindowAggregator(lateness_s=10**6)
        now = BASE + 21600
        for offset in (21600, 3600, 300, 0):
            agg.add(now - offset, 1, False)
        self.assertEqual(agg.stats("5m", now, 0.999).total, 1)
        self.assertEqual(agg.stats("1h", now, 0.999).total, 2)
        self.assertEqual(agg.stats("6h", now, 0.999).total, 3)

    def test_percentiles_and_errors(self):
        agg = SlidingWindowAggregator()
        for i in range(1, 101):
            agg.add(BASE + i, i * 10, i % 10 == 0)
        stats = agg.stats("5m", BASE + 100, 0.99)
        self.assertEqual((stats.total, stats.errors), (100, 10))
        self.assertEqual((stats.p50_ms, stats.p95_ms, stats.p99_ms), (500, 950, 990))
        self.assertAlmostEqual(stats.error_rate, 0.1)
        self.assertAlmostEqual(stats.burn_rate, 10.0)

    def test_out_of_order_within_horizon_is_accepted(self):
        agg = SlidingWindowAggregator(lateness_s=60)
        self.assertTrue(agg.add(BASE + 100, 1, False))
        self.assertTrue(agg.add(BASE + 50, 2, True))
        self.assertTrue(agg.add(BASE + 40, 3, False))
        self.assertEqual(agg.late_events, 0)
        stats = agg.stats("5m", BASE + 100, 0.999)
        self.assertEqual((stats.total, stats.errors), (3, 1))

    def test_events_beyond_horizon_are_rejected(self):
        agg = SlidingWindowAggregator(lateness_s=60)
        agg.add(BASE + 100, 1, False)
        self.assertFalse(agg.add(BASE + 39, 1, True))
        self.assertEqual(agg.late_events, 1)
        self.assertEqual(agg.stats("6h", BASE + 100, 0.999).errors, 0)

    def test_zero_traffic_window(self):
        agg = SlidingWindowAggregator()
        agg.add(BASE, 50, True)
        stats = agg.stats("5m", BASE + 3600, 0.999)
        self.assertEqual((stats.total, stats.errors, stats.error_rate, stats.burn_rate), (0, 0, 0.0, 0.0))
        self.assertIsNone(stats.p99_ms)
        self.assertEqual(agg.stats("6h", BASE + 3600, 0.999).total, 1)

    def test_empty_aggregator(self):
        agg = SlidingWindowAggregator()
        self.assertIsNone(agg.watermark)
        self.assertEqual(agg.stats("1h", BASE, 0.999).burn_rate, 0.0)

    def test_old_samples_are_pruned(self):
        agg = SlidingWindowAggregator()
        agg.add(BASE, 1, False)
        agg.add(BASE + WINDOWS["6h"] + 1, 1, False)
        self.assertEqual(len(agg), 1)

    def test_invalid_arguments(self):
        with self.assertRaises(ValueError):
            SlidingWindowAggregator(lateness_s=-1)
        with self.assertRaises(KeyError):
            SlidingWindowAggregator().stats("30m", BASE, 0.999)


class IngestionTests(unittest.TestCase):
    def test_groups_by_service_and_route(self):
        lines = [
            record(BASE, "api", "/users"),
            record(BASE + 1, "api", "/orders", status=503),
            record(BASE + 2, "api", "/users"),
            record(BASE + 3, "billing", "/users"),
        ]
        result = analyze_lines(lines)
        self.assertEqual(
            sorted(result.series), [("api", "/orders"), ("api", "/users"), ("billing", "/users")]
        )
        self.assertEqual(len(result.series[("api", "/users")]), 2)
        self.assertEqual(result.accepted, 4)
        self.assertEqual(result.max_timestamp, BASE + 3)

    def test_streams_from_file_object(self):
        stream = io.StringIO("\n".join(record(BASE + i) for i in range(5)) + "\n")
        result = analyze_lines(stream)
        self.assertEqual((result.total_lines, result.accepted), (5, 5))

    def test_iso_timestamps(self):
        result = analyze_lines([record("2023-11-14T22:13:20Z"), record("2023-11-14T22:13:20+00:00")])
        self.assertEqual(result.accepted, 2)
        self.assertEqual(result.max_timestamp, float(BASE))

    def test_malformed_lines_are_counted(self):
        lines = [
            "{not json",
            "[1, 2]",
            json.dumps({"service": "api", "route": "/", "latency_ms": 1, "status": 200}),
            record("yesterday"),
            record("2023-11-14T22:13:20"),
            record(True),
            record(BASE, service=""),
            record(BASE, route=7),
            record(BASE, latency=-1),
            record(BASE, latency="fast"),
            record(BASE, status="500"),
            "",
            "   ",
            record(BASE),
        ]
        result = analyze_lines(lines)
        self.assertEqual(result.total_lines, 14)
        self.assertEqual(result.accepted, 1)
        self.assertEqual(
            result.malformed,
            {
                "invalid_json": 1,
                "not_an_object": 1,
                "missing_timestamp": 1,
                "invalid_timestamp": 3,
                "invalid_service": 1,
                "invalid_route": 1,
                "invalid_latency_ms": 2,
                "invalid_status": 1,
            },
        )
        self.assertEqual(result.malformed_total, 11)

    def test_nan_latency_is_malformed(self):
        result = analyze_lines(['{"timestamp": 1, "service": "a", "route": "/", "latency_ms": NaN, "status": 200}'])
        self.assertEqual(result.malformed, {"invalid_latency_ms": 1})

    def test_configurable_lateness(self):
        lines = [record(BASE + 100), record(BASE + 10), record(BASE + 95)]
        strict = analyze_lines(lines, AnalyzerConfig(lateness_s=30))
        lenient = analyze_lines(lines, AnalyzerConfig(lateness_s=120))
        self.assertEqual((strict.accepted, strict.late_total), (2, 1))
        self.assertEqual((lenient.accepted, lenient.late_total), (3, 0))


class AlertTests(unittest.TestCase):
    def stats(self, five_min, one_hour, six_hours):
        return {
            ("api", "/users"): {
                "5m": window("5m", five_min),
                "1h": window("1h", one_hour),
                "6h": window("6h", six_hours),
            }
        }

    def test_page_requires_both_windows_at_threshold(self):
        alerts = evaluate_alerts(self.stats(14.4, 14.4, 0.0), DEFAULT_ALERT_RULES)
        self.assertEqual([a.severity for a in alerts], ["page"])
        self.assertEqual(evaluate_alerts(self.stats(14.39, 20.0, 0.0), DEFAULT_ALERT_RULES), [])
        self.assertEqual(evaluate_alerts(self.stats(20.0, 14.39, 0.0), DEFAULT_ALERT_RULES), [])

    def test_ticket_thresholds(self):
        alerts = evaluate_alerts(self.stats(0.0, 6.0, 6.0), DEFAULT_ALERT_RULES)
        self.assertEqual([(a.severity, a.long_window, a.short_window) for a in alerts], [("ticket", "6h", "1h")])
        self.assertEqual(evaluate_alerts(self.stats(0.0, 6.0, 5.99), DEFAULT_ALERT_RULES), [])

    def test_page_takes_precedence_over_ticket(self):
        alerts = evaluate_alerts(self.stats(20.0, 20.0, 20.0), DEFAULT_ALERT_RULES)
        self.assertEqual([a.severity for a in alerts], ["page"])

    def test_custom_rules(self):
        rules = (AlertRule("ticket", "1h", "5m", 1.0),)
        alerts = evaluate_alerts(self.stats(1.0, 1.0, 0.0), rules)
        self.assertEqual(alerts[0].threshold, 1.0)

    def test_end_to_end_page_from_logs(self):
        # 2% errors over the last hour burns a 99.9% budget 20x.
        lines = [record(BASE + i * 6, status=500 if i % 50 == 0 else 200) for i in range(600)]
        digest = build_digest(analyze_lines(lines))
        self.assertEqual([a["severity"] for a in digest["alerts"]], ["page"])

    def test_healthy_traffic_has_no_alerts(self):
        lines = [record(BASE + i) for i in range(100)]
        self.assertEqual(build_digest(analyze_lines(lines))["alerts"], [])


class DigestTests(unittest.TestCase):
    LINES = [
        record(BASE, "billing", "/pay", latency=300, status=500),
        record(BASE + 10, "api", "/users", latency=20),
        "garbage",
        record(BASE + 5, "api", "/users", latency=40, status=502),
        record(BASE + 20, "api", "/orders", latency=15),
    ]

    def test_digest_contents(self):
        digest = build_digest(analyze_lines(self.LINES))
        self.assertEqual(digest["evaluated_at"], BASE + 20)
        self.assertEqual(digest["lines"]["malformed_by_reason"], {"invalid_json": 1})
        self.assertEqual(
            [(s["service"], s["route"]) for s in digest["series"]],
            [("api", "/orders"), ("api", "/users"), ("billing", "/pay")],
        )
        users = digest["series"][1]["windows"]["5m"]
        self.assertEqual((users["total"], users["errors"], users["p50_ms"], users["p99_ms"]), (2, 1, 20.0, 40.0))
        self.assertEqual(
            [(a["severity"], a["service"], a["route"]) for a in digest["alerts"]],
            [("page", "api", "/users"), ("page", "billing", "/pay")],
        )

    def test_output_is_deterministic_regardless_of_input_order(self):
        reordered = [self.LINES[i] for i in (3, 2, 4, 0, 1)]
        first = build_digest(analyze_lines(self.LINES))
        second = build_digest(analyze_lines(reordered))
        self.assertEqual(render_json(first), render_json(second))
        self.assertEqual(render_markdown(first), render_markdown(second))
        self.assertEqual(json.loads(render_json(first)), first)

    def test_zero_traffic_at_evaluation_time(self):
        digest = build_digest(analyze_lines([record(BASE, status=500)]), now=BASE + 7 * 3600)
        windows = digest["series"][0]["windows"]
        self.assertTrue(all(w["total"] == 0 and w["burn_rate"] == 0.0 for w in windows.values()))
        self.assertEqual(digest["alerts"], [])
        self.assertIn("| api | /users | 5m | 0 | 0 | 0.0000 | 0.00 | - | - | - |", render_markdown(digest))

    def test_empty_input(self):
        digest = build_digest(analyze_lines([]))
        self.assertEqual(digest["series"], [])
        self.assertIn("No alerts firing.", render_markdown(digest))

    def test_markdown_layout(self):
        markdown = render_markdown(build_digest(analyze_lines(self.LINES)))
        self.assertTrue(markdown.startswith("# SLO incident digest\n"))
        self.assertIn("- Lines: 5 total, 4 accepted, 0 late, 1 malformed", markdown)
        self.assertIn("  - invalid_json: 1", markdown)
        self.assertIn("| PAGE | api | /users | 1h: 500.00 | 5m: 500.00 | 14.40 |", markdown)
        self.assertIn("| api | /users | 5m | 2 | 1 | 0.5000 | 500.00 | 20.00 | 40.00 | 40.00 |", markdown)


if __name__ == "__main__":
    unittest.main()
