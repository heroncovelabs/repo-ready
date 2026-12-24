import json
import unittest

from repo_ready.slo_log_analyzer_l23_b03 import (
    AlertRule,
    SloLogAnalyzer,
    render_json,
    render_markdown,
)
from repo_ready.slo_windows_l23_b03 import (
    SlidingWindowAggregator,
    burn_rate,
    nearest_rank_percentile,
)

T0 = 1_700_000_000.0


def line(ts, service="api", route="/users", latency_ms=10.0, status=200) -> str:
    return json.dumps(
        {"ts": ts, "service": service, "route": route, "latency_ms": latency_ms, "status": status}
    )


def traffic(count: int, errors: int, end: float = T0, **kwargs) -> list[str]:
    """``count`` requests one second apart ending at ``end``; the first ``errors`` fail."""
    return [
        line(end - count + 1 + i, status=500 if i < errors else 200, **kwargs)
        for i in range(count)
    ]


class TestPercentiles(unittest.TestCase):
    def test_nearest_rank_exact_values(self) -> None:
        values = list(range(100, 0, -1))
        self.assertEqual(nearest_rank_percentile(values, 50), 50)
        self.assertEqual(nearest_rank_percentile(values, 95), 95)
        self.assertEqual(nearest_rank_percentile(values, 99), 99)

    def test_nearest_rank_small_sample_returns_observed_value(self) -> None:
        values = [15.0, 20.0, 35.0, 40.0, 50.0]
        self.assertEqual(nearest_rank_percentile(values, 50), 35.0)
        self.assertEqual(nearest_rank_percentile(values, 95), 50.0)
        self.assertEqual(nearest_rank_percentile([7.0], 99), 7.0)

    def test_empty_and_invalid(self) -> None:
        self.assertIsNone(nearest_rank_percentile([], 50))
        with self.assertRaises(ValueError):
            nearest_rank_percentile([1.0], 0)


class TestBurnRate(unittest.TestCase):
    def test_burn_rate_relative_to_budget(self) -> None:
        self.assertAlmostEqual(burn_rate(1, 1000, 0.999), 1.0)
        self.assertAlmostEqual(burn_rate(15, 100, 0.99), 15.0)

    def test_zero_traffic_has_zero_burn(self) -> None:
        self.assertEqual(burn_rate(0, 0, 0.999), 0.0)

    def test_invalid_target(self) -> None:
        with self.assertRaises(ValueError):
            burn_rate(1, 10, 1.0)


class TestSlidingWindowAggregator(unittest.TestCase):
    def test_window_bounds_are_half_open(self) -> None:
        agg = SlidingWindowAggregator()
        agg.add(T0 - 300, 1.0, True)  # exactly on the 5m boundary: excluded
        agg.add(T0 - 299, 2.0, False)
        agg.add(T0, 3.0, False)
        agg.add(T0 + 1, 4.0, True)  # after "now": excluded
        stats = agg.stats("5m", 300, T0, 0.99)
        self.assertEqual((stats.requests, stats.errors), (2, 0))
        self.assertEqual((stats.p50_ms, stats.p99_ms), (2.0, 3.0))

    def test_out_of_order_insertion_and_eviction(self) -> None:
        agg = SlidingWindowAggregator()
        for ts in (T0, T0 - 10, T0 - 5, T0 - 20):
            agg.add(ts, ts - T0, False)
        agg.evict_before(T0 - 10)
        self.assertEqual(len(agg), 2)
        self.assertEqual(agg.stats("5m", 300, T0, 0.99).p50_ms, -5.0)

    def test_zero_traffic_window(self) -> None:
        stats = SlidingWindowAggregator().stats("1h", 3600, T0, 0.999)
        self.assertEqual((stats.requests, stats.error_rate, stats.burn_rate), (0, 0.0, 0.0))
        self.assertIsNone(stats.p95_ms)


class TestIngestion(unittest.TestCase):
    def test_groups_per_service_and_route(self) -> None:
        analyzer = SloLogAnalyzer()
        analyzer.ingest(
            [
                line(T0, "api", "/b"),
                line(T0 + 1, "api", "/a", latency_ms=30.0),
                line(T0 + 2, "web", "/a"),
                line(T0 + 3, "api", "/a", latency_ms=10.0),
            ]
        )
        digest = analyzer.digest()
        keys = [(g.service, g.route) for g in digest.groups]
        self.assertEqual(keys, [("api", "/a"), ("api", "/b"), ("web", "/a")])
        five_min = digest.groups[0].windows[0]
        self.assertEqual((five_min.window, five_min.requests), ("5m", 2))
        self.assertEqual((five_min.p50_ms, five_min.p99_ms), (10.0, 30.0))
        self.assertEqual([w.window for w in digest.groups[0].windows], ["5m", "1h", "6h"])

    def test_malformed_lines_are_counted_not_raised(self) -> None:
        analyzer = SloLogAnalyzer()
        bad_record = {"ts": T0, "service": "api", "route": "/a", "latency_ms": 1, "status": 200}
        analyzer.ingest(
            [
                "{not json",
                "[1, 2]",
                "",
                "   \n",
                json.dumps({**bad_record, "latency_ms": -1}),
                json.dumps({**bad_record, "status": True}),
                json.dumps({**bad_record, "service": ""}),
                json.dumps({**bad_record, "ts": "yesterday"}),
                json.dumps({k: v for k, v in bad_record.items() if k != "route"}),
                '{"ts": NaN, "service": "api", "route": "/a", "latency_ms": 1, "status": 200}',
                line(T0),
            ]
        )
        digest = analyzer.digest()
        self.assertEqual(digest.lines, 9)
        self.assertEqual(digest.accepted, 1)
        self.assertEqual(
            digest.malformed, {"invalid_fields": 6, "invalid_json": 1, "not_object": 1}
        )

    def test_iso_timestamps(self) -> None:
        analyzer = SloLogAnalyzer()
        analyzer.ingest([line("2023-11-14T22:13:20Z"), line("2023-11-14T22:13:20")])
        self.assertEqual(analyzer.watermark, T0)
        self.assertEqual(analyzer.accepted, 2)


class TestLateness(unittest.TestCase):
    def test_out_of_order_within_horizon_is_accepted(self) -> None:
        analyzer = SloLogAnalyzer(lateness_s=60)
        analyzer.ingest([line(T0), line(T0 - 60, status=503), line(T0 - 30)])
        digest = analyzer.digest()
        self.assertEqual((digest.accepted, digest.late_dropped), (3, 0))
        self.assertEqual(digest.groups[0].windows[0].errors, 1)
        self.assertEqual(analyzer.watermark, T0)

    def test_events_beyond_horizon_are_dropped(self) -> None:
        analyzer = SloLogAnalyzer(lateness_s=60)
        analyzer.ingest([line(T0), line(T0 - 61, status=503)])
        digest = analyzer.digest()
        self.assertEqual((digest.accepted, digest.late_dropped), (1, 1))
        self.assertEqual(digest.groups[0].windows[2].errors, 0)

    def test_zero_lateness_rejects_any_regression(self) -> None:
        analyzer = SloLogAnalyzer(lateness_s=0)
        analyzer.ingest([line(T0), line(T0), line(T0 - 0.5)])
        self.assertEqual((analyzer.accepted, analyzer.late_dropped), (2, 1))

    def test_negative_lateness_rejected(self) -> None:
        with self.assertRaises(ValueError):
            SloLogAnalyzer(lateness_s=-1)


class TestAlerts(unittest.TestCase):
    def evaluate(self, lines: list[str], now: float | None = None):
        analyzer = SloLogAnalyzer(slo_target=0.99)
        analyzer.ingest(lines)
        return analyzer.digest(now)

    def test_page_at_threshold(self) -> None:
        # 15% errors against a 1% budget: burn 15 >= 14.4 in both 1h and 5m.
        digest = self.evaluate(traffic(100, 15))
        self.assertEqual(len(digest.alerts), 1)
        alert = digest.alerts[0]
        self.assertEqual((alert.severity, alert.long_window, alert.short_window), ("page", "1h", "5m"))
        self.assertAlmostEqual(alert.short_burn_rate, 15.0)

    def test_below_page_threshold_falls_back_to_ticket(self) -> None:
        digest = self.evaluate(traffic(100, 14))
        self.assertEqual([a.severity for a in digest.alerts], ["ticket"])

    def test_page_requires_both_windows(self) -> None:
        # The 5m window burns hot but older healthy traffic dilutes the 1h window.
        lines = traffic(900, 0, end=T0 - 400) + traffic(100, 100)
        digest = self.evaluate(lines)
        five_min, one_hour, _ = digest.groups[0].windows
        self.assertGreaterEqual(five_min.burn_rate, 14.4)
        self.assertLess(one_hour.burn_rate, 14.4)
        self.assertEqual([a.severity for a in digest.alerts], ["ticket"])

    def test_below_ticket_threshold_no_alert(self) -> None:
        self.assertEqual(self.evaluate(traffic(100, 5)).alerts, ())

    def test_zero_traffic_windows_do_not_alert(self) -> None:
        # Evaluating 7h after the last event leaves every window empty.
        digest = self.evaluate(traffic(100, 100), now=T0 + 7 * 3600)
        self.assertEqual(digest.alerts, ())
        for stats in digest.groups[0].windows:
            self.assertEqual((stats.requests, stats.burn_rate), (0, 0.0))
            self.assertIsNone(stats.p50_ms)

    def test_alerts_sorted_by_severity_then_group(self) -> None:
        lines = (
            traffic(100, 14, service="zeta")
            + traffic(100, 50, service="beta")
            + traffic(100, 50, service="alpha")
        )
        digest = self.evaluate(lines)
        self.assertEqual(
            [(a.severity, a.service) for a in digest.alerts],
            [("page", "alpha"), ("page", "beta"), ("ticket", "zeta")],
        )

    def test_custom_rules_and_unknown_window(self) -> None:
        analyzer = SloLogAnalyzer(slo_target=0.9, rules=[AlertRule("ticket", "6h", "5m", 1.0)])
        analyzer.ingest(traffic(10, 2))
        self.assertEqual([a.severity for a in analyzer.digest().alerts], ["ticket"])
        with self.assertRaises(ValueError):
            SloLogAnalyzer(rules=[AlertRule("page", "3d", "5m", 1.0)])


class TestReports(unittest.TestCase):
    LINES = traffic(100, 20, service="api") + traffic(10, 0, service="web") + ["oops"]

    def build(self, lines: list[str]):
        # Reordered inputs rewind up to 99s, so allow a wider lateness horizon.
        analyzer = SloLogAnalyzer(slo_target=0.99, lateness_s=300)
        analyzer.ingest(lines)
        return analyzer.digest()

    def test_reports_independent_of_group_arrival_order(self) -> None:
        reordered = traffic(10, 0, service="web") + ["oops"] + traffic(100, 20, service="api")
        first, second = self.build(self.LINES), self.build(reordered)
        self.assertEqual(render_json(first), render_json(second))
        self.assertEqual(render_markdown(first), render_markdown(second))

    def test_json_digest_structure(self) -> None:
        payload = json.loads(render_json(self.build(self.LINES)))
        self.assertEqual(payload["malformed"], {"invalid_json": 1})
        self.assertEqual(payload["alerts"][0]["severity"], "page")
        self.assertEqual(payload["groups"][1]["windows"][0]["requests"], 10)
        self.assertEqual(payload["evaluated_at"], T0)

    def test_markdown_digest_content(self) -> None:
        report = render_markdown(self.build(self.LINES))
        self.assertTrue(report.startswith("# SLO Incident Digest\n"))
        self.assertIn("| PAGE | api | /users | 1h/5m | 20.00/20.00 | 14.40 |", report)
        self.assertIn("| web | /users | 5m | 10 | 0 | 0.00 | 10.00 | 10.00 | 10.00 |", report)
        self.assertIn("  - invalid_json: 1", report)

    def test_empty_digest(self) -> None:
        digest = SloLogAnalyzer().digest()
        self.assertIsNone(digest.evaluated_at)
        report = render_markdown(digest)
        self.assertIn("No alerts firing.", report)
        self.assertIn("No traffic recorded.", report)
        self.assertEqual(json.loads(render_json(digest))["groups"], [])


if __name__ == "__main__":
    unittest.main()
