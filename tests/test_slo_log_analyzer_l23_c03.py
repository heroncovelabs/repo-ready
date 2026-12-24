import json
import unittest

from repo_ready.slo_log_analyzer_l23_c03 import (
    DEFAULT_ALERT_RULES,
    PAGE,
    TICKET,
    AlertRule,
    SloLogAnalyzer,
    render_json,
    render_markdown,
)
from repo_ready.slo_windows_l23_c03 import (
    WINDOWS,
    SlidingWindowAggregator,
    burn_rate,
    nearest_rank_percentile,
)

BASE_TS = 1_700_000_000


def log_line(offset: float, status: int = 200, latency: float = 10.0, service: str = "api", route: str = "/users") -> str:
    return json.dumps(
        {"ts": BASE_TS + offset, "service": service, "route": route, "latency_ms": latency, "status": status}
    )


def traffic(start: float, end: float, step: float, error_every: int = 0, **kwargs) -> list[str]:
    """One request every ``step`` seconds in ``[start, end)``; every ``error_every``-th is a 500."""
    lines = []
    index = 0
    offset = start
    while offset < end:
        index += 1
        status = 500 if error_every and index % error_every == 0 else 200
        lines.append(log_line(offset, status=status, **kwargs))
        offset += step
    return lines


class TestNearestRankPercentile(unittest.TestCase):
    def test_exact_nearest_rank(self) -> None:
        values = list(range(100, 0, -1))
        self.assertEqual(nearest_rank_percentile(values, 50), 50)
        self.assertEqual(nearest_rank_percentile(values, 95), 95)
        self.assertEqual(nearest_rank_percentile(values, 99), 99)
        self.assertEqual(nearest_rank_percentile(values, 100), 100)

    def test_small_samples_round_rank_up(self) -> None:
        self.assertEqual(nearest_rank_percentile([15, 20, 35, 40, 50], 30), 20)
        self.assertEqual(nearest_rank_percentile([15, 20, 35, 40, 50], 40), 20)
        self.assertEqual(nearest_rank_percentile([15, 20, 35, 40, 50], 50), 35)
        self.assertEqual(nearest_rank_percentile([7], 99), 7)

    def test_empty_and_invalid(self) -> None:
        self.assertIsNone(nearest_rank_percentile([], 50))
        with self.assertRaises(ValueError):
            nearest_rank_percentile([1], 0)
        with self.assertRaises(ValueError):
            nearest_rank_percentile([1], 101)


class TestBurnRate(unittest.TestCase):
    def test_burn_rate_against_budget(self) -> None:
        self.assertAlmostEqual(burn_rate(1, 1000, 0.999), 1.0)
        self.assertAlmostEqual(burn_rate(144, 10000, 0.999), 14.4)
        self.assertAlmostEqual(burn_rate(5, 100, 0.99), 5.0)

    def test_zero_traffic_does_not_divide(self) -> None:
        self.assertEqual(burn_rate(0, 0, 0.999), 0.0)

    def test_invalid_target(self) -> None:
        for target in (0, 1, 1.5, -0.1):
            with self.assertRaises(ValueError):
                burn_rate(1, 10, target)


class TestSlidingWindowAggregator(unittest.TestCase):
    def test_windows_are_half_open_and_nested(self) -> None:
        agg = SlidingWindowAggregator(slo_target=0.99)
        for offset in (0, 3600 * 5, 3600 * 5 + 1, 3600 * 6 - 300, 3600 * 6 - 299, 3600 * 6):
            self.assertTrue(agg.add(BASE_TS + offset, 10.0, False))
        snapshot = agg.snapshot(BASE_TS + 3600 * 6)
        self.assertEqual(list(snapshot), list(WINDOWS))
        # 5m covers (now-300, now]: excludes the event exactly 300s back.
        self.assertEqual(snapshot["5m"].requests, 2)
        self.assertEqual(snapshot["1h"].requests, 4)
        # 6h excludes the event exactly 6h back (it is also evicted).
        self.assertEqual(snapshot["6h"].requests, 5)

    def test_percentiles_and_errors_per_window(self) -> None:
        agg = SlidingWindowAggregator(slo_target=0.9)
        for latency in range(1, 101):
            agg.add(BASE_TS + latency, float(latency), latency % 10 == 0)
        stats = agg.window_stats("5m", BASE_TS + 100)
        self.assertEqual((stats.p50_ms, stats.p95_ms, stats.p99_ms), (50.0, 95.0, 99.0))
        self.assertEqual(stats.errors, 10)
        self.assertAlmostEqual(stats.error_rate, 0.1)
        self.assertAlmostEqual(stats.burn_rate, 1.0)

    def test_zero_traffic_window(self) -> None:
        agg = SlidingWindowAggregator()
        agg.add(BASE_TS, 10.0, True)
        stats = agg.window_stats("5m", BASE_TS + 1000)
        self.assertEqual(stats.requests, 0)
        self.assertEqual(stats.error_rate, 0.0)
        self.assertEqual(stats.burn_rate, 0.0)
        self.assertIsNone(stats.p50_ms)
        self.assertIsNone(stats.p99_ms)

    def test_out_of_order_within_lateness_is_accepted(self) -> None:
        agg = SlidingWindowAggregator(lateness_s=60)
        self.assertTrue(agg.add(BASE_TS + 100, 30.0, False))
        self.assertTrue(agg.add(BASE_TS + 40, 10.0, False))
        self.assertTrue(agg.add(BASE_TS + 70, 20.0, False))
        self.assertEqual(agg.watermark, BASE_TS + 100)
        stats = agg.window_stats("5m", BASE_TS + 100)
        self.assertEqual(stats.requests, 3)
        self.assertEqual(stats.p50_ms, 20.0)

    def test_events_beyond_lateness_are_rejected(self) -> None:
        agg = SlidingWindowAggregator(lateness_s=60)
        agg.add(BASE_TS + 100, 10.0, False)
        self.assertFalse(agg.add(BASE_TS + 39, 10.0, True))
        self.assertEqual(len(agg), 1)

    def test_old_events_are_evicted(self) -> None:
        agg = SlidingWindowAggregator()
        agg.add(BASE_TS, 10.0, False)
        agg.add(BASE_TS + WINDOWS["6h"] + 1, 10.0, False)
        self.assertEqual(len(agg), 1)

    def test_invalid_configuration(self) -> None:
        with self.assertRaises(ValueError):
            SlidingWindowAggregator(slo_target=1.0)
        with self.assertRaises(ValueError):
            SlidingWindowAggregator(lateness_s=-1)


class TestIngestion(unittest.TestCase):
    def test_groups_by_service_and_route(self) -> None:
        analyzer = SloLogAnalyzer()
        analyzer.ingest(
            [
                log_line(0, route="/a", latency=5),
                log_line(1, route="/b", latency=7),
                log_line(2, service="billing", route="/a", latency=9),
                log_line(3, route="/a", latency=11),
            ]
        )
        digest = analyzer.build_digest()
        keys = [(group["service"], group["route"]) for group in digest["groups"]]
        self.assertEqual(keys, [("api", "/a"), ("api", "/b"), ("billing", "/a")])
        self.assertEqual(digest["groups"][0]["windows"]["5m"]["requests"], 2)
        self.assertEqual(digest["groups"][0]["windows"]["5m"]["p99_ms"], 11.0)

    def test_malformed_lines_are_counted_not_raised(self) -> None:
        analyzer = SloLogAnalyzer()
        bad = [
            "{not json",
            "[1, 2]",
            json.dumps({"service": "api", "route": "/", "latency_ms": 1, "status": 200}),
            json.dumps({"ts": "yesterday", "service": "api", "route": "/", "latency_ms": 1, "status": 200}),
            json.dumps({"ts": BASE_TS, "service": "", "route": "/", "latency_ms": 1, "status": 200}),
            json.dumps({"ts": BASE_TS, "service": "api", "route": 3, "latency_ms": 1, "status": 200}),
            json.dumps({"ts": BASE_TS, "service": "api", "route": "/", "latency_ms": -1, "status": 200}),
            json.dumps({"ts": BASE_TS, "service": "api", "route": "/", "latency_ms": True, "status": 200}),
            json.dumps({"ts": BASE_TS, "service": "api", "route": "/", "latency_ms": 1, "status": "200"}),
            json.dumps({"ts": BASE_TS, "service": "api", "route": "/", "latency_ms": 1, "status": 700}),
        ]
        results = [analyzer.ingest_line(line) for line in bad]
        self.assertEqual(results, ["malformed"] * len(bad))
        self.assertEqual(analyzer.ingest_line("   \n"), "blank")
        self.assertEqual(analyzer.ingest_line(log_line(0)), "accepted")
        self.assertEqual(analyzer.malformed, 10)
        self.assertEqual(analyzer.accepted, 1)
        self.assertEqual(analyzer.lines, 12)
        self.assertEqual(
            analyzer.malformed_reasons,
            {
                "invalid_json": 1,
                "not_an_object": 1,
                "invalid_ts": 2,
                "invalid_service": 1,
                "invalid_route": 1,
                "invalid_latency_ms": 2,
                "invalid_status": 2,
            },
        )

    def test_iso_timestamps(self) -> None:
        analyzer = SloLogAnalyzer()
        line = json.dumps(
            {"ts": "2023-11-14T22:13:20Z", "service": "api", "route": "/", "latency_ms": 3, "status": 200}
        )
        self.assertEqual(analyzer.ingest_line(line), "accepted")
        self.assertEqual(analyzer.latest_timestamp(), float(BASE_TS))

    def test_out_of_order_lateness_horizon_is_configurable(self) -> None:
        lines = [log_line(1000), log_line(900, status=500), log_line(500, status=500)]
        strict = SloLogAnalyzer(lateness_s=60)
        strict.ingest(lines)
        self.assertEqual((strict.accepted, strict.late), (1, 2))
        lenient = SloLogAnalyzer(lateness_s=600)
        lenient.ingest(lines)
        self.assertEqual((lenient.accepted, lenient.late), (3, 0))
        windows = lenient.build_digest()["groups"][0]["windows"]
        self.assertEqual(windows["5m"]["requests"], 2)
        self.assertEqual(windows["1h"]["errors"], 2)

    def test_empty_input_yields_empty_digest(self) -> None:
        analyzer = SloLogAnalyzer()
        digest = analyzer.build_digest()
        self.assertIsNone(digest["evaluated_at"])
        self.assertEqual(digest["groups"], [])
        self.assertEqual(digest["alerts"], [])
        self.assertIn("No traffic recorded.", render_markdown(digest))

    def test_invalid_rule_window(self) -> None:
        with self.assertRaises(ValueError):
            SloLogAnalyzer(rules=(AlertRule(PAGE, "30m", "5m", 14.4),))


class TestAlerts(unittest.TestCase):
    def test_default_rules(self) -> None:
        self.assertEqual([rule.severity for rule in DEFAULT_ALERT_RULES], [PAGE, TICKET])

    def test_page_fires_when_both_windows_exceed_threshold(self) -> None:
        # 2% errors against a 99.9% SLO is a 20x burn on every window.
        analyzer = SloLogAnalyzer()
        analyzer.ingest(traffic(0, 3600, 1, error_every=50))
        alerts = analyzer.evaluate_alerts()
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0].severity, PAGE)
        self.assertAlmostEqual(alerts[0].long_burn_rate, 20.0)
        self.assertAlmostEqual(alerts[0].short_burn_rate, 20.0)

    def test_burn_exactly_at_threshold_fires(self) -> None:
        rules = (AlertRule(PAGE, "1h", "5m", 10.0),)
        analyzer = SloLogAnalyzer(slo_target=0.99, rules=rules)
        analyzer.ingest(traffic(0, 3600, 1, error_every=10))
        self.assertEqual([a.severity for a in analyzer.evaluate_alerts()], [PAGE])

    def test_burn_just_below_threshold_does_not_fire(self) -> None:
        rules = (AlertRule(PAGE, "1h", "5m", 10.0),)
        analyzer = SloLogAnalyzer(slo_target=0.99, rules=rules)
        analyzer.ingest(traffic(0, 3600, 1, error_every=11))
        self.assertEqual(analyzer.evaluate_alerts(), [])

    def test_ticket_for_slow_burn(self) -> None:
        # 1% errors is a 10x burn: above the ticket threshold, below the page one.
        analyzer = SloLogAnalyzer()
        analyzer.ingest(traffic(0, 6 * 3600, 2, error_every=100))
        alerts = analyzer.evaluate_alerts()
        self.assertEqual([(a.severity, a.long_window, a.short_window) for a in alerts], [(TICKET, "6h", "1h")])

    def test_short_window_recovery_suppresses_page(self) -> None:
        # Heavy errors for 55 minutes, then 5 clean minutes: the 1h window still
        # burns hot but the 5m window has recovered, so no page.
        lines = traffic(0, 3300, 1, error_every=10) + traffic(3300, 3600, 1)
        analyzer = SloLogAnalyzer()
        analyzer.ingest(lines)
        severities = [a.severity for a in analyzer.evaluate_alerts()]
        self.assertNotIn(PAGE, severities)

    def test_zero_traffic_window_does_not_alert(self) -> None:
        analyzer = SloLogAnalyzer()
        analyzer.ingest(traffic(0, 600, 1, error_every=2))
        self.assertEqual(analyzer.evaluate_alerts(now=BASE_TS + 7 * 3600), [])
        windows = analyzer.build_digest(now=BASE_TS + 7 * 3600)["groups"][0]["windows"]
        for stats in windows.values():
            self.assertEqual((stats["requests"], stats["burn_rate"]), (0, 0.0))

    def test_alerts_sorted_by_severity_then_group(self) -> None:
        lines = (
            traffic(0, 6 * 3600, 2, error_every=100, service="zeta")
            + traffic(0, 6 * 3600, 2, error_every=10, service="beta")
            + traffic(0, 6 * 3600, 2, error_every=10, service="alpha")
        )
        analyzer = SloLogAnalyzer(lateness_s=7 * 3600)
        analyzer.ingest(lines)
        alerts = analyzer.evaluate_alerts()
        self.assertEqual(
            [(a.severity, a.service) for a in alerts],
            [(PAGE, "alpha"), (PAGE, "beta"), (TICKET, "zeta")],
        )


class TestDigest(unittest.TestCase):
    LINES = [
        log_line(0, latency=12),
        "garbage",
        log_line(10, status=503, latency=250),
        log_line(5, latency=40, route="/orders"),
        "",
        log_line(20, latency=18),
    ]

    def build(self, lines) -> dict:
        analyzer = SloLogAnalyzer(slo_target=0.99, lateness_s=30)
        analyzer.ingest(lines)
        return analyzer.build_digest()

    def test_json_output_is_deterministic(self) -> None:
        first = render_json(self.build(self.LINES))
        second = render_json(self.build(list(self.LINES)))
        self.assertEqual(first, second)
        parsed = json.loads(first)
        self.assertEqual(parsed["ingestion"]["malformed"], 1)
        self.assertEqual(parsed["ingestion"]["blank"], 1)
        self.assertEqual(parsed["evaluated_at"], BASE_TS + 20)

    def test_markdown_report_content(self) -> None:
        expected = "\n".join(
            [
                "# SLO incident digest",
                "",
                "- Evaluated at: 2023-11-14T22:13:40Z",
                "- SLO target: 99.000%",
                "- Lateness horizon: 30s",
                "- Lines: 6 (accepted 4, malformed 1, late 0, blank 1)",
                "  - invalid_json: 1",
                "",
                "## Alerts",
                "",
                "| Severity | Service | Route | Windows | Long burn | Short burn | Threshold |",
                "| --- | --- | --- | --- | ---: | ---: | ---: |",
                "| PAGE | api | /users | 1h/5m | 33.33 | 33.33 | 14.40 |",
                "",
                "## Services",
                "",
                "### api /orders",
                "",
                "| Window | Requests | Errors | Error rate | Burn rate | p50 ms | p95 ms | p99 ms |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
                "| 5m | 1 | 0 | 0.00% | 0.00 | 40.0 | 40.0 | 40.0 |",
                "| 1h | 1 | 0 | 0.00% | 0.00 | 40.0 | 40.0 | 40.0 |",
                "| 6h | 1 | 0 | 0.00% | 0.00 | 40.0 | 40.0 | 40.0 |",
                "",
                "### api /users",
                "",
                "| Window | Requests | Errors | Error rate | Burn rate | p50 ms | p95 ms | p99 ms |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
                "| 5m | 3 | 1 | 33.33% | 33.33 | 18.0 | 250.0 | 250.0 |",
                "| 1h | 3 | 1 | 33.33% | 33.33 | 18.0 | 250.0 | 250.0 |",
                "| 6h | 3 | 1 | 33.33% | 33.33 | 18.0 | 250.0 | 250.0 |",
                "",
            ]
        )
        self.assertEqual(render_markdown(self.build(self.LINES)), expected)

    def test_markdown_without_alerts(self) -> None:
        report = render_markdown(self.build([log_line(0)]))
        self.assertIn("No alerts firing.", report)


if __name__ == "__main__":
    unittest.main()
