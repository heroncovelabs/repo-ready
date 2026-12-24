import json
import unittest

from repo_ready.slo_log_analyzer_l23_b03 import (
    PAGE,
    TICKET,
    AlertRule,
    AnalyzerConfig,
    LogAnalyzer,
    MalformedRecord,
    build_digest,
    evaluate_alerts,
    parse_record,
    render_json,
    render_markdown,
)
from repo_ready.slo_windows_l23_b03 import (
    SlidingWindowAggregator,
    burn_rate,
    nearest_rank_percentile,
)

T0 = 1_700_000_000


def line(ts, service="api", route="/users", latency_ms=10.0, status=200) -> str:
    return json.dumps(
        {"ts": ts, "service": service, "route": route, "latency_ms": latency_ms, "status": status}
    )


def analyze(lines, **config) -> LogAnalyzer:
    analyzer = LogAnalyzer(AnalyzerConfig(**config))
    analyzer.ingest(lines)
    return analyzer


def severities(analyzer: LogAnalyzer) -> list[str]:
    return [alert.severity for alert in analyzer.evaluate_alerts()]


class TestPercentiles(unittest.TestCase):
    def test_nearest_rank_on_hundred_values(self) -> None:
        values = list(range(100, 0, -1))
        self.assertEqual(nearest_rank_percentile(values, 50), 50)
        self.assertEqual(nearest_rank_percentile(values, 95), 95)
        self.assertEqual(nearest_rank_percentile(values, 99), 99)

    def test_nearest_rank_rounds_rank_up(self) -> None:
        values = [50.0, 10.0, 40.0, 20.0, 30.0]
        self.assertEqual(nearest_rank_percentile(values, 50), 30.0)
        self.assertEqual(nearest_rank_percentile(values, 95), 50.0)
        self.assertEqual(nearest_rank_percentile(values, 99), 50.0)

    def test_empty_and_single_value(self) -> None:
        self.assertIsNone(nearest_rank_percentile([], 99))
        self.assertEqual(nearest_rank_percentile([7.5], 50), 7.5)

    def test_rejects_out_of_range_percentile(self) -> None:
        with self.assertRaises(ValueError):
            nearest_rank_percentile([1.0], 0)
        with self.assertRaises(ValueError):
            nearest_rank_percentile([1.0], 101)


class TestBurnRate(unittest.TestCase):
    def test_burn_rate_is_error_rate_over_budget(self) -> None:
        self.assertEqual(burn_rate(1, 4, 0.75), 1.0)
        self.assertEqual(burn_rate(3, 4, 0.75), 3.0)
        self.assertAlmostEqual(burn_rate(15, 1000, 0.999), 15.0)

    def test_zero_traffic_has_zero_burn(self) -> None:
        self.assertEqual(burn_rate(0, 0, 0.999), 0.0)

    def test_rejects_invalid_target(self) -> None:
        for target in (0, 1, 1.5):
            with self.assertRaises(ValueError):
                burn_rate(1, 10, target)


class TestSlidingWindows(unittest.TestCase):
    def test_window_bounds_are_half_open(self) -> None:
        aggregator = SlidingWindowAggregator()
        now = 10_000.0
        aggregator.add(now - 300, 100.0, True)
        aggregator.add(now - 299, 20.0, False)
        aggregator.add(now, 30.0, False)
        stats = aggregator.all_stats(now, 0.99)
        self.assertEqual(stats["5m"].total, 2)
        self.assertEqual(stats["5m"].errors, 0)
        self.assertEqual(stats["1h"].total, 3)
        self.assertEqual(stats["1h"].errors, 1)
        self.assertEqual(stats["1h"].p99, 100.0)

    def test_events_after_now_are_excluded(self) -> None:
        aggregator = SlidingWindowAggregator()
        aggregator.add(100.0, 5.0, False)
        aggregator.add(200.0, 5.0, False)
        self.assertEqual(aggregator.stats("5m", 150.0, 0.99).total, 1)

    def test_evict_through_drops_old_events(self) -> None:
        aggregator = SlidingWindowAggregator()
        for ts in (1.0, 2.0, 3.0):
            aggregator.add(ts, 1.0, False)
        aggregator.evict_through(2.0)
        self.assertEqual(len(aggregator), 1)

    def test_window_percentiles(self) -> None:
        aggregator = SlidingWindowAggregator()
        for i in range(1, 101):
            aggregator.add(float(i), float(i), False)
        stats = aggregator.stats("5m", 100.0, 0.99)
        self.assertEqual((stats.p50, stats.p95, stats.p99), (50.0, 95.0, 99.0))

    def test_empty_window_reports_zero_traffic(self) -> None:
        stats = SlidingWindowAggregator().stats("6h", 0.0, 0.999)
        self.assertEqual((stats.total, stats.errors), (0, 0))
        self.assertEqual((stats.error_rate, stats.burn_rate), (0.0, 0.0))
        self.assertEqual((stats.p50, stats.p95, stats.p99), (None, None, None))


class TestParsing(unittest.TestCase):
    def test_parses_iso_timestamp_as_utc(self) -> None:
        record = parse_record(
            json.dumps(
                {
                    "ts": "2023-11-14T22:13:20Z",
                    "service": "api",
                    "route": "/",
                    "latency_ms": 1,
                    "status": 503,
                }
            )
        )
        self.assertEqual(record.timestamp, float(T0))
        self.assertTrue(record.is_error)

    def test_naive_iso_timestamp_is_utc(self) -> None:
        record = parse_record(line("2023-11-14T22:13:20"))
        self.assertEqual(record.timestamp, float(T0))

    def test_status_below_500_is_not_error(self) -> None:
        self.assertFalse(parse_record(line(T0, status=404)).is_error)

    def test_malformed_reasons(self) -> None:
        cases = {
            "{not json": "invalid_json",
            "[1, 2]": "not_an_object",
            json.dumps({"service": "a", "route": "/", "latency_ms": 1, "status": 200}): "missing_ts",
            line("yesterday"): "invalid_ts",
            line(True): "invalid_ts",
            line(T0, service=""): "invalid_service",
            line(T0, route=7): "invalid_route",
            line(T0, latency_ms=-1): "invalid_latency_ms",
            line(T0, latency_ms=True): "invalid_latency_ms",
            line(T0, status="200"): "invalid_status",
        }
        for raw, reason in cases.items():
            with self.subTest(raw=raw):
                with self.assertRaises(MalformedRecord) as ctx:
                    parse_record(raw)
                self.assertEqual(str(ctx.exception), reason)


class TestIngestion(unittest.TestCase):
    def test_malformed_lines_are_counted_not_fatal(self) -> None:
        analyzer = analyze(
            [
                line(T0),
                "garbage",
                "",
                "   \n",
                "42",
                line(T0 + 1, latency_ms="fast"),
                line(T0 + 2, latency_ms=20.0),
            ]
        )
        counters = analyzer.counters
        self.assertEqual(counters.lines, 5)
        self.assertEqual(counters.accepted, 2)
        self.assertEqual(counters.malformed, 3)
        self.assertEqual(
            dict(counters.malformed_reasons),
            {"invalid_json": 1, "not_an_object": 1, "invalid_latency_ms": 1},
        )

    def test_groups_by_service_and_route(self) -> None:
        analyzer = analyze(
            [
                line(T0, service="api", route="/a"),
                line(T0, service="api", route="/b", status=500),
                line(T0, service="web", route="/a"),
                line(T0, service="api", route="/a"),
            ]
        )
        stats = analyzer.window_stats()
        self.assertEqual(list(stats), [("api", "/a"), ("api", "/b"), ("web", "/a")])
        self.assertEqual(stats[("api", "/a")]["5m"].total, 2)
        self.assertEqual(stats[("api", "/b")]["5m"].errors, 1)

    def test_out_of_order_within_horizon_is_accepted(self) -> None:
        analyzer = analyze(
            [
                line(T0 + 100, latency_ms=10.0),
                line(T0 + 90, latency_ms=30.0),
                line(T0 + 70, latency_ms=20.0),
                line(T0 + 69, latency_ms=999.0),
                line(T0 + 110, latency_ms=40.0),
            ],
            lateness_s=30,
        )
        counters = analyzer.counters
        self.assertEqual(counters.accepted, 4)
        self.assertEqual(counters.out_of_order, 2)
        self.assertEqual(counters.late_dropped, 1)
        self.assertEqual(analyzer.now, T0 + 110)
        stats = analyzer.window_stats()[("api", "/users")]["5m"]
        self.assertEqual(stats.total, 4)
        self.assertEqual((stats.p50, stats.p99), (20.0, 40.0))

    def test_zero_lateness_drops_any_reordering(self) -> None:
        analyzer = analyze([line(T0 + 10), line(T0 + 10), line(T0 + 9)], lateness_s=0)
        self.assertEqual(analyzer.counters.accepted, 2)
        self.assertEqual(analyzer.counters.late_dropped, 1)

    def test_rejects_negative_lateness(self) -> None:
        with self.assertRaises(ValueError):
            LogAnalyzer(AnalyzerConfig(lateness_s=-1))

    def test_quiet_route_has_zero_traffic_short_window(self) -> None:
        analyzer = analyze(
            [line(T0, service="batch", status=500), line(T0 + 1000, service="api")]
        )
        stats = analyzer.window_stats()[("batch", "/users")]
        self.assertEqual(stats["5m"].total, 0)
        self.assertEqual(stats["5m"].burn_rate, 0.0)
        self.assertIsNone(stats["5m"].p95)
        self.assertEqual(stats["1h"].total, 1)

    def test_events_older_than_largest_window_are_evicted(self) -> None:
        analyzer = analyze([line(T0), line(T0 + 21600)])
        stats = analyzer.window_stats()[("api", "/users")]
        self.assertEqual(stats["6h"].total, 1)


class TestAlerts(unittest.TestCase):
    def steady_traffic(self, error_every: int, minutes: int = 360) -> list[str]:
        return [
            line(T0 + 60 * i, status=500 if i % error_every == 0 else 200)
            for i in range(minutes)
        ]

    def test_no_alert_when_within_budget(self) -> None:
        analyzer = analyze(self.steady_traffic(error_every=50), slo_target=0.99)
        self.assertEqual(severities(analyzer), [])

    def test_ticket_only_for_moderate_sustained_burn(self) -> None:
        # 10% errors against a 1% budget burns at 10x: above 6x, below 14.4x.
        analyzer = analyze(self.steady_traffic(error_every=10), slo_target=0.99)
        self.assertEqual(severities(analyzer), [TICKET])

    def test_page_and_ticket_for_fast_burn(self) -> None:
        # 20% errors burns at 20x, above both thresholds.
        analyzer = analyze(self.steady_traffic(error_every=5), slo_target=0.99)
        self.assertEqual(severities(analyzer), [PAGE, TICKET])
        page = analyzer.evaluate_alerts()[0]
        self.assertEqual((page.long_window, page.short_window), ("1h", "5m"))
        self.assertAlmostEqual(page.long_burn_rate, 20.0)

    def test_short_window_gates_page_after_recovery(self) -> None:
        lines = [line(T0 + 60 * i, status=500) for i in range(50)]
        lines += [line(T0 + 60 * i) for i in range(50, 60)]
        analyzer = analyze(lines, slo_target=0.99)
        stats = analyzer.window_stats()[("api", "/users")]
        self.assertEqual(stats["5m"].burn_rate, 0.0)
        self.assertGreater(stats["1h"].burn_rate, 14.4)
        self.assertEqual(severities(analyzer), [TICKET])

    def test_threshold_is_inclusive(self) -> None:
        # 1 error in 4 against a 25% budget burns at exactly 1.0x.
        analyzer = analyze(
            [line(T0, status=500), line(T0 + 1), line(T0 + 2), line(T0 + 3)],
            slo_target=0.75,
        )
        stats = analyzer.window_stats()
        at = [AlertRule(PAGE, "1h", "5m", 1.0)]
        above = [AlertRule(PAGE, "1h", "5m", 1.01)]
        self.assertEqual(len(evaluate_alerts(stats, at)), 1)
        self.assertEqual(evaluate_alerts(stats, above), [])

    def test_alerts_sorted_by_severity_then_route(self) -> None:
        lines = [line(T0 + i, service=s, status=500) for i, s in enumerate(["web", "api"])]
        analyzer = analyze(lines)
        alerts = analyzer.evaluate_alerts()
        self.assertEqual(
            [(a.severity, a.service) for a in alerts],
            [(PAGE, "api"), (PAGE, "web"), (TICKET, "api"), (TICKET, "web")],
        )


EXPECTED_MARKDOWN = """\
# SLO incident digest

- Evaluated at: 2023-11-14T22:18:20Z
- SLO target: 99.0000%
- Lateness horizon: 60s
- Lines: 6 (accepted 4, malformed 1, late dropped 1, out of order 1)
  - invalid_json: 1

## Alerts

| Severity | Service | Route | Windows | Long burn | Short burn | Threshold |
| --- | --- | --- | --- | --- | --- | --- |
| PAGE | api | /orders | 1h/5m | 50 | 50 | 14.4 |
| TICKET | api | /orders | 6h/1h | 50 | 50 | 6 |

## Routes

| Service | Route | Window | Requests | Errors | Burn rate | p50 ms | p95 ms | p99 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| api | /orders | 5m | 2 | 1 | 50 | 12.5 | 80 | 80 |
| api | /orders | 1h | 2 | 1 | 50 | 12.5 | 80 | 80 |
| api | /orders | 6h | 2 | 1 | 50 | 12.5 | 80 | 80 |
| web | / | 5m | 0 | 0 | 0 | - | - | - |
| web | / | 1h | 2 | 0 | 0 | 3 | 4 | 4 |
| web | / | 6h | 2 | 0 | 0 | 3 | 4 | 4 |
"""


class TestDigest(unittest.TestCase):
    LINES = [
        line(T0 - 60, service="web", route="/", latency_ms=3),
        line(T0 - 1, service="web", route="/", latency_ms=4),
        line(T0 + 300, service="api", route="/orders", latency_ms=80.0, status=502),
        "{oops",
        line(T0 + 290, service="api", route="/orders", latency_ms=12.5),
        line(T0 + 100, service="api", route="/orders", latency_ms=1.0),
    ]

    def test_markdown_snapshot(self) -> None:
        analyzer = analyze(self.LINES, slo_target=0.99)
        self.assertEqual(render_markdown(build_digest(analyzer)), EXPECTED_MARKDOWN)

    def test_json_digest_content(self) -> None:
        digest = json.loads(render_json(build_digest(analyze(self.LINES, slo_target=0.99))))
        self.assertEqual(digest["evaluated_at"], T0 + 300)
        self.assertEqual(digest["counters"]["late_dropped"], 1)
        self.assertEqual(digest["malformed_reasons"], {"invalid_json": 1})
        self.assertEqual([a["severity"] for a in digest["alerts"]], [PAGE, TICKET])
        web = digest["routes"][1]
        self.assertEqual((web["service"], web["route"]), ("web", "/"))
        self.assertEqual(web["windows"]["5m"]["total"], 0)
        self.assertIsNone(web["windows"]["5m"]["p50"])

    def test_reports_are_deterministic(self) -> None:
        first = build_digest(analyze(self.LINES, slo_target=0.99))
        second = build_digest(analyze(self.LINES, slo_target=0.99))
        self.assertEqual(render_json(first), render_json(second))
        self.assertEqual(render_markdown(first), render_markdown(second))
        self.assertEqual(list(json.loads(render_json(first))), sorted(first))

    def test_empty_input_renders_without_errors(self) -> None:
        digest = build_digest(analyze([]))
        self.assertIsNone(digest["evaluated_at"])
        self.assertEqual(digest["routes"], [])
        self.assertEqual(digest["alerts"], [])
        markdown = render_markdown(digest)
        self.assertIn("Evaluated at: n/a (no events)", markdown)
        self.assertIn("No alerts firing.", markdown)
        self.assertIn("No traffic recorded.", markdown)
        self.assertEqual(json.loads(render_json(digest))["counters"]["lines"], 0)


if __name__ == "__main__":
    unittest.main()
