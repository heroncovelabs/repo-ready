import json
import unittest

from repo_ready.slo_log_analyzer_l23_b03 import (
    PAGE,
    TICKET,
    AlertRule,
    LogAnalyzer,
    MalformedRecord,
    build_digest,
    evaluate_alerts,
    parse_record,
    render_json,
    render_markdown,
)
from repo_ready.slo_windows_l23_b03 import (
    Event,
    SlidingWindowAggregator,
    burn_rate,
    nearest_rank_percentile,
)

T0 = 1_700_000_000.0


def line(ts: float, status: int = 200, latency: float = 10.0, service: str = "api", route: str = "/users") -> str:
    return json.dumps(
        {"ts": ts, "service": service, "route": route, "status": status, "latency_ms": latency}
    )


def traffic(start: float, seconds: int, error_every: int = 0, **kwargs) -> list[str]:
    """One request per second; every ``error_every``-th request fails."""
    return [
        line(start + i, status=500 if error_every and i % error_every == 0 else 200, **kwargs)
        for i in range(seconds)
    ]


class TestPercentiles(unittest.TestCase):
    def test_nearest_rank(self) -> None:
        values = [float(v) for v in range(1, 101)]
        self.assertEqual(nearest_rank_percentile(values, 50), 50.0)
        self.assertEqual(nearest_rank_percentile(values, 95), 95.0)
        self.assertEqual(nearest_rank_percentile(values, 99), 99.0)
        self.assertEqual(nearest_rank_percentile(values, 100), 100.0)

    def test_small_samples_use_observed_values(self) -> None:
        self.assertEqual(nearest_rank_percentile([15.0, 20.0, 35.0, 40.0, 50.0], 30), 20.0)
        self.assertEqual(nearest_rank_percentile([7.0], 99), 7.0)
        self.assertEqual(nearest_rank_percentile([1.0, 2.0], 50), 1.0)

    def test_empty_and_invalid(self) -> None:
        self.assertIsNone(nearest_rank_percentile([], 50))
        with self.assertRaises(ValueError):
            nearest_rank_percentile([1.0], 0)


class TestBurnRate(unittest.TestCase):
    def test_burn_rate(self) -> None:
        self.assertAlmostEqual(burn_rate(0.001, 0.999), 1.0)
        self.assertAlmostEqual(burn_rate(0.0144, 0.999), 14.4)
        self.assertEqual(burn_rate(0.0, 0.999), 0.0)

    def test_invalid_target(self) -> None:
        with self.assertRaises(ValueError):
            burn_rate(0.1, 1.0)


class TestSlidingWindows(unittest.TestCase):
    def test_window_boundaries_are_half_open(self) -> None:
        agg = SlidingWindowAggregator(0.99)
        agg.add(Event(T0, 5.0, False))
        agg.add(Event(T0 + 300, 7.0, True))
        stats = agg.stats("5m")
        self.assertEqual((stats.requests, stats.errors), (1, 1))
        self.assertEqual(agg.stats("1h").requests, 2)

    def test_snapshot_percentiles_and_burn(self) -> None:
        agg = SlidingWindowAggregator(0.9)
        for i in range(100):
            agg.add(Event(T0 + i, float(i + 1), i < 5))
        snap = agg.snapshot()
        self.assertEqual(list(snap), ["5m", "1h", "6h"])
        stats = snap["5m"]
        self.assertEqual((stats.p50_ms, stats.p95_ms, stats.p99_ms), (50.0, 95.0, 99.0))
        self.assertAlmostEqual(stats.error_rate, 0.05)
        self.assertAlmostEqual(stats.burn_rate, 0.5)

    def test_old_events_leave_short_windows(self) -> None:
        agg = SlidingWindowAggregator(0.99)
        agg.add(Event(T0, 1.0, True))
        agg.add(Event(T0 + 3600, 2.0, False))
        snap = agg.snapshot()
        self.assertEqual(snap["5m"].requests, 1)
        self.assertEqual(snap["1h"].requests, 1)
        self.assertEqual(snap["6h"].requests, 2)
        agg.add(Event(T0 + 30000, 3.0, False))
        self.assertEqual(agg.stats("6h").requests, 1)


class TestOutOfOrder(unittest.TestCase):
    def test_late_within_horizon_is_counted(self) -> None:
        agg = SlidingWindowAggregator(0.99, lateness_s=60)
        self.assertTrue(agg.add(Event(T0 + 100, 1.0, False)))
        self.assertTrue(agg.add(Event(T0 + 40, 3.0, True)))
        self.assertTrue(agg.add(Event(T0 + 70, 2.0, False)))
        stats = agg.stats("5m")
        self.assertEqual((stats.requests, stats.errors, agg.late), (3, 1, 0))
        self.assertEqual(stats.p99_ms, 3.0)
        self.assertEqual(agg.watermark, T0 + 100)

    def test_beyond_horizon_is_dropped(self) -> None:
        agg = SlidingWindowAggregator(0.99, lateness_s=60)
        agg.add(Event(T0 + 100, 1.0, False))
        self.assertFalse(agg.add(Event(T0 + 39, 1.0, True)))
        self.assertEqual((agg.accepted, agg.late, agg.stats("5m").errors), (1, 1, 0))

    def test_lateness_is_configurable_via_analyzer(self) -> None:
        strict = LogAnalyzer(lateness_s=0)
        lenient = LogAnalyzer(lateness_s=600)
        for analyzer in (strict, lenient):
            analyzer.ingest([line(T0 + 500), line(T0 + 100)])
        self.assertEqual((strict.accepted, strict.late), (1, 1))
        self.assertEqual((lenient.accepted, lenient.late), (2, 0))

    def test_negative_lateness_rejected(self) -> None:
        with self.assertRaises(ValueError):
            SlidingWindowAggregator(0.99, lateness_s=-1)


class TestZeroTraffic(unittest.TestCase):
    def test_empty_aggregator(self) -> None:
        stats = SlidingWindowAggregator(0.999).stats("1h")
        self.assertEqual((stats.requests, stats.error_rate, stats.burn_rate), (0, 0.0, 0.0))
        self.assertIsNone(stats.p50_ms)

    def test_idle_route_has_zero_traffic_windows(self) -> None:
        analyzer = LogAnalyzer()
        analyzer.ingest([line(T0, status=500, route="/idle"), line(T0 + 7200, route="/busy")])
        idle = analyzer.snapshots()[("api", "/idle")]
        self.assertEqual(idle["5m"].requests, 0)
        self.assertEqual(idle["1h"].burn_rate, 0.0)
        self.assertIsNone(idle["1h"].p99_ms)
        self.assertEqual(idle["6h"].errors, 1)
        self.assertEqual(evaluate_alerts(analyzer.snapshots()), [])

    def test_empty_digest(self) -> None:
        digest = build_digest(LogAnalyzer())
        self.assertIsNone(digest["as_of"])
        self.assertEqual(digest["routes"], [])
        self.assertIn("No alerts firing.", render_markdown(digest))


class TestMalformed(unittest.TestCase):
    BAD_LINES = [
        "not json",
        "[1, 2]",
        '{"ts": 1, "service": "api", "route": "/a", "status": 200}',
        '{"ts": "yesterday", "service": "api", "route": "/a", "status": 200, "latency_ms": 1}',
        '{"ts": 1, "service": "", "route": "/a", "status": 200, "latency_ms": 1}',
        '{"ts": 1, "service": "api", "route": "/a", "status": true, "latency_ms": 1}',
        '{"ts": 1, "service": "api", "route": "/a", "status": 200, "latency_ms": -3}',
        '{"ts": 1, "service": "api", "route": "/a", "status": 200, "latency_ms": "fast"}',
        '{"ts": 1, "service": "api", "route": "/a", "status": 999, "latency_ms": 1}',
        '{"ts": NaN, "service": "api", "route": "/a", "status": 200, "latency_ms": 1}',
    ]

    def test_parse_record_rejects(self) -> None:
        for bad in self.BAD_LINES:
            with self.subTest(bad=bad), self.assertRaises(MalformedRecord):
                parse_record(bad)

    def test_analyzer_counts_without_crashing(self) -> None:
        analyzer = LogAnalyzer()
        analyzer.ingest(self.BAD_LINES + ["", "   ", line(T0)])
        self.assertEqual((analyzer.lines, analyzer.malformed, analyzer.accepted), (11, 10, 1))

    def test_iso_timestamps(self) -> None:
        _, _, event = parse_record(
            '{"ts": "2023-11-14T22:13:20Z", "service": "a", "route": "/", "status": 503, "latency_ms": 4}'
        )
        self.assertEqual(event.timestamp, T0)
        self.assertTrue(event.is_error)
        _, _, naive = parse_record(
            '{"ts": "2023-11-14T22:13:20", "service": "a", "route": "/", "status": 200, "latency_ms": 4}'
        )
        self.assertEqual(naive.timestamp, T0)


class TestAlerts(unittest.TestCase):
    def test_grouping_per_service_and_route(self) -> None:
        analyzer = LogAnalyzer()
        analyzer.ingest(
            [line(T0, service="api", route="/a"), line(T0, service="api", route="/b"), line(T0, service="web", route="/a")]
        )
        self.assertEqual(sorted(analyzer.groups), [("api", "/a"), ("api", "/b"), ("web", "/a")])

    def test_page_when_fast_burn_in_both_windows(self) -> None:
        analyzer = LogAnalyzer(slo_target=0.99)
        analyzer.ingest(traffic(T0, 3600, error_every=5))  # 20% errors -> burn 20x
        alerts = evaluate_alerts(analyzer.snapshots())
        self.assertEqual([a.severity for a in alerts], [PAGE, TICKET])
        self.assertAlmostEqual(alerts[0].long_burn_rate, 20.0)

    def test_ticket_only_for_slow_burn(self) -> None:
        analyzer = LogAnalyzer(slo_target=0.99)
        analyzer.ingest(traffic(T0, 3600, error_every=10))  # 10% errors -> burn 10x
        alerts = evaluate_alerts(analyzer.snapshots())
        self.assertEqual([(a.severity, a.long_window, a.short_window) for a in alerts], [(TICKET, "6h", "1h")])

    def test_threshold_is_inclusive(self) -> None:
        analyzer = LogAnalyzer(slo_target=0.9, rules=(AlertRule(PAGE, "1h", "5m", 2.0),))
        analyzer.ingest(traffic(T0, 300, error_every=5))  # 20% errors -> burn exactly 2x
        self.assertEqual(len(evaluate_alerts(analyzer.snapshots(), analyzer.rules)), 1)
        below = LogAnalyzer(slo_target=0.9, rules=(AlertRule(PAGE, "1h", "5m", 2.01),))
        below.ingest(traffic(T0, 300, error_every=5))
        self.assertEqual(evaluate_alerts(below.snapshots(), below.rules), [])

    def test_short_window_recovery_suppresses_page(self) -> None:
        analyzer = LogAnalyzer(slo_target=0.99)
        analyzer.ingest(traffic(T0, 3000, error_every=4))  # 25% errors for 50 minutes
        analyzer.ingest(traffic(T0 + 3000, 600))  # then 10 healthy minutes
        snap = analyzer.snapshots()[("api", "/users")]
        self.assertGreaterEqual(snap["1h"].burn_rate, 14.4)
        self.assertEqual(snap["5m"].burn_rate, 0.0)
        self.assertNotIn(PAGE, [a.severity for a in evaluate_alerts(analyzer.snapshots())])

    def test_alerts_ordered_by_severity_then_route(self) -> None:
        analyzer = LogAnalyzer(slo_target=0.99)
        analyzer.ingest(traffic(T0, 600, error_every=10, route="/slow"))
        analyzer.ingest(traffic(T0, 600, error_every=2, route="/down"))
        alerts = evaluate_alerts(analyzer.snapshots())
        self.assertEqual(
            [(a.severity, a.route) for a in alerts],
            [(PAGE, "/down"), (TICKET, "/down"), (TICKET, "/slow")],
        )


class TestDigest(unittest.TestCase):
    def build(self, lines: list[str]) -> dict:
        analyzer = LogAnalyzer(slo_target=0.99)
        analyzer.ingest(lines)
        return build_digest(analyzer)

    def sample(self) -> list[str]:
        return traffic(T0, 600, error_every=2, route="/down", latency=120.0) + traffic(
            T0, 600, service="web", route="/home", latency=8.5
        ) + ["garbage"]

    def test_digest_is_deterministic_regardless_of_group_order(self) -> None:
        lines = self.sample()
        reordered = lines[600:] + lines[:600]
        first, second = self.build(lines), self.build(reordered)
        self.assertEqual(render_json(first), render_json(second))
        self.assertEqual(render_markdown(first), render_markdown(second))

    def test_json_contents(self) -> None:
        digest = json.loads(render_json(self.build(self.sample())))
        self.assertEqual(digest["counters"], {"lines": 1201, "accepted": 1200, "malformed": 1, "late": 0})
        self.assertEqual(digest["as_of"], T0 + 599)
        self.assertEqual([(r["service"], r["route"]) for r in digest["routes"]], [("api", "/down"), ("web", "/home")])
        down = digest["routes"][0]["windows"]["5m"]
        self.assertEqual(down["requests"], 300)
        self.assertEqual(down["burn_rate"], 50.0)
        self.assertEqual(down["p99_ms"], 120.0)
        self.assertEqual(digest["alerts"][0]["severity"], PAGE)

    def test_markdown_exact_output(self) -> None:
        analyzer = LogAnalyzer(slo_target=0.99)
        analyzer.ingest([line(T0, status=500, latency=30.0), line(T0 + 1, latency=10.0), "{"])
        expected = "\n".join(
            [
                "# SLO incident digest",
                "",
                "- As of: 2023-11-14T22:13:21+00:00",
                "- SLO target: 0.99",
                "- Lines: 3 (accepted 2, malformed 1, late 0)",
                "",
                "## Alerts",
                "",
                "| Severity | Service | Route | Windows | Burn rates | Threshold |",
                "| --- | --- | --- | --- | --- | --- |",
                "| PAGE | api | /users | 1h/5m | 50/50 | 14.4 |",
                "| TICKET | api | /users | 6h/1h | 50/50 | 6 |",
                "",
                "## Routes",
                "",
                "| Service | Route | Window | Requests | Errors | Error rate | p50 ms | p95 ms | p99 ms | Burn rate |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
                "| api | /users | 5m | 2 | 1 | 0.5 | 10 | 30 | 30 | 50 |",
                "| api | /users | 1h | 2 | 1 | 0.5 | 10 | 30 | 30 | 50 |",
                "| api | /users | 6h | 2 | 1 | 0.5 | 10 | 30 | 30 | 50 |",
                "",
            ]
        )
        self.assertEqual(render_markdown(build_digest(analyzer)), expected)


if __name__ == "__main__":
    unittest.main()
