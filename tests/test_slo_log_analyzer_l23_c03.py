import json
import unittest

from repo_ready.slo_log_analyzer_l23_c03 import (
    PAGE,
    TICKET,
    AlertRule,
    LogAnalyzer,
    MalformedRecord,
    evaluate_alerts,
    parse_record,
    render_json,
    render_markdown,
)
from repo_ready.slo_windows_l23_c03 import (
    Event,
    SlidingWindowAggregator,
    WindowStats,
    burn_rate,
    nearest_rank_percentile,
)

T0 = 1_700_000_000.0


def line(ts, status=200, latency=10.0, service="api", route="/users"):
    return json.dumps(
        {"ts": ts, "service": service, "route": route, "latency_ms": latency, "status": status}
    )


def stats_with_burns(**burns):
    return [
        WindowStats(name, 100, 0, 0.0, None, None, None, burn)
        for name, burn in burns.items()
    ]


class TestPercentiles(unittest.TestCase):
    def test_nearest_rank(self) -> None:
        values = list(range(1, 101))
        self.assertEqual(nearest_rank_percentile(values, 50), 50)
        self.assertEqual(nearest_rank_percentile(values, 95), 95)
        self.assertEqual(nearest_rank_percentile(values, 99), 99)
        self.assertEqual(nearest_rank_percentile([5.0, 7.0, 9.0], 50), 7.0)
        self.assertEqual(nearest_rank_percentile([5.0, 7.0, 9.0], 99), 9.0)
        self.assertEqual(nearest_rank_percentile([3.0], 50), 3.0)

    def test_empty_and_invalid(self) -> None:
        self.assertIsNone(nearest_rank_percentile([], 50))
        with self.assertRaises(ValueError):
            nearest_rank_percentile([1.0], 0)


class TestBurnRate(unittest.TestCase):
    def test_burn_rate(self) -> None:
        self.assertAlmostEqual(burn_rate(1, 1000, 0.999), 1.0)
        self.assertAlmostEqual(burn_rate(10, 100, 0.99), 10.0)
        self.assertEqual(burn_rate(0, 50, 0.999), 0.0)

    def test_zero_traffic_does_not_divide(self) -> None:
        self.assertEqual(burn_rate(0, 0, 0.999), 0.0)

    def test_invalid_target(self) -> None:
        with self.assertRaises(ValueError):
            burn_rate(1, 10, 1.0)


class TestSlidingWindows(unittest.TestCase):
    def test_window_membership(self) -> None:
        agg = SlidingWindowAggregator(slo_target=0.99)
        agg.add(Event(T0, 100.0, True))  # only in 6h
        agg.add(Event(T0 + 3 * 3600, 50.0, False))  # 6h
        agg.add(Event(T0 + 6 * 3600 - 600, 20.0, False))  # 1h, 6h
        agg.add(Event(T0 + 6 * 3600 - 60, 10.0, True))  # all
        agg.add(Event(T0 + 6 * 3600 - 1, 30.0, False))  # all
        by_name = {s.window: s for s in agg.stats()}
        self.assertEqual((by_name["5m"].requests, by_name["5m"].errors), (2, 1))
        self.assertEqual((by_name["1h"].requests, by_name["1h"].errors), (3, 1))
        # The first event sits 1s inside (now - 6h, now].
        self.assertEqual(agg.newest, T0 + 6 * 3600 - 1)
        self.assertEqual((by_name["6h"].requests, by_name["6h"].errors), (5, 2))
        self.assertAlmostEqual(by_name["5m"].burn_rate, 50.0)
        self.assertEqual(by_name["5m"].p50_ms, 10.0)
        self.assertEqual(by_name["5m"].p99_ms, 30.0)
        self.assertEqual(by_name["1h"].p50_ms, 20.0)

    def test_old_events_evicted(self) -> None:
        agg = SlidingWindowAggregator()
        agg.add(Event(T0, 1.0, False))
        agg.add(Event(T0 + 6 * 3600, 2.0, False))
        six_hour = agg.stats()[-1]
        self.assertEqual(six_hour.requests, 1)
        self.assertEqual(six_hour.p50_ms, 2.0)

    def test_out_of_order_within_lateness(self) -> None:
        agg = SlidingWindowAggregator(lateness_s=30)
        self.assertTrue(agg.add(Event(T0 + 100, 5.0, False)))
        self.assertTrue(agg.add(Event(T0 + 80, 1.0, False)))
        self.assertTrue(agg.add(Event(T0 + 70, 3.0, False)))  # exactly at the horizon
        self.assertFalse(agg.add(Event(T0 + 69, 9.0, False)))
        self.assertEqual(agg.late_dropped, 1)
        five_min = agg.stats()[0]
        self.assertEqual(five_min.requests, 3)
        self.assertEqual(five_min.p50_ms, 3.0)
        self.assertEqual(agg.newest, T0 + 100)

    def test_zero_lateness_rejects_any_regression(self) -> None:
        agg = SlidingWindowAggregator(lateness_s=0)
        agg.add(Event(T0, 1.0, False))
        self.assertTrue(agg.add(Event(T0, 2.0, False)))
        self.assertFalse(agg.add(Event(T0 - 0.5, 2.0, False)))

    def test_zero_traffic_windows(self) -> None:
        agg = SlidingWindowAggregator()
        for stats in agg.stats():
            self.assertEqual(stats.requests, 0)
            self.assertEqual(stats.error_rate, 0.0)
            self.assertEqual(stats.burn_rate, 0.0)
            self.assertIsNone(stats.p95_ms)
        agg.add(Event(T0, 1.0, True))
        agg.add(Event(T0 + 3600, 1.0, False))
        five_min = agg.stats()[0]
        self.assertEqual((five_min.requests, five_min.errors, five_min.burn_rate), (1, 0, 0.0))

    def test_invalid_configuration(self) -> None:
        with self.assertRaises(ValueError):
            SlidingWindowAggregator(lateness_s=-1)
        with self.assertRaises(ValueError):
            SlidingWindowAggregator(slo_target=0)


class TestParseRecord(unittest.TestCase):
    def test_valid(self) -> None:
        service, route, event = parse_record(line(T0, status=503, latency=12))
        self.assertEqual((service, route), ("api", "/users"))
        self.assertEqual(event, Event(T0, 12.0, True))

    def test_malformed(self) -> None:
        bad = [
            "{not json",
            "[1, 2]",
            json.dumps({"ts": T0, "route": "/a", "latency_ms": 1, "status": 200}),
            json.dumps({"ts": "soon", "service": "a", "route": "/a", "latency_ms": 1, "status": 200}),
            json.dumps({"ts": T0, "service": "a", "route": "/a", "latency_ms": -1, "status": 200}),
            json.dumps({"ts": T0, "service": "a", "route": "/a", "latency_ms": 1, "status": "200"}),
            json.dumps({"ts": True, "service": "a", "route": "/a", "latency_ms": 1, "status": 200}),
            '{"ts": NaN, "service": "a", "route": "/a", "latency_ms": 1, "status": 200}',
        ]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(MalformedRecord):
                parse_record(text)


class TestAlertEvaluation(unittest.TestCase):
    def test_page_requires_both_windows(self) -> None:
        alert = evaluate_alerts("api", "/", stats_with_burns(**{"5m": 14.4, "1h": 14.4, "6h": 1.0}))
        self.assertIsNotNone(alert)
        self.assertEqual(alert.severity, PAGE)
        self.assertIsNone(
            evaluate_alerts("api", "/", stats_with_burns(**{"5m": 100.0, "1h": 14.3, "6h": 1.0}))
        )
        self.assertIsNone(
            evaluate_alerts("api", "/", stats_with_burns(**{"5m": 14.3, "1h": 20.0, "6h": 1.0}))
        )

    def test_ticket_threshold(self) -> None:
        alert = evaluate_alerts("api", "/", stats_with_burns(**{"5m": 0.0, "1h": 6.0, "6h": 6.0}))
        self.assertEqual(alert.severity, TICKET)
        self.assertEqual((alert.long_window, alert.short_window), ("6h", "1h"))
        self.assertIsNone(
            evaluate_alerts("api", "/", stats_with_burns(**{"5m": 0.0, "1h": 6.0, "6h": 5.99}))
        )

    def test_page_takes_precedence(self) -> None:
        alert = evaluate_alerts("api", "/", stats_with_burns(**{"5m": 20.0, "1h": 20.0, "6h": 20.0}))
        self.assertEqual(alert.severity, PAGE)

    def test_custom_rules(self) -> None:
        rules = [AlertRule(TICKET, "1h", "5m", 2.0)]
        stats = stats_with_burns(**{"5m": 2.0, "1h": 2.0, "6h": 0.0})
        self.assertEqual(evaluate_alerts("a", "/", stats, rules).severity, TICKET)


class TestLogAnalyzer(unittest.TestCase):
    def build(self) -> LogAnalyzer:
        lines = [
            line(T0 + 10, status=500, latency=200, service="api", route="/pay"),
            "",
            "garbage",
            line(T0 + 5, status=200, latency=20, service="api", route="/pay"),
            line(T0 + 20, status=200, latency=15, service="web", route="/"),
            line(T0 - 1000, status=200, latency=15, service="web", route="/"),
            '{"service": "api"}',
            line(T0 + 30, status=503, latency=300, service="api", route="/pay"),
        ]
        return LogAnalyzer(slo_target=0.99, lateness_s=60).ingest(lines)

    def test_grouping_and_counters(self) -> None:
        analyzer = self.build()
        self.assertEqual(sorted(analyzer.groups), [("api", "/pay"), ("web", "/")])
        self.assertEqual(analyzer.lines_read, 7)
        self.assertEqual(analyzer.malformed, 2)
        self.assertEqual(analyzer.late_dropped, 1)
        self.assertEqual(analyzer.records_accepted, 4)
        pay = analyzer.groups[("api", "/pay")].stats()[0]
        self.assertEqual((pay.requests, pay.errors), (3, 2))
        self.assertEqual((pay.p50_ms, pay.p95_ms), (200.0, 300.0))

    def test_alerts_fire_per_route(self) -> None:
        alerts = self.build().alerts()
        self.assertEqual([(a.service, a.route, a.severity) for a in alerts], [("api", "/pay", PAGE)])

    def test_healthy_traffic_has_no_alerts(self) -> None:
        analyzer = LogAnalyzer().ingest(line(T0 + i) for i in range(100))
        self.assertEqual(analyzer.alerts(), [])

    def test_ticket_from_slow_burn(self) -> None:
        # 1% errors against a 99.9% target burns at 10x: above ticket, below page.
        lines = [line(T0 + i, status=500 if i % 100 == 0 else 200) for i in range(3000)]
        alerts = LogAnalyzer(slo_target=0.999).ingest(lines).alerts()
        self.assertEqual([a.severity for a in alerts], [TICKET])

    def test_empty_input_digest(self) -> None:
        digest = LogAnalyzer().ingest([]).digest()
        self.assertEqual(digest["routes"], [])
        self.assertEqual(digest["alerts"], [])
        self.assertIn("No alerts firing.", render_markdown(digest))


class TestDigestRendering(unittest.TestCase):
    def lines(self):
        return [
            line(T0 + 1, status=500, latency=40, service="b", route="/x"),
            line(T0 + 2, status=200, latency=10, service="a", route="/y"),
            "{broken",
        ]

    def test_json_is_deterministic(self) -> None:
        first = render_json(LogAnalyzer().ingest(self.lines()).digest())
        second = render_json(LogAnalyzer().ingest(list(reversed(self.lines()))).digest())
        self.assertEqual(first, second)
        parsed = json.loads(first)
        self.assertEqual([r["service"] for r in parsed["routes"]], ["a", "b"])
        self.assertEqual(parsed["summary"]["malformed"], 1)
        self.assertEqual(parsed["alerts"][0]["severity"], PAGE)

    def test_markdown_output(self) -> None:
        digest = LogAnalyzer(slo_target=0.99).ingest(self.lines()).digest()
        expected = "\n".join(
            [
                "# SLO Incident Digest",
                "",
                "- SLO target: 0.99",
                "- Lateness horizon: 60.0s",
                "- Lines read: 3",
                "- Records accepted: 2",
                "- Malformed records: 1",
                "- Late events dropped: 0",
                "",
                "## Alerts",
                "",
                "| Severity | Service | Route | Windows | Burn rates | Threshold |",
                "| --- | --- | --- | --- | --- | --- |",
                "| PAGE | b | /x | 1h/5m | 100.0/100.0 | 14.4 |",
                "",
                "## Routes",
                "",
                "### a /y",
                "",
                "| Window | Requests | Errors | Error rate | p50 ms | p95 ms | p99 ms | Burn rate |",
                "| --- | --- | --- | --- | --- | --- | --- | --- |",
                "| 5m | 1 | 0 | 0.0 | 10.0 | 10.0 | 10.0 | 0.0 |",
                "| 1h | 1 | 0 | 0.0 | 10.0 | 10.0 | 10.0 | 0.0 |",
                "| 6h | 1 | 0 | 0.0 | 10.0 | 10.0 | 10.0 | 0.0 |",
                "",
                "### b /x",
                "",
                "| Window | Requests | Errors | Error rate | p50 ms | p95 ms | p99 ms | Burn rate |",
                "| --- | --- | --- | --- | --- | --- | --- | --- |",
                "| 5m | 1 | 1 | 1.0 | 40.0 | 40.0 | 40.0 | 100.0 |",
                "| 1h | 1 | 1 | 1.0 | 40.0 | 40.0 | 40.0 | 100.0 |",
                "| 6h | 1 | 1 | 1.0 | 40.0 | 40.0 | 40.0 | 100.0 |",
                "",
            ]
        )
        self.assertEqual(render_markdown(digest), expected)


if __name__ == "__main__":
    unittest.main()
