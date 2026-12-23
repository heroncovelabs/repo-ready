import json
import unittest

from repo_ready.slo_log_analyzer_l23_a03 import (
    INVALID_FIELD,
    INVALID_JSON,
    MISSING_FIELD,
    NOT_OBJECT,
    PAGE,
    TICKET,
    AlertRule,
    SloLogAnalyzer,
    render_json,
    render_markdown,
)
from repo_ready.slo_windows_l23_a03 import (
    Event,
    SlidingWindowAggregator,
    burn_rate,
    nearest_rank_percentile,
)

T0 = 1_700_000_000


def record(ts, status=200, latency=10, service="api", route="/orders"):
    return json.dumps(
        {"timestamp": ts, "service": service, "route": route, "latency_ms": latency, "status": status}
    )


def traffic(start, count, errors, step=1, **kwargs):
    """``count`` lines ``step`` seconds apart; the first ``errors`` are 5xx."""
    return [record(start + i * step, status=500 if i < errors else 200, **kwargs) for i in range(count)]


class TestPercentiles(unittest.TestCase):
    def test_nearest_rank_exact_values(self) -> None:
        values = list(range(1, 101))
        self.assertEqual(nearest_rank_percentile(values, 50), 50)
        self.assertEqual(nearest_rank_percentile(values, 95), 95)
        self.assertEqual(nearest_rank_percentile(values, 99), 99)
        self.assertEqual(nearest_rank_percentile(values, 100), 100)

    def test_nearest_rank_small_sample(self) -> None:
        values = [15, 20, 35, 40, 50]
        self.assertEqual(nearest_rank_percentile(values, 50), 35)
        self.assertEqual(nearest_rank_percentile(values, 95), 50)
        self.assertEqual(nearest_rank_percentile([7], 1), 7)

    def test_empty_and_invalid(self) -> None:
        self.assertIsNone(nearest_rank_percentile([], 99))
        with self.assertRaises(ValueError):
            nearest_rank_percentile([1], 0)
        with self.assertRaises(ValueError):
            nearest_rank_percentile([1], 101)


class TestBurnRate(unittest.TestCase):
    def test_burn_rate(self) -> None:
        self.assertAlmostEqual(burn_rate(1, 100, 0.99), 1.0)
        self.assertAlmostEqual(burn_rate(10, 100, 0.99), 10.0)
        self.assertEqual(burn_rate(0, 100, 0.99), 0.0)

    def test_zero_traffic_has_no_division_error(self) -> None:
        self.assertEqual(burn_rate(0, 0, 0.999), 0.0)

    def test_invalid_target(self) -> None:
        for target in (0, 1, 1.5):
            with self.assertRaises(ValueError):
                burn_rate(1, 1, target)


class TestSlidingWindowAggregator(unittest.TestCase):
    def test_windows_are_half_open_and_sized(self) -> None:
        agg = SlidingWindowAggregator(0.99)
        for offset in (0, 3600, 3601, 21000, 21600):
            agg.add(Event(T0 + offset, latency_ms=offset, is_error=False))
        now = T0 + 21600
        stats = agg.all_stats(now)
        self.assertEqual(list(stats), ["5m", "1h", "6h"])
        self.assertEqual(stats["5m"].requests, 1)
        self.assertEqual(stats["1h"].requests, 2)
        # T0 sits exactly 6h before now and is excluded.
        self.assertEqual(stats["6h"].requests, 4)
        self.assertEqual(stats["6h"].p50_ms, 3601)

    def test_out_of_order_insert_matches_sorted_insert(self) -> None:
        ordered, shuffled = SlidingWindowAggregator(0.99), SlidingWindowAggregator(0.99)
        events = [Event(T0 + i, latency_ms=i * 3 % 17, is_error=i % 4 == 0) for i in range(40)]
        for event in events:
            ordered.add(event)
        for event in reversed(events):
            shuffled.add(event)
        self.assertEqual(ordered.all_stats(T0 + 40), shuffled.all_stats(T0 + 40))

    def test_zero_traffic_window(self) -> None:
        agg = SlidingWindowAggregator(0.999)
        stats = agg.stats("5m", T0)
        self.assertEqual((stats.requests, stats.errors), (0, 0))
        self.assertEqual((stats.error_rate, stats.burn_rate), (0.0, 0.0))
        self.assertIsNone(stats.p99_ms)

    def test_prune_drops_events_outside_longest_window(self) -> None:
        agg = SlidingWindowAggregator(0.99)
        agg.add(Event(T0, 1, False))
        agg.add(Event(T0 + 21600, 1, False))
        agg.prune(T0 + 21600)
        self.assertEqual(len(agg), 1)

    def test_invalid_configuration(self) -> None:
        with self.assertRaises(ValueError):
            SlidingWindowAggregator(1.0)
        with self.assertRaises(ValueError):
            SlidingWindowAggregator(0.99, windows={})


class TestIngestion(unittest.TestCase):
    def test_groups_by_service_and_route(self) -> None:
        analyzer = SloLogAnalyzer(slo_target=0.99)
        analyzer.ingest(
            [
                record(T0, service="web", route="/home"),
                record(T0 + 1, service="api", route="/orders", status=503),
                record(T0 + 2, service="api", route="/users"),
                record(T0 + 3, service="api", route="/orders"),
            ]
        )
        stats = analyzer.window_stats()
        self.assertEqual(list(stats), [("api", "/orders"), ("api", "/users"), ("web", "/home")])
        orders = stats[("api", "/orders")]["5m"]
        self.assertEqual((orders.requests, orders.errors), (2, 1))
        self.assertAlmostEqual(orders.burn_rate, 50.0)

    def test_malformed_lines_are_counted_not_raised(self) -> None:
        analyzer = SloLogAnalyzer()
        good = json.loads(record(T0))
        analyzer.ingest(
            [
                "{not json",
                "[1, 2]",
                "",
                "   \n",
                json.dumps({k: v for k, v in good.items() if k != "status"}),
                json.dumps({**good, "latency_ms": -1}),
                json.dumps({**good, "latency_ms": "fast"}),
                json.dumps({**good, "status": True}),
                json.dumps({**good, "status": 700}),
                json.dumps({**good, "service": ""}),
                json.dumps({**good, "timestamp": "yesterday"}),
                json.dumps({**good, "timestamp": 1e300}),
                '{"timestamp": NaN, "service": "a", "route": "/", "latency_ms": 1, "status": 200}',
                record(T0),
            ]
        )
        self.assertEqual(analyzer.lines, 12)
        self.assertEqual(analyzer.accepted, 1)
        self.assertEqual(
            analyzer.malformed,
            {INVALID_JSON: 1, NOT_OBJECT: 1, MISSING_FIELD: 1, INVALID_FIELD: 8},
        )

    def test_iso_timestamps(self) -> None:
        analyzer = SloLogAnalyzer()
        analyzer.ingest([record("2023-11-14T22:13:20Z"), record("2023-11-14T22:13:21")])
        self.assertEqual(analyzer.accepted, 2)
        self.assertEqual(analyzer.watermark, T0 + 1)


class TestOutOfOrder(unittest.TestCase):
    def test_late_events_within_horizon_are_accepted(self) -> None:
        analyzer = SloLogAnalyzer(lateness_s=60)
        analyzer.ingest([record(T0 + 100), record(T0 + 40), record(T0 + 39)])
        self.assertEqual(analyzer.accepted, 2)
        self.assertEqual(analyzer.late, 1)
        self.assertEqual(analyzer.watermark, T0 + 100)

    def test_lateness_is_configurable(self) -> None:
        analyzer = SloLogAnalyzer(lateness_s=0)
        analyzer.ingest([record(T0 + 10), record(T0 + 10), record(T0 + 9)])
        self.assertEqual((analyzer.accepted, analyzer.late), (2, 1))
        with self.assertRaises(ValueError):
            SloLogAnalyzer(lateness_s=-1)

    def test_shuffled_input_within_horizon_matches_ordered(self) -> None:
        lines = traffic(T0, 50, errors=7, latency=5)
        shuffled = lines[25:] + lines[:25]
        ordered_analyzer, shuffled_analyzer = SloLogAnalyzer(lateness_s=60), SloLogAnalyzer(lateness_s=60)
        ordered_analyzer.ingest(lines)
        shuffled_analyzer.ingest(shuffled)
        self.assertEqual(shuffled_analyzer.late, 0)
        self.assertEqual(render_json(ordered_analyzer.digest()), render_json(shuffled_analyzer.digest()))


class TestAlerts(unittest.TestCase):
    def test_page_fires_on_fast_burn(self) -> None:
        analyzer = SloLogAnalyzer(slo_target=0.99)
        analyzer.ingest(traffic(T0, 100, errors=20))
        alerts = analyzer.evaluate_alerts()
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0].severity, PAGE)
        self.assertEqual((alerts[0].long_window, alerts[0].short_window), ("1h", "5m"))
        self.assertAlmostEqual(alerts[0].long_burn_rate, 20.0)

    def test_ticket_fires_on_slow_burn(self) -> None:
        analyzer = SloLogAnalyzer(slo_target=0.99)
        analyzer.ingest(traffic(T0, 100, errors=10, step=30))
        alerts = analyzer.evaluate_alerts()
        self.assertEqual([alert.severity for alert in alerts], [TICKET])

    def test_no_alert_below_thresholds(self) -> None:
        analyzer = SloLogAnalyzer(slo_target=0.99)
        analyzer.ingest(traffic(T0, 100, errors=5))
        self.assertEqual(analyzer.evaluate_alerts(), [])

    def test_short_window_must_also_burn(self) -> None:
        analyzer = SloLogAnalyzer(slo_target=0.99)
        # Errors early in the hour, then a clean recent 5 minutes.
        analyzer.ingest(traffic(T0, 100, errors=30) + traffic(T0 + 3000, 100, errors=0))
        severities = [alert.severity for alert in analyzer.evaluate_alerts()]
        self.assertEqual(severities, [TICKET])

    def test_threshold_is_inclusive(self) -> None:
        rules = [AlertRule(PAGE, long_window="1h", short_window="5m", threshold=1.0)]
        analyzer = SloLogAnalyzer(slo_target=0.5, alert_rules=rules)
        analyzer.ingest(traffic(T0, 2, errors=1))
        self.assertEqual([alert.severity for alert in analyzer.evaluate_alerts()], [PAGE])

    def test_unknown_rule_window_rejected(self) -> None:
        with self.assertRaises(ValueError):
            SloLogAnalyzer(alert_rules=[AlertRule(PAGE, "3d", "5m", 1.0)])

    def test_quiet_route_has_zero_traffic_windows(self) -> None:
        analyzer = SloLogAnalyzer(slo_target=0.99)
        analyzer.ingest([record(T0, status=500, route="/old")] + traffic(T0 + 7200, 10, errors=0))
        old = analyzer.window_stats()[("api", "/old")]
        self.assertEqual([old[label].requests for label in ("5m", "1h")], [0, 0])
        self.assertEqual(old["5m"].burn_rate, 0.0)
        self.assertEqual(old["6h"].requests, 1)
        # The old error still burns the 6h window, but the idle 1h window keeps the ticket quiet.
        self.assertEqual(analyzer.evaluate_alerts(), [])


class TestDigest(unittest.TestCase):
    def build(self, lines):
        analyzer = SloLogAnalyzer(slo_target=0.99)
        analyzer.ingest(lines)
        return analyzer.digest()

    def test_reports_are_deterministic(self) -> None:
        lines = (
            traffic(T0, 40, errors=12, route="/b", latency=30)
            + traffic(T0, 40, errors=0, service="web", route="/a")
            + ["garbage"]
        )
        first, second = self.build(lines), self.build(lines)
        self.assertEqual(render_json(first), render_json(second))
        self.assertEqual(render_markdown(first), render_markdown(second))

    def test_json_digest_content(self) -> None:
        digest = json.loads(render_json(self.build(traffic(T0, 100, errors=20) + ["{"])))
        self.assertEqual(digest["generated_at"], "2023-11-14T22:14:59+00:00")
        self.assertEqual(digest["counts"]["malformed"][INVALID_JSON], 1)
        self.assertEqual(digest["alerts"][0]["severity"], PAGE)
        window = digest["groups"][0]["windows"]["5m"]
        self.assertEqual(window["requests"], 100)
        self.assertEqual(window["burn_rate"], 20.0)
        self.assertEqual(window["p99_ms"], 10.0)

    def test_markdown_digest(self) -> None:
        markdown = render_markdown(self.build(traffic(T0, 100, errors=20, route="/pay") + ["[]"]))
        expected = "\n".join(
            [
                "# SLO Incident Digest",
                "",
                "- Generated at: 2023-11-14T22:14:59+00:00",
                "- SLO target: 0.99",
                "- Lines: 101 (accepted 100, late 0, malformed 1)",
                "",
                "## Alerts",
                "",
                "| Severity | Service | Route | Long window | Long burn | Short window | Short burn | Threshold |",
                "| --- | --- | --- | --- | --- | --- | --- | --- |",
                "| PAGE | api | /pay | 1h | 20 | 5m | 20 | 14.4 |",
                "",
                "## Malformed records",
                "",
                "| Reason | Count |",
                "| --- | --- |",
                "| not_object | 1 |",
                "",
                "## Service routes",
                "",
                "| Service | Route | Window | Requests | Errors | Error rate | Burn rate | p50 ms | p95 ms | p99 ms |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
                "| api | /pay | 5m | 100 | 20 | 0.2 | 20 | 10 | 10 | 10 |",
                "| api | /pay | 1h | 100 | 20 | 0.2 | 20 | 10 | 10 | 10 |",
                "| api | /pay | 6h | 100 | 20 | 0.2 | 20 | 10 | 10 | 10 |",
                "",
            ]
        )
        self.assertEqual(markdown, expected)

    def test_empty_digest(self) -> None:
        digest = self.build([])
        self.assertIsNone(digest["generated_at"])
        self.assertEqual(digest["groups"], [])
        markdown = render_markdown(digest)
        self.assertIn("No alerts firing.", markdown)
        self.assertIn("No traffic recorded.", markdown)
        self.assertNotIn("Malformed records", markdown)


if __name__ == "__main__":
    unittest.main()
