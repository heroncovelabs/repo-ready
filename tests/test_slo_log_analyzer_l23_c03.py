import json
import unittest

from repo_ready.slo_log_analyzer_l23_c03 import (
    INVALID_JSON,
    INVALID_LABEL,
    INVALID_LATENCY,
    INVALID_STATUS,
    INVALID_TIMESTAMP,
    MISSING_FIELD,
    NOT_AN_OBJECT,
    PAGE,
    TICKET,
    AlertPolicy,
    LogAnalyzer,
    render_json,
    render_markdown,
)
from repo_ready.slo_windows_l23_c03 import (
    Sample,
    SlidingWindowAggregator,
    burn_rate,
    nearest_rank_percentile,
)

T0 = 1_767_225_600.0  # 2026-01-01T00:00:00Z


def line(ts, service="api", route="/users", latency=10.0, status=200, **extra) -> str:
    record = {"ts": ts, "service": service, "route": route, "latency_ms": latency, "status": status}
    record.update(extra)
    return json.dumps(record)


def traffic(start, end, step, error_every=0, **kwargs) -> list[str]:
    """One request every ``step`` seconds in [start, end); every n-th one fails."""
    lines = []
    for index, ts in enumerate(range(int(start), int(end), step)):
        failed = error_every and index % error_every == 0
        lines.append(line(ts, status=503 if failed else 200, **kwargs))
    return lines


class TestPercentilesAndBurnRate(unittest.TestCase):
    def test_nearest_rank_percentiles_are_exact_observed_values(self) -> None:
        values = list(range(100, 0, -1))
        self.assertEqual(nearest_rank_percentile(values, 50), 50)
        self.assertEqual(nearest_rank_percentile(values, 95), 95)
        self.assertEqual(nearest_rank_percentile(values, 99), 99)
        self.assertEqual(nearest_rank_percentile([15, 20, 35, 40, 50], 30), 20)
        self.assertEqual(nearest_rank_percentile([7.5], 99), 7.5)

    def test_percentile_of_empty_input_is_none(self) -> None:
        self.assertIsNone(nearest_rank_percentile([], 95))

    def test_percentile_rejects_out_of_range(self) -> None:
        with self.assertRaises(ValueError):
            nearest_rank_percentile([1.0], 0)
        with self.assertRaises(ValueError):
            nearest_rank_percentile([1.0], 101)

    def test_burn_rate(self) -> None:
        self.assertAlmostEqual(burn_rate(1, 1000, 0.999), 1.0)
        self.assertAlmostEqual(burn_rate(10, 100, 0.99), 10.0)
        self.assertEqual(burn_rate(0, 0, 0.999), 0.0)
        with self.assertRaises(ValueError):
            burn_rate(1, 10, 1.0)


class TestSlidingWindows(unittest.TestCase):
    def test_window_boundaries_are_half_open(self) -> None:
        agg = SlidingWindowAggregator(0.99)
        for ts in (T0 - 300, T0 - 299, T0):
            agg.add(Sample(ts, 1.0, False))
        self.assertEqual(agg.stats("5m", T0).total, 2)
        self.assertEqual(agg.stats("1h", T0).total, 3)

    def test_zero_traffic_window_has_no_division_error(self) -> None:
        agg = SlidingWindowAggregator(0.999)
        agg.add(Sample(T0, 5.0, True))
        stats = agg.stats("5m", T0 + 3600)
        self.assertEqual((stats.total, stats.errors), (0, 0))
        self.assertEqual(stats.error_rate, 0.0)
        self.assertEqual(stats.burn_rate, 0.0)
        self.assertIsNone(stats.p99_ms)
        self.assertEqual(agg.stats("6h", T0 + 3600).total, 1)

    def test_prune_keeps_only_largest_window(self) -> None:
        agg = SlidingWindowAggregator(0.999)
        agg.add(Sample(T0, 1.0, False))
        agg.add(Sample(T0 + 21600, 1.0, False))
        agg.prune(T0 + 21600)
        self.assertEqual(len(agg), 1)

    def test_out_of_order_insertion_matches_sorted_insertion(self) -> None:
        samples = [Sample(T0 + i, float(i), i % 3 == 0) for i in range(50)]
        ordered, shuffled = SlidingWindowAggregator(0.99), SlidingWindowAggregator(0.99)
        for sample in samples:
            ordered.add(sample)
        for sample in samples[1::2] + samples[::2]:
            shuffled.add(sample)
        self.assertEqual(ordered.all_stats(T0 + 49), shuffled.all_stats(T0 + 49))

    def test_unknown_window_rejected(self) -> None:
        with self.assertRaises(ValueError):
            SlidingWindowAggregator(0.99).stats("1d", T0)


class TestIngestion(unittest.TestCase):
    def test_groups_by_service_and_route(self) -> None:
        analyzer = LogAnalyzer()
        analyzer.ingest(
            [
                line(T0, route="/a", latency=10),
                line(T0 + 1, route="/a", latency=30),
                line(T0 + 2, route="/b", latency=20),
                line(T0 + 3, service="web", route="/a", latency=40, status=500),
            ]
        )
        stats = analyzer.group_stats()
        self.assertEqual(sorted(stats), [("api", "/a"), ("api", "/b"), ("web", "/a")])
        self.assertEqual(stats[("api", "/a")]["5m"].total, 2)
        self.assertEqual(stats[("api", "/a")]["5m"].p99_ms, 30.0)
        self.assertEqual(stats[("web", "/a")]["5m"].errors, 1)

    def test_iso_timestamps_and_error_flag(self) -> None:
        analyzer = LogAnalyzer()
        analyzer.ingest(
            [
                line("2026-01-01T00:00:00Z"),
                line("2026-01-01T00:00:01+00:00", status=200, error=True),
                line("2026-01-01T00:00:02"),
            ]
        )
        self.assertEqual(analyzer.watermark, T0 + 2)
        self.assertEqual(analyzer.group_stats()[("api", "/users")]["5m"].errors, 1)

    def test_malformed_lines_are_counted_without_crashing(self) -> None:
        analyzer = LogAnalyzer()
        analyzer.ingest(
            [
                "{not json",
                "[" * 100_000,
                "[1, 2]",
                json.dumps({"ts": T0, "service": "api"}),
                line("yesterday"),
                line(True),
                line(1e300),
                line(T0, latency=-1),
                line(T0, latency="fast"),
                line(T0, latency=10**400),
                line(T0, status="500"),
                line(T0, status=42),
                line(T0, service=""),
                line(T0, route=7),
                "",
                "   ",
                line(T0),
            ]
        )
        self.assertEqual(analyzer.accepted, 1)
        self.assertEqual(analyzer.total_lines, 15)
        self.assertEqual(
            dict(analyzer.malformed),
            {
                INVALID_JSON: 2,
                NOT_AN_OBJECT: 1,
                MISSING_FIELD: 1,
                INVALID_TIMESTAMP: 3,
                INVALID_LATENCY: 3,
                INVALID_STATUS: 2,
                INVALID_LABEL: 2,
            },
        )

    def test_out_of_order_within_lateness_is_accepted(self) -> None:
        analyzer = LogAnalyzer(lateness_s=30)
        self.assertTrue(analyzer.ingest_line(line(T0 + 100)))
        self.assertTrue(analyzer.ingest_line(line(T0 + 70, latency=99)))
        self.assertFalse(analyzer.ingest_line(line(T0 + 69)))
        self.assertEqual(analyzer.watermark, T0 + 100)
        self.assertEqual(analyzer.late_dropped, 1)
        stats = analyzer.group_stats()[("api", "/users")]["5m"]
        self.assertEqual(stats.total, 2)
        self.assertEqual(stats.p99_ms, 99.0)

    def test_zero_lateness_drops_any_regression(self) -> None:
        analyzer = LogAnalyzer(lateness_s=0)
        analyzer.ingest([line(T0 + 10), line(T0 + 10), line(T0 + 9)])
        self.assertEqual((analyzer.accepted, analyzer.late_dropped), (2, 1))

    def test_invalid_configuration_rejected(self) -> None:
        with self.assertRaises(ValueError):
            LogAnalyzer(lateness_s=-1)
        with self.assertRaises(ValueError):
            LogAnalyzer(slo_target=1.5)

    def test_empty_analyzer_has_no_groups_or_alerts(self) -> None:
        analyzer = LogAnalyzer()
        self.assertEqual(analyzer.group_stats(), {})
        self.assertEqual(analyzer.evaluate_alerts(), [])


class TestAlerts(unittest.TestCase):
    def test_page_fires_when_both_short_and_long_windows_burn_fast(self) -> None:
        # 10% errors against a 99.9% target is a 100x burn in every window.
        analyzer = LogAnalyzer(slo_target=0.999)
        analyzer.ingest(traffic(T0, T0 + 3600, 10, error_every=10))
        alerts = analyzer.evaluate_alerts()
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0].severity, PAGE)
        self.assertEqual((alerts[0].long_window, alerts[0].short_window), ("1h", "5m"))
        self.assertGreaterEqual(alerts[0].short_burn_rate, 14.4)

    def test_threshold_is_inclusive(self) -> None:
        # 50% errors against a 75% target is exactly a 2x burn in both windows.
        lines = traffic(T0, T0 + 3600, 3, error_every=2)
        at_threshold = LogAnalyzer(slo_target=0.75, policies=(AlertPolicy(PAGE, "1h", "5m", 2.0),))
        at_threshold.ingest(lines)
        alerts = at_threshold.evaluate_alerts()
        self.assertEqual([alert.severity for alert in alerts], [PAGE])
        self.assertEqual((alerts[0].long_burn_rate, alerts[0].short_burn_rate), (2.0, 2.0))

        above = LogAnalyzer(slo_target=0.75, policies=(AlertPolicy(PAGE, "1h", "5m", 2.001),))
        above.ingest(lines)
        self.assertEqual(above.evaluate_alerts(), [])

    def test_short_window_recovery_downgrades_page_to_ticket(self) -> None:
        analyzer = LogAnalyzer(slo_target=0.99)
        analyzer.ingest(traffic(T0, T0 + 3000, 10, error_every=2))
        analyzer.ingest(traffic(T0 + 3000, T0 + 3600, 10))
        stats = analyzer.group_stats()[("api", "/users")]
        self.assertEqual(stats["5m"].burn_rate, 0.0)
        self.assertGreater(stats["1h"].burn_rate, 14.4)
        self.assertEqual([alert.severity for alert in analyzer.evaluate_alerts()], [TICKET])

    def test_ticket_fires_for_slow_sustained_burn(self) -> None:
        # 8% errors at a 99% target is an 8x burn: above 6 (ticket), below 14.4 (page).
        lines = []
        for index, ts in enumerate(range(int(T0), int(T0 + 21600), 12)):
            lines.append(line(ts, status=500 if index % 25 < 2 else 200))
        analyzer = LogAnalyzer(slo_target=0.99)
        analyzer.ingest(lines)
        alerts = analyzer.evaluate_alerts()
        self.assertEqual([alert.severity for alert in alerts], [TICKET])
        self.assertAlmostEqual(alerts[0].long_burn_rate, 8.0)

    def test_below_thresholds_no_alert(self) -> None:
        analyzer = LogAnalyzer(slo_target=0.99)
        analyzer.ingest(traffic(T0, T0 + 3600, 10, error_every=50))  # 2% -> 2x burn
        self.assertEqual(analyzer.evaluate_alerts(), [])

    def test_alerts_for_idle_groups_clear_when_window_has_no_traffic(self) -> None:
        analyzer = LogAnalyzer(slo_target=0.99)
        analyzer.ingest(traffic(T0, T0 + 600, 10, error_every=1, route="/broken"))
        self.assertEqual([alert.route for alert in analyzer.evaluate_alerts()], ["/broken"])
        analyzer.ingest(traffic(T0 + 30000, T0 + 30060, 10, route="/healthy"))
        stats = analyzer.group_stats()[("api", "/broken")]
        self.assertEqual(stats["6h"].total, 0)
        self.assertEqual(stats["6h"].burn_rate, 0.0)
        self.assertEqual(analyzer.evaluate_alerts(), [])


class TestDigest(unittest.TestCase):
    def make_analyzer(self, order) -> LogAnalyzer:
        lines = [
            line(T0 + 1, route="/b", latency=5, status=500),
            line(T0 + 2, route="/a", latency=7),
            line(T0 + 3, service="web", route="/", latency=3),
            "garbage",
        ]
        analyzer = LogAnalyzer(slo_target=0.99, lateness_s=10)
        analyzer.ingest(lines[i] for i in order)
        return analyzer

    def test_report_is_independent_of_arrival_order(self) -> None:
        first = self.make_analyzer([0, 1, 2, 3])
        second = self.make_analyzer([3, 2, 1, 0])
        self.assertEqual(render_json(first.build_digest()), render_json(second.build_digest()))
        self.assertEqual(render_markdown(first.build_digest()), render_markdown(second.build_digest()))

    def test_json_digest_content(self) -> None:
        digest = json.loads(render_json(self.make_analyzer([0, 1, 2, 3]).build_digest()))
        self.assertEqual(digest["generated_at"], "2026-01-01T00:00:03Z")
        self.assertEqual(
            digest["records"],
            {"total_lines": 4, "accepted": 3, "late_dropped": 0, "malformed": {INVALID_JSON: 1}},
        )
        self.assertEqual(
            [(group["service"], group["route"]) for group in digest["groups"]],
            [("api", "/a"), ("api", "/b"), ("web", "/")],
        )
        self.assertEqual(
            digest["alerts"],
            [
                {
                    "service": "api",
                    "route": "/b",
                    "severity": PAGE,
                    "long_window": "1h",
                    "short_window": "5m",
                    "long_burn_rate": 100.0,
                    "short_burn_rate": 100.0,
                    "threshold": 14.4,
                }
            ],
        )

    def test_markdown_digest_snapshot(self) -> None:
        analyzer = LogAnalyzer(slo_target=0.99)
        analyzer.ingest([line(T0, latency=12.5, status=503), "nope"])
        expected = "\n".join(
            [
                "# SLO Incident Digest",
                "",
                "- Generated at: 2026-01-01T00:00:00Z",
                "- SLO target: 0.99",
                "- Lateness horizon: 60.0s",
                "- Lines: 2 total, 1 accepted, 1 malformed, 0 late",
                "  - invalid_json: 1",
                "",
                "## Alerts",
                "",
                "| Severity | Service | Route | Windows | Burn rates | Threshold |",
                "| --- | --- | --- | --- | --- | --- |",
                "| PAGE | api | /users | 1h/5m | 100.0/100.0 | 14.4 |",
                "",
                "## Windows",
                "",
                "| Service | Route | Window | Requests | Errors | Burn rate | p50 ms | p95 ms | p99 ms |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
                "| api | /users | 5m | 1 | 1 | 100.0 | 12.5 | 12.5 | 12.5 |",
                "| api | /users | 1h | 1 | 1 | 100.0 | 12.5 | 12.5 | 12.5 |",
                "| api | /users | 6h | 1 | 1 | 100.0 | 12.5 | 12.5 | 12.5 |",
                "",
            ]
        )
        self.assertEqual(render_markdown(analyzer.build_digest()), expected)

    def test_markdown_for_zero_traffic_window_and_no_alerts(self) -> None:
        analyzer = LogAnalyzer()
        analyzer.ingest([line(T0)])
        text = render_markdown(analyzer.build_digest(now=T0 + 7200))
        self.assertIn("No SLO alerts firing.", text)
        self.assertIn("| api | /users | 5m | 0 | 0 | 0.0 | - | - | - |", text)
        self.assertIn("| api | /users | 6h | 1 | 0 | 0.0 | 10.0 | 10.0 | 10.0 |", text)


if __name__ == "__main__":
    unittest.main()
