import json
import random
import unittest

from repo_ready.slo_log_analyzer_l23_a03 import (
    AlertPolicy,
    SloLogAnalyzer,
    analyze_jsonl,
    render_json,
    render_markdown,
)
from repo_ready.slo_windows_l23_a03 import SlidingWindowAggregator, burn_rate, nearest_rank

NOW = 100_000.0


def line(ts: object, latency: object = 10, status: object = 200, service="api", route="/a") -> str:
    return json.dumps(
        {"ts": ts, "service": service, "route": route, "latency_ms": latency, "status": status}
    )


def stats_by_window(report, service="api", route="/a"):
    for entry in report.routes:
        if (entry.service, entry.route) == (service, route):
            return {stats.window: stats for stats in entry.windows}
    raise AssertionError("route not found")


def burst(count: int, errors: int, start: float, step: float = 0.1) -> list[str]:
    return [
        line(start + i * step, status=500 if i < errors else 200) for i in range(count)
    ]


class TestNearestRank(unittest.TestCase):
    def test_exact_ranks(self) -> None:
        values = list(range(1, 101))
        self.assertEqual([nearest_rank(values, p) for p in (50, 95, 99)], [50, 95, 99])
        self.assertEqual(nearest_rank([10, 20, 30], 50), 20)
        self.assertEqual(nearest_rank([10, 20, 30], 95), 30)
        self.assertEqual(nearest_rank([7], 1), 7)

    def test_empty_and_invalid(self) -> None:
        self.assertIsNone(nearest_rank([], 50))
        with self.assertRaises(ValueError):
            nearest_rank([1], 0)
        with self.assertRaises(TypeError):
            nearest_rank([1], 99.9)


class TestBurnRate(unittest.TestCase):
    def test_exact_value(self) -> None:
        self.assertEqual(burn_rate(144, 10_000, 0.999), 14.4)
        self.assertEqual(burn_rate(1, 1000, 0.999), 1.0)

    def test_zero_traffic(self) -> None:
        self.assertEqual(burn_rate(0, 0, 0.999), 0.0)

    def test_invalid_target(self) -> None:
        with self.assertRaises(ValueError):
            burn_rate(1, 10, 1.0)


class TestSlidingWindows(unittest.TestCase):
    def test_window_boundaries_are_half_open(self) -> None:
        agg = SlidingWindowAggregator()
        agg.add(NOW - 300, 50.0, True)
        agg.add(NOW, 10.0, False)
        agg.add(NOW + 1, 99.0, True)
        five_min, hour, six_hours = agg.window_stats(NOW, 0.99)
        self.assertEqual((five_min.requests, five_min.errors), (1, 0))
        self.assertEqual((hour.requests, hour.errors), (2, 1))
        self.assertEqual(hour.p50_ms, 10.0)
        self.assertEqual(hour.p99_ms, 50.0)
        self.assertEqual(six_hours.burn_rate, 50.0)

    def test_prune_drops_old_samples(self) -> None:
        agg = SlidingWindowAggregator()
        for ts in (1.0, 2.0, 3.0):
            agg.add(ts, 1.0, False)
        agg.prune(2.0)
        self.assertEqual(len(agg), 1)


class TestBurnRateAlerts(unittest.TestCase):
    def analyze(self, lines):
        return analyze_jsonl(lines, slo_target=0.99, max_lateness_s=NOW)

    def test_page_fires_exactly_at_threshold(self) -> None:
        report = self.analyze(burst(1000, 144, NOW - 100))
        self.assertEqual([a.severity for a in report.alerts], ["page"])
        alert = report.alerts[0]
        self.assertEqual((alert.long_burn_rate, alert.short_burn_rate), (14.4, 14.4))
        self.assertEqual((alert.long_window, alert.short_window), ("1h", "5m"))

    def test_just_below_page_threshold_downgrades_to_ticket(self) -> None:
        report = self.analyze(burst(1000, 143, NOW - 100))
        self.assertEqual([a.severity for a in report.alerts], ["ticket"])
        self.assertAlmostEqual(report.alerts[0].long_burn_rate, 14.3)

    def test_short_spike_alone_does_not_page(self) -> None:
        background = burst(900, 0, NOW - 3000, step=1.0)
        spike = burst(100, 100, NOW - 100)
        report = self.analyze(background + spike)
        stats = stats_by_window(report)
        self.assertEqual(stats["5m"].burn_rate, 100.0)
        self.assertAlmostEqual(stats["1h"].burn_rate, 10.0)
        self.assertEqual([a.severity for a in report.alerts], ["ticket"])

    def test_recovered_long_burn_does_not_page(self) -> None:
        old_errors = burst(100, 100, NOW - 2000)
        healthy = burst(100, 0, NOW - 100)
        report = self.analyze(old_errors + healthy)
        stats = stats_by_window(report)
        self.assertEqual(stats["5m"].burn_rate, 0.0)
        self.assertEqual(stats["1h"].burn_rate, 50.0)
        self.assertEqual([a.severity for a in report.alerts], ["ticket"])

    def test_ticket_below_threshold_is_silent(self) -> None:
        report = self.analyze(burst(1000, 59, NOW - 100))
        self.assertEqual(report.alerts, ())

    def test_custom_policy_and_unknown_window(self) -> None:
        policy = AlertPolicy("page", "6h", "5m", 1.0)
        report = analyze_jsonl(burst(100, 2, NOW - 10), slo_target=0.99, policies=[policy])
        self.assertEqual([a.severity for a in report.alerts], ["page"])
        with self.assertRaises(ValueError):
            SloLogAnalyzer(policies=[AlertPolicy("page", "30m", "5m", 1.0)])


class TestOutOfOrder(unittest.TestCase):
    def test_late_events_within_horizon_are_accepted(self) -> None:
        analyzer = SloLogAnalyzer(max_lateness_s=60)
        analyzer.ingest(
            [line(NOW, latency=30), line(NOW - 59, latency=10), line(NOW - 60, latency=20)]
        )
        self.assertEqual((analyzer.accepted, analyzer.late), (3, 0))
        stats = stats_by_window(analyzer.report())
        self.assertEqual(stats["5m"].requests, 3)
        self.assertEqual(stats["5m"].p50_ms, 20.0)

    def test_events_beyond_horizon_are_dropped(self) -> None:
        analyzer = SloLogAnalyzer(max_lateness_s=60)
        analyzer.ingest([line(NOW), line(NOW - 61, status=500)])
        report = analyzer.report()
        self.assertEqual((report.accepted, report.late), (1, 1))
        self.assertEqual(stats_by_window(report)["6h"].errors, 0)

    def test_watermark_never_moves_backwards(self) -> None:
        analyzer = SloLogAnalyzer(max_lateness_s=10)
        analyzer.ingest([line(NOW), line(NOW - 5), line(NOW - 12)])
        self.assertEqual(analyzer.watermark, NOW)
        self.assertEqual(analyzer.late, 1)

    def test_shuffled_input_yields_identical_report(self) -> None:
        lines = [line(NOW - i, latency=i % 37, status=500 if i % 9 == 0 else 200) for i in range(200)]
        shuffled = list(lines)
        random.Random(7).shuffle(shuffled)
        options = {"max_lateness_s": 300}
        self.assertEqual(
            render_json(analyze_jsonl(lines, **options)),
            render_json(analyze_jsonl(shuffled, **options)),
        )


class TestMalformedLines(unittest.TestCase):
    def test_malformed_records_are_counted(self) -> None:
        bad = [
            "{not json",
            "[1, 2]",
            '"text"',
            json.dumps({"ts": NOW, "service": "api", "route": "/a", "latency_ms": 1}),
            line(NOW, status=True),
            line(NOW, status=700),
            line(NOW, latency=-1),
            line(NOW, latency="fast"),
            '{"ts": 1, "service": "api", "route": "/a", "latency_ms": NaN, "status": 200}',
            line("2026-01-01T00:00:00"),
            line("yesterday"),
            line(True),
            line(NOW, service=""),
            line(NOW, route=None),
            "[" * 100_000,
        ]
        analyzer = SloLogAnalyzer()
        analyzer.ingest(bad + ["", "   \n", line(NOW)])
        self.assertEqual(analyzer.malformed, len(bad))
        self.assertEqual(analyzer.accepted, 1)

    def test_iso_timestamps_are_accepted(self) -> None:
        report = analyze_jsonl([line("2026-01-01T00:00:00Z"), line("2026-01-01T01:00:00+01:00")])
        self.assertEqual(report.malformed, 0)
        self.assertEqual(report.evaluated_at, 1767225600.0)
        self.assertEqual(stats_by_window(report)["5m"].requests, 2)


class TestZeroTraffic(unittest.TestCase):
    def test_empty_input(self) -> None:
        report = analyze_jsonl([])
        self.assertIsNone(report.evaluated_at)
        self.assertEqual((report.routes, report.alerts), ((), ()))
        self.assertIn("No traffic recorded.", render_markdown(report))
        self.assertIsNone(json.loads(render_json(report))["evaluated_at"])

    def test_idle_windows_report_zeroes(self) -> None:
        report = analyze_jsonl(
            [line(NOW - 7200, status=500), line(NOW, service="web")], slo_target=0.99
        )
        stats = stats_by_window(report)
        for window in ("5m", "1h"):
            self.assertEqual(stats[window].requests, 0)
            self.assertEqual(stats[window].error_rate, 0.0)
            self.assertEqual(stats[window].burn_rate, 0.0)
            self.assertIsNone(stats[window].p95_ms)
        self.assertEqual(stats["6h"].burn_rate, 100.0)
        self.assertEqual(report.alerts, ())

    def test_evaluation_after_all_traffic(self) -> None:
        report = analyze_jsonl([line(NOW, status=500)], now=NOW + 86_400)
        self.assertTrue(all(s.requests == 0 for s in report.routes[0].windows))


class TestDigest(unittest.TestCase):
    LINES = [
        line(NOW - 10, latency=120, status=503, service="billing", route="/pay"),
        line(NOW - 5, latency=80, service="billing", route="/pay"),
        line(NOW, latency=15, service="api", route="/a|b"),
        "garbage",
    ]

    def test_groups_sorted_per_service_and_route(self) -> None:
        report = analyze_jsonl(self.LINES)
        self.assertEqual(
            [(r.service, r.route) for r in report.routes], [("api", "/a|b"), ("billing", "/pay")]
        )

    def test_markdown_is_exact(self) -> None:
        expected = "\n".join(
            [
                "# SLO Incident Digest",
                "",
                "- Evaluated at: 1970-01-02T03:46:40Z",
                "- SLO target: 99.900%",
                "- Records: 3 accepted, 1 malformed, 0 late (lateness horizon 60s)",
                "",
                "## Alerts",
                "",
                "| Severity | Service | Route | Windows | Long burn | Short burn | Threshold |",
                "| --- | --- | --- | --- | --- | --- | --- |",
                "| PAGE | billing | /pay | 1h/5m | 500.00 | 500.00 | 14.4 |",
                "",
                "## Route metrics",
                "",
                "| Service | Route | Window | Requests | Errors | Error rate "
                "| p50 ms | p95 ms | p99 ms | Burn rate |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
                "| api | /a\\|b | 5m | 1 | 0 | 0.00% | 15.0 | 15.0 | 15.0 | 0.00 |",
                "| api | /a\\|b | 1h | 1 | 0 | 0.00% | 15.0 | 15.0 | 15.0 | 0.00 |",
                "| api | /a\\|b | 6h | 1 | 0 | 0.00% | 15.0 | 15.0 | 15.0 | 0.00 |",
                "| billing | /pay | 5m | 2 | 1 | 50.00% | 80.0 | 120.0 | 120.0 | 500.00 |",
                "| billing | /pay | 1h | 2 | 1 | 50.00% | 80.0 | 120.0 | 120.0 | 500.00 |",
                "| billing | /pay | 6h | 2 | 1 | 50.00% | 80.0 | 120.0 | 120.0 | 500.00 |",
                "",
            ]
        )
        self.assertEqual(render_markdown(analyze_jsonl(self.LINES)), expected)

    def test_json_is_stable_and_complete(self) -> None:
        first = render_json(analyze_jsonl(self.LINES))
        self.assertEqual(first, render_json(analyze_jsonl(self.LINES)))
        data = json.loads(first)
        self.assertEqual(list(data), sorted(data))
        self.assertEqual(data["malformed"], 1)
        self.assertEqual(data["alerts"][0]["severity"], "page")
        self.assertEqual(data["routes"][1]["windows"][0]["p95_ms"], 120.0)

    def test_no_alerts_message(self) -> None:
        markdown = render_markdown(analyze_jsonl([line(NOW)]))
        self.assertIn("No alerts firing.", markdown)


if __name__ == "__main__":
    unittest.main()
