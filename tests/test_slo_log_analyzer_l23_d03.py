import json
import unittest

from repo_ready.slo_log_analyzer_l23_d03 import (
    PAGE,
    TICKET,
    LogAnalyzer,
    build_digest,
    parse_record,
    render_json,
    render_markdown,
)
from repo_ready.slo_windows_l23_d03 import (
    SlidingWindowAggregator,
    burn_rate,
    nearest_rank_percentile,
)

BASE = 1_700_000_000


def line(ts, service="api", route="/users", latency_ms=10, status=200) -> str:
    return json.dumps(
        {"ts": ts, "service": service, "route": route, "latency_ms": latency_ms, "status": status}
    )


def traffic(start, count, errors, step=1, **kwargs) -> list[str]:
    """``count`` requests one ``step`` apart, the first ``errors`` of them failing."""
    return [
        line(start + i * step, status=500 if i < errors else 200, **kwargs) for i in range(count)
    ]


class TestPercentiles(unittest.TestCase):
    def test_nearest_rank_exact_values(self) -> None:
        values = list(range(1, 101))
        self.assertEqual(nearest_rank_percentile(values, 50), 50)
        self.assertEqual(nearest_rank_percentile(values, 95), 95)
        self.assertEqual(nearest_rank_percentile(values, 99), 99)

    def test_nearest_rank_rounds_rank_up(self) -> None:
        values = [15, 20, 35, 40, 50]
        self.assertEqual(nearest_rank_percentile(values, 50), 35)
        self.assertEqual(nearest_rank_percentile(values, 95), 50)
        self.assertEqual(nearest_rank_percentile([3, 1, 2], 50), 2)

    def test_empty_and_invalid(self) -> None:
        self.assertIsNone(nearest_rank_percentile([], 99))
        with self.assertRaises(ValueError):
            nearest_rank_percentile([1], 0)


class TestBurnRate(unittest.TestCase):
    def test_burn_rate_is_error_rate_over_budget(self) -> None:
        self.assertAlmostEqual(burn_rate(1, 1000, 0.999), 1.0)
        self.assertAlmostEqual(burn_rate(1, 100, 0.99), 1.0)
        self.assertAlmostEqual(burn_rate(5, 100, 0.99), 5.0)

    def test_zero_traffic_has_zero_burn(self) -> None:
        self.assertEqual(burn_rate(0, 0, 0.999), 0.0)

    def test_invalid_target(self) -> None:
        with self.assertRaises(ValueError):
            burn_rate(1, 10, 1.0)


class TestSlidingWindows(unittest.TestCase):
    def test_window_boundaries_are_half_open(self) -> None:
        agg = SlidingWindowAggregator(0.99)
        now = BASE + 21600
        agg.add(now - 300, 1, False)  # just outside 5m
        agg.add(now - 299, 2, True)
        agg.add(now - 3600, 3, False)  # just outside 1h
        agg.add(now - 21599, 4, False)
        self.assertEqual(agg.stats("5m", now).requests, 1)
        self.assertEqual(agg.stats("1h", now).requests, 2)
        self.assertEqual(agg.stats("6h", now).requests, 4)

    def test_stats_include_percentiles_and_burn(self) -> None:
        agg = SlidingWindowAggregator(0.9)
        for i in range(1, 11):
            agg.add(BASE + i, float(i * 10), i == 10)
        stats = agg.stats("5m", BASE + 10)
        self.assertEqual((stats.requests, stats.errors), (10, 1))
        self.assertEqual((stats.p50_ms, stats.p95_ms, stats.p99_ms), (50.0, 100.0, 100.0))
        self.assertAlmostEqual(stats.burn_rate, 1.0)

    def test_zero_traffic_window(self) -> None:
        agg = SlidingWindowAggregator(0.999)
        agg.add(BASE, 5, True)
        stats = agg.stats("5m", BASE + 3600)
        self.assertEqual((stats.requests, stats.errors), (0, 0))
        self.assertEqual((stats.error_rate, stats.burn_rate), (0.0, 0.0))
        self.assertIsNone(stats.p50_ms)
        self.assertEqual(agg.stats("6h", BASE + 3600).requests, 1)

    def test_evict_drops_events_beyond_largest_window(self) -> None:
        agg = SlidingWindowAggregator(0.999)
        agg.add(BASE, 1, False)
        agg.add(BASE + 100, 1, False)
        agg.evict(BASE + 21600)
        self.assertEqual(len(agg), 1)

    def test_insertion_order_does_not_matter(self) -> None:
        events = [(BASE + 5, 30.0, False), (BASE + 1, 10.0, True), (BASE + 3, 20.0, False)]
        forward, backward = SlidingWindowAggregator(0.99), SlidingWindowAggregator(0.99)
        for event in events:
            forward.add(*event)
        for event in reversed(events):
            backward.add(*event)
        self.assertEqual(forward.snapshot(BASE + 5), backward.snapshot(BASE + 5))


class TestParsing(unittest.TestCase):
    def test_parses_iso_and_epoch_timestamps(self) -> None:
        iso = parse_record(line("2023-11-14T22:13:20Z", status=503))
        epoch = parse_record(line(BASE))
        naive = parse_record(line("2023-11-14T22:13:20"))
        self.assertEqual(iso.timestamp, BASE)
        self.assertEqual(epoch.timestamp, BASE)
        self.assertEqual(naive.timestamp, BASE)
        self.assertTrue(iso.is_error)
        self.assertFalse(epoch.is_error)

    def test_malformed_lines_are_counted_not_raised(self) -> None:
        analyzer = LogAnalyzer()
        bad = [
            "{not json",
            "[1, 2]",
            '"text"',
            json.dumps({"ts": BASE, "service": "api", "route": "/x", "latency_ms": 1}),
            line(BASE, service=""),
            line(BASE, latency_ms=-1),
            line(BASE, latency_ms="fast"),
            line(BASE, status=True),
            line("yesterday"),
            line(None),
            json.dumps({"ts": BASE, "service": "api", "route": "/x", "latency_ms": float("nan"), "status": 200}),
        ]
        analyzer.ingest(bad + ["", "   ", line(BASE)])
        self.assertEqual(analyzer.malformed, len(bad))
        self.assertEqual(analyzer.accepted, 1)
        self.assertEqual(analyzer.lines_read, len(bad) + 1)


class TestAnalyzer(unittest.TestCase):
    def test_groups_by_service_and_route(self) -> None:
        analyzer = LogAnalyzer()
        analyzer.ingest(
            [
                line(BASE, service="api", route="/a"),
                line(BASE + 1, service="api", route="/b"),
                line(BASE + 2, service="web", route="/a"),
                line(BASE + 3, service="api", route="/a"),
            ]
        )
        stats = analyzer.window_stats()
        self.assertEqual(list(stats), [("api", "/a"), ("api", "/b"), ("web", "/a")])
        self.assertEqual(stats[("api", "/a")]["5m"].requests, 2)

    def test_out_of_order_within_lateness_is_accepted(self) -> None:
        analyzer = LogAnalyzer(lateness_s=60)
        analyzer.ingest([line(BASE + 100), line(BASE + 50, status=500), line(BASE + 40)])
        self.assertEqual(analyzer.accepted, 3)
        self.assertEqual(analyzer.late_dropped, 0)
        self.assertEqual(analyzer.watermark, BASE + 100)
        self.assertEqual(analyzer.window_stats()[("api", "/users")]["5m"].errors, 1)

    def test_events_beyond_lateness_are_dropped(self) -> None:
        analyzer = LogAnalyzer(lateness_s=60)
        analyzer.ingest([line(BASE + 100), line(BASE + 39), line(BASE + 101)])
        self.assertEqual(analyzer.accepted, 2)
        self.assertEqual(analyzer.late_dropped, 1)

    def test_zero_lateness_rejects_any_older_event(self) -> None:
        analyzer = LogAnalyzer(lateness_s=0)
        analyzer.ingest([line(BASE + 10), line(BASE + 10), line(BASE + 9)])
        self.assertEqual((analyzer.accepted, analyzer.late_dropped), (2, 1))

    def test_idle_group_reports_zero_traffic(self) -> None:
        analyzer = LogAnalyzer()
        analyzer.ingest([line(BASE, route="/old", status=500), line(BASE + 7200, route="/new")])
        old = analyzer.window_stats()[("api", "/old")]
        self.assertEqual(old["5m"].requests, 0)
        self.assertEqual(old["1h"].burn_rate, 0.0)
        self.assertEqual(old["6h"].errors, 1)
        self.assertEqual(analyzer.evaluate_alerts(), [])

    def test_empty_input(self) -> None:
        analyzer = LogAnalyzer()
        self.assertEqual(analyzer.window_stats(), {})
        self.assertEqual(analyzer.evaluate_alerts(), [])

    def test_invalid_configuration(self) -> None:
        with self.assertRaises(ValueError):
            LogAnalyzer(slo_target=0)
        with self.assertRaises(ValueError):
            LogAnalyzer(lateness_s=-1)


class TestAlerts(unittest.TestCase):
    # slo_target 0.99 gives a 1% budget: burn rate = error percentage.

    def test_page_when_short_and_long_windows_burn_fast(self) -> None:
        analyzer = LogAnalyzer(slo_target=0.99)
        analyzer.ingest(traffic(BASE, 100, 15))  # 15% errors -> burn 15 >= 14.4
        alerts = analyzer.evaluate_alerts()
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0].severity, PAGE)
        self.assertEqual((alerts[0].long_window, alerts[0].short_window), ("1h", "5m"))
        self.assertAlmostEqual(alerts[0].short_burn_rate, 15.0)

    def test_page_threshold_is_inclusive(self) -> None:
        analyzer = LogAnalyzer(slo_target=0.99)
        analyzer.ingest(traffic(BASE, 1000, 143, step=0.1))  # burn 14.3
        self.assertEqual([a.severity for a in analyzer.evaluate_alerts()], [TICKET])
        analyzer = LogAnalyzer(slo_target=0.99)
        analyzer.ingest(traffic(BASE, 1000, 144, step=0.1))  # burn exactly 14.4
        self.assertEqual([a.severity for a in analyzer.evaluate_alerts()], [PAGE])

    def test_below_page_but_above_ticket_threshold(self) -> None:
        analyzer = LogAnalyzer(slo_target=0.99)
        analyzer.ingest(traffic(BASE, 100, 10))  # burn 10: ticket, not page
        alerts = analyzer.evaluate_alerts()
        self.assertEqual([a.severity for a in alerts], [TICKET])
        self.assertEqual((alerts[0].long_window, alerts[0].short_window), ("6h", "1h"))

    def test_below_ticket_threshold_is_quiet(self) -> None:
        analyzer = LogAnalyzer(slo_target=0.99)
        analyzer.ingest(traffic(BASE, 100, 5))
        self.assertEqual(analyzer.evaluate_alerts(), [])

    def test_recovered_spike_does_not_page(self) -> None:
        analyzer = LogAnalyzer(slo_target=0.99)
        # A burst of errors 30 minutes ago, healthy traffic in the last 5 minutes.
        analyzer.ingest(traffic(BASE, 100, 100))
        analyzer.ingest(traffic(BASE + 1800, 100, 0))
        alerts = analyzer.evaluate_alerts()
        self.assertEqual([a.severity for a in alerts], [TICKET])

    def test_short_spike_without_long_window_burn_does_not_page(self) -> None:
        analyzer = LogAnalyzer(slo_target=0.99)
        analyzer.ingest(traffic(BASE, 3000, 0))  # lots of healthy traffic
        analyzer.ingest(traffic(BASE + 3000, 60, 60))  # 20% errors in the last 5m
        stats = analyzer.window_stats()[("api", "/users")]
        self.assertGreaterEqual(stats["5m"].burn_rate, 14.4)
        self.assertLess(stats["1h"].burn_rate, 6.0)
        self.assertEqual(analyzer.evaluate_alerts(), [])


class TestDigest(unittest.TestCase):
    def build(self, lines) -> LogAnalyzer:
        analyzer = LogAnalyzer(slo_target=0.99)
        analyzer.ingest(lines)
        return analyzer

    def sample(self) -> list[str]:
        return (
            traffic(BASE, 50, 10, service="checkout", route="/pay", latency_ms=120)
            + traffic(BASE, 50, 0, service="api", route="/users")
            + ["garbage"]
        )

    def test_json_digest_content(self) -> None:
        digest = json.loads(render_json(build_digest(self.build(self.sample()))))
        self.assertEqual(digest["evaluated_at"], "2023-11-14T22:14:09Z")
        self.assertEqual(digest["ingest"]["malformed"], 1)
        self.assertEqual(digest["ingest"]["accepted"], 100)
        self.assertEqual([g["service"] for g in digest["groups"]], ["api", "checkout"])
        self.assertEqual(digest["alerts"][0]["severity"], PAGE)
        self.assertEqual(digest["alerts"][0]["service"], "checkout")
        self.assertEqual(digest["groups"][1]["windows"]["5m"]["p99_ms"], 120.0)

    def test_reports_are_deterministic_regardless_of_order(self) -> None:
        lines = self.sample()
        shuffled = lines[1::2] + lines[::2]
        first = build_digest(self.build(lines))
        second = build_digest(self.build(shuffled))
        self.assertEqual(render_json(first), render_json(second))
        self.assertEqual(render_markdown(first), render_markdown(second))

    def test_markdown_layout(self) -> None:
        markdown = render_markdown(build_digest(self.build(self.sample())))
        self.assertTrue(markdown.startswith("# SLO incident digest\n"))
        self.assertIn("| PAGE | checkout | /pay | 1h/5m | 20.00/20.00 | 14.4 |", markdown)
        self.assertIn("| api | /users | 5m | 50 | 0 | 0.00 | 10 | 10 | 10 |", markdown)
        self.assertIn("malformed: 1", markdown)

    def test_empty_digest(self) -> None:
        digest = build_digest(LogAnalyzer())
        markdown = render_markdown(digest)
        self.assertIsNone(digest["evaluated_at"])
        self.assertIn("No alerts firing.", markdown)
        self.assertIn("No traffic recorded.", markdown)
        self.assertEqual(render_json(digest), render_json(build_digest(LogAnalyzer())))


if __name__ == "__main__":
    unittest.main()
