import io
import json
import unittest

from repo_ready.slo_log_analyzer_l23_c03 import (
    DEFAULT_RULES,
    AlertRule,
    LogAnalyzer,
    MalformedRecord,
    parse_record,
    render_json,
    render_markdown,
)
from repo_ready.slo_windows_l23_c03 import (
    SlidingWindowAggregator,
    burn_rate,
    nearest_rank_percentile,
)


def line(ts, service="api", route="/users", latency=10.0, status=200):
    return json.dumps(
        {"ts": ts, "service": service, "route": route, "latency_ms": latency, "status": status}
    )


def traffic(start, count, errors, step=1.0, service="api", route="/users"):
    """``count`` lines one ``step`` apart; the first ``errors`` of them are 500s."""
    return [
        line(start + i * step, service, route, latency=float(i + 1), status=500 if i < errors else 200)
        for i in range(count)
    ]


class TestNearestRankPercentile(unittest.TestCase):
    def test_exact_ranks(self) -> None:
        values = [float(v) for v in range(100, 0, -1)]
        self.assertEqual(nearest_rank_percentile(values, 50), 50.0)
        self.assertEqual(nearest_rank_percentile(values, 95), 95.0)
        self.assertEqual(nearest_rank_percentile(values, 99), 99.0)

    def test_never_interpolates(self) -> None:
        values = [15.0, 20.0, 35.0, 40.0, 50.0]
        self.assertEqual(nearest_rank_percentile(values, 40), 20.0)
        self.assertEqual(nearest_rank_percentile(values, 50), 35.0)
        self.assertEqual(nearest_rank_percentile(values, 100), 50.0)
        self.assertEqual(nearest_rank_percentile([7.0], 99), 7.0)

    def test_empty_and_invalid(self) -> None:
        self.assertIsNone(nearest_rank_percentile([], 50))
        with self.assertRaises(ValueError):
            nearest_rank_percentile([1.0], 0)


class TestBurnRate(unittest.TestCase):
    def test_burn_rate_relative_to_budget(self) -> None:
        self.assertAlmostEqual(burn_rate(5, 100, 0.99), 5.0)
        self.assertEqual(burn_rate(1, 2, 0.5), 1.0)

    def test_zero_traffic_has_zero_burn(self) -> None:
        self.assertEqual(burn_rate(0, 0, 0.999), 0.0)

    def test_invalid_target(self) -> None:
        with self.assertRaises(ValueError):
            burn_rate(1, 1, 1.0)


class TestSlidingWindowAggregator(unittest.TestCase):
    def test_window_boundaries(self) -> None:
        agg = SlidingWindowAggregator(0.99)
        agg.add(1000.0 - 300, 1.0, False)
        agg.add(1000.0 - 299, 2.0, True)
        agg.add(1000.0, 3.0, False)
        five = agg.stats("5m", 1000.0)
        self.assertEqual((five.total, five.errors), (2, 1))
        self.assertEqual(agg.stats("1h", 1000.0).total, 3)

    def test_out_of_order_inserts_match_in_order(self) -> None:
        events = [(float(t), float(t % 17), t % 5 == 0) for t in range(0, 600, 7)]
        ordered, shuffled = SlidingWindowAggregator(0.99), SlidingWindowAggregator(0.99)
        for event in events:
            ordered.add(*event)
        for event in reversed(events):
            shuffled.add(*event)
        for window in ("5m", "1h", "6h"):
            self.assertEqual(ordered.stats(window, 600.0), shuffled.stats(window, 600.0))

    def test_percentiles_and_burn(self) -> None:
        agg = SlidingWindowAggregator(0.99)
        for i in range(100):
            agg.add(float(i), float(i + 1), i < 2)
        stats = agg.stats("5m", 99.0)
        self.assertEqual((stats.p50, stats.p95, stats.p99), (50.0, 95.0, 99.0))
        self.assertAlmostEqual(stats.error_rate, 0.02)
        self.assertAlmostEqual(stats.burn_rate, 2.0)

    def test_zero_traffic_window(self) -> None:
        agg = SlidingWindowAggregator(0.999)
        agg.add(0.0, 5.0, True)
        stats = agg.stats("5m", 10_000.0)
        self.assertEqual((stats.total, stats.errors), (0, 0))
        self.assertEqual((stats.error_rate, stats.burn_rate), (0.0, 0.0))
        self.assertEqual((stats.p50, stats.p95, stats.p99), (None, None, None))
        self.assertEqual(agg.stats("6h", 10_000.0).total, 1)

    def test_events_older_than_largest_window_are_pruned(self) -> None:
        agg = SlidingWindowAggregator(0.99)
        agg.add(0.0, 1.0, False)
        agg.add(21_600.0, 1.0, False)
        self.assertEqual(len(agg), 1)

    def test_unknown_window(self) -> None:
        with self.assertRaises(ValueError):
            SlidingWindowAggregator(0.99).stats("2d", 0.0)


class TestParseRecord(unittest.TestCase):
    def test_iso_and_epoch_timestamps(self) -> None:
        self.assertEqual(parse_record(line("1970-01-01T00:01:40Z")).timestamp, 100.0)
        self.assertEqual(parse_record(line("1970-01-01T00:01:40")).timestamp, 100.0)
        self.assertEqual(parse_record(line(100)).timestamp, 100.0)

    def test_error_classification(self) -> None:
        self.assertTrue(parse_record(line(0, status=503)).is_error)
        self.assertFalse(parse_record(line(0, status=404)).is_error)

    def test_reasons(self) -> None:
        cases = {
            "{not json": "invalid_json",
            "[1, 2]": "not_object",
            json.dumps({"ts": 0, "service": "api"}): "missing_field",
            line("yesterday"): "invalid_field",
            line(0, service=""): "invalid_field",
            line(0, latency=-1): "invalid_field",
            line(0, latency=True): "invalid_field",
            line(0, status="200"): "invalid_field",
            line(0, status=700): "invalid_field",
        }
        for raw, reason in cases.items():
            with self.subTest(raw=raw):
                with self.assertRaises(MalformedRecord) as ctx:
                    parse_record(raw)
                self.assertEqual(ctx.exception.reason, reason)


class TestIngestion(unittest.TestCase):
    def test_malformed_lines_are_counted_not_raised(self) -> None:
        analyzer = LogAnalyzer()
        stream = io.StringIO(
            "\n".join([line(0), "{oops", "", "42", line(1, latency="slow"), line(2)]) + "\n"
        )
        analyzer.ingest(stream)
        self.assertEqual(analyzer.accepted, 2)
        self.assertEqual(analyzer.malformed_total, 3)
        self.assertEqual(
            dict(analyzer.malformed),
            {"invalid_json": 1, "not_object": 1, "invalid_field": 1},
        )

    def test_groups_by_service_and_route(self) -> None:
        analyzer = LogAnalyzer()
        analyzer.ingest(
            [
                line(0, "api", "/a"),
                line(1, "api", "/b"),
                line(2, "web", "/a"),
                line(3, "api", "/a"),
            ]
        )
        stats = analyzer.window_stats()
        self.assertEqual(list(stats), [("api", "/a"), ("api", "/b"), ("web", "/a")])
        self.assertEqual(stats[("api", "/a")]["5m"].total, 2)

    def test_out_of_order_within_lateness_is_accepted(self) -> None:
        analyzer = LogAnalyzer(lateness_s=60)
        analyzer.ingest([line(1000), line(950), line(940), line(939)])
        self.assertEqual(analyzer.accepted, 3)
        self.assertEqual(analyzer.late, 1)
        self.assertEqual(analyzer.watermark, 1000.0)
        self.assertEqual(analyzer.window_stats()[("api", "/users")]["5m"].total, 3)

    def test_zero_lateness_drops_any_older_record(self) -> None:
        analyzer = LogAnalyzer(lateness_s=0)
        analyzer.ingest([line(10), line(10), line(9)])
        self.assertEqual((analyzer.accepted, analyzer.late), (2, 1))

    def test_quiet_group_reports_zero_traffic(self) -> None:
        analyzer = LogAnalyzer()
        analyzer.ingest([line(0, route="/old", status=500), line(4000, route="/new")])
        old = analyzer.window_stats()[("api", "/old")]
        self.assertEqual(old["5m"].total, 0)
        self.assertEqual(old["1h"].burn_rate, 0.0)
        self.assertEqual(old["6h"].errors, 1)

    def test_empty_input(self) -> None:
        analyzer = LogAnalyzer()
        analyzer.ingest([])
        self.assertEqual(analyzer.window_stats(), {})
        self.assertEqual(analyzer.evaluate_alerts(), [])

    def test_invalid_configuration(self) -> None:
        with self.assertRaises(ValueError):
            LogAnalyzer(slo_target=0)
        with self.assertRaises(ValueError):
            LogAnalyzer(lateness_s=-1)
        with self.assertRaises(ValueError):
            LogAnalyzer(rules=(AlertRule("page", "3d", "5m", 1.0),))


class TestAlerts(unittest.TestCase):
    def severities(self, analyzer):
        return [(a.service, a.route, a.rule.severity) for a in analyzer.evaluate_alerts()]

    def test_page_when_both_windows_burn_fast(self) -> None:
        analyzer = LogAnalyzer(slo_target=0.99)
        analyzer.ingest(traffic(0, 100, errors=20))
        self.assertEqual(self.severities(analyzer), [("api", "/users", "page")])

    def test_ticket_when_burn_is_moderate(self) -> None:
        analyzer = LogAnalyzer(slo_target=0.99)
        analyzer.ingest(traffic(0, 100, errors=10))
        self.assertEqual(self.severities(analyzer), [("api", "/users", "ticket")])

    def test_no_alert_below_thresholds(self) -> None:
        analyzer = LogAnalyzer(slo_target=0.99)
        analyzer.ingest(traffic(0, 100, errors=5))
        self.assertEqual(self.severities(analyzer), [])

    def test_short_spike_alone_does_not_page(self) -> None:
        analyzer = LogAnalyzer(slo_target=0.99)
        analyzer.ingest(traffic(0, 1000, errors=0, step=3.0))
        analyzer.ingest(traffic(3000, 20, errors=20))
        windows = analyzer.window_stats()[("api", "/users")]
        self.assertGreater(windows["5m"].burn_rate, 14.4)
        self.assertLess(windows["1h"].burn_rate, 6.0)
        self.assertEqual(self.severities(analyzer), [])

    def test_threshold_is_inclusive(self) -> None:
        rule = AlertRule("page", "1h", "5m", threshold=2.0)
        analyzer = LogAnalyzer(slo_target=0.5, rules=(rule,))
        analyzer.ingest([line(0, status=500)])
        alerts = analyzer.evaluate_alerts()
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0].long_burn_rate, 2.0)

        below = LogAnalyzer(slo_target=0.5, rules=(rule,))
        below.ingest([line(0, status=500), line(1)])
        self.assertEqual(below.evaluate_alerts(), [])

    def test_alerts_per_route(self) -> None:
        analyzer = LogAnalyzer(slo_target=0.99)
        analyzer.ingest(traffic(0, 50, errors=50, route="/broken"))
        analyzer.ingest(traffic(0, 50, errors=0, route="/fine"))
        self.assertEqual(self.severities(analyzer), [("api", "/broken", "page")])

    def test_default_rules_order_page_first(self) -> None:
        self.assertEqual([r.severity for r in DEFAULT_RULES], ["page", "ticket"])


class TestDigest(unittest.TestCase):
    def build(self, lines):
        analyzer = LogAnalyzer(slo_target=0.99, lateness_s=120)
        analyzer.ingest(lines)
        return analyzer.build_digest()

    def sample(self):
        return (
            traffic(0, 20, errors=10, route="/checkout")
            + traffic(0, 10, errors=0, service="web", route="/")
            + ["not json"]
        )

    def test_reports_are_independent_of_arrival_order(self) -> None:
        lines = self.sample()
        forward, backward = self.build(lines), self.build(list(reversed(lines)))
        self.assertEqual(render_json(forward), render_json(backward))
        self.assertEqual(render_markdown(forward), render_markdown(backward))

    def test_json_digest_content(self) -> None:
        digest = json.loads(render_json(self.build(self.sample())))
        self.assertEqual(
            digest["records"],
            {"accepted": 30, "late": 0, "malformed": 1, "malformed_reasons": {"invalid_json": 1}},
        )
        self.assertEqual(digest["watermark"], 19.0)
        self.assertEqual(
            digest["alerts"],
            [
                {
                    "service": "api",
                    "route": "/checkout",
                    "severity": "page",
                    "long_window": "1h",
                    "short_window": "5m",
                    "threshold": 14.4,
                    "long_burn_rate": 50.0,
                    "short_burn_rate": 50.0,
                }
            ],
        )
        self.assertEqual(
            [(g["service"], g["route"]) for g in digest["groups"]],
            [("api", "/checkout"), ("web", "/")],
        )
        checkout = digest["groups"][0]["windows"]["5m"]
        self.assertEqual((checkout["p50"], checkout["p95"], checkout["p99"]), (10.0, 19.0, 20.0))

    def test_markdown_digest(self) -> None:
        markdown = render_markdown(self.build(self.sample()))
        self.assertTrue(markdown.startswith("# SLO Incident Digest\n"))
        self.assertIn("- Watermark: 1970-01-01T00:00:19+00:00\n", markdown)
        self.assertIn("- Records: 30 accepted, 0 late, 1 malformed\n  - invalid_json: 1\n", markdown)
        self.assertIn("| page | api | /checkout | 1h/5m | 50.0/50.0 | 14.4 |\n", markdown)
        self.assertIn("| api | /checkout | 5m | 20 | 10 | 50.0 | 10 | 19 | 20 |\n", markdown)
        self.assertIn("| web | / | 6h | 10 | 0 | 0.0 | 5 | 10 | 10 |\n", markdown)

    def test_empty_digest(self) -> None:
        markdown = render_markdown(LogAnalyzer().build_digest())
        self.assertIn("- Watermark: n/a\n", markdown)
        self.assertIn("No alerts firing.\n", markdown)
        self.assertTrue(markdown.endswith("No traffic recorded.\n"))


if __name__ == "__main__":
    unittest.main()
