import io
import json
import unittest

from repo_ready.slo_log_analyzer_l23_c03 import (
    DEFAULT_POLICIES,
    INVALID_FIELD,
    INVALID_JSON,
    MISSING_FIELD,
    NOT_OBJECT,
    AlertPolicy,
    LogAnalyzer,
    MalformedRecord,
    parse_record,
    parse_timestamp,
    render_json,
    render_markdown,
)
from repo_ready.slo_windows_l23_c03 import (
    WINDOWS,
    Event,
    SlidingWindowAggregator,
    burn_rate,
    nearest_rank_percentile,
)

NOW = 1_700_000_000


def line(ts, service="api", route="/users", latency=10.0, status=200, **extra):
    record = {"ts": ts, "service": service, "route": route, "latency_ms": latency, "status": status}
    record.update(extra)
    return json.dumps(record)


def traffic(end, count, errors, *, spacing=1.0, service="api", route="/users"):
    """``count`` requests ending at ``end``; the last ``errors`` of them fail."""
    out = []
    for i in range(count):
        ts = end - (count - 1 - i) * spacing
        status = 500 if i >= count - errors else 200
        out.append(line(ts, service=service, route=route, latency=float(i + 1), status=status))
    return out


class TestPercentiles(unittest.TestCase):
    def test_nearest_rank_exact_values(self):
        values = list(range(1, 101))
        self.assertEqual(nearest_rank_percentile(values, 50), 50)
        self.assertEqual(nearest_rank_percentile(values, 95), 95)
        self.assertEqual(nearest_rank_percentile(values, 99), 99)
        self.assertEqual(nearest_rank_percentile(values, 100), 100)

    def test_nearest_rank_small_and_unsorted(self):
        values = [40, 10, 30, 20]
        self.assertEqual(nearest_rank_percentile(values, 50), 20)
        self.assertEqual(nearest_rank_percentile(values, 95), 40)
        self.assertEqual(nearest_rank_percentile([7], 1), 7)
        self.assertEqual(nearest_rank_percentile([3, 1, 2], 1), 1)

    def test_empty_and_invalid(self):
        self.assertIsNone(nearest_rank_percentile([], 99))
        with self.assertRaises(ValueError):
            nearest_rank_percentile([1], 0)
        with self.assertRaises(ValueError):
            nearest_rank_percentile([1], 101)
        with self.assertRaises(TypeError):
            nearest_rank_percentile([1], True)


class TestBurnRate(unittest.TestCase):
    def test_burn_rate(self):
        self.assertAlmostEqual(burn_rate(1, 100, 0.99), 1.0)
        self.assertAlmostEqual(burn_rate(10, 100, 0.99), 10.0)
        self.assertEqual(burn_rate(0, 100, 0.99), 0.0)

    def test_zero_traffic_does_not_divide(self):
        self.assertEqual(burn_rate(0, 0, 0.999), 0.0)

    def test_invalid_target(self):
        for target in (0, 1, 1.5, -0.1):
            with self.assertRaises(ValueError):
                burn_rate(1, 10, target)
        with self.assertRaises(TypeError):
            burn_rate(1, 10, "0.99")


class TestSlidingWindows(unittest.TestCase):
    def test_default_windows(self):
        self.assertEqual(WINDOWS, {"5m": 300, "1h": 3600, "6h": 21600})

    def test_window_boundaries_half_open(self):
        agg = SlidingWindowAggregator(slo_target=0.99, lateness_s=100_000)
        agg.add(Event(NOW, 5, False))
        agg.add(Event(NOW - 300, 6, True))  # exactly 5m old: outside 5m
        agg.add(Event(NOW - 299, 7, False))
        agg.add(Event(NOW - 3600, 8, True))  # outside 1h
        agg.add(Event(NOW - 21599, 9, False))
        stats = agg.stats_by_window()
        self.assertEqual(stats["5m"].total, 2)
        self.assertEqual(stats["5m"].errors, 0)
        self.assertEqual(stats["1h"].total, 3)
        self.assertEqual(stats["1h"].errors, 1)
        self.assertEqual(stats["6h"].total, 5)
        self.assertEqual(stats["6h"].errors, 2)
        self.assertEqual(stats["5m"].p50, 5)
        self.assertEqual(stats["6h"].p99, 9)
        self.assertAlmostEqual(stats["1h"].burn_rate, (1 / 3) / 0.01)

    def test_zero_traffic_window(self):
        agg = SlidingWindowAggregator(lateness_s=100_000)
        agg.add(Event(NOW - 1000, 5, True))
        stats = agg.stats_by_window()
        stats_5m = agg.stats_by_window(NOW)["5m"]
        self.assertEqual(stats["5m"].total, 1)
        self.assertEqual(stats_5m.total, 0)
        self.assertEqual(stats_5m.error_rate, 0.0)
        self.assertEqual(stats_5m.burn_rate, 0.0)
        self.assertIsNone(stats_5m.p50)
        self.assertIsNone(stats_5m.p99)

    def test_empty_aggregator(self):
        stats = SlidingWindowAggregator().window_stats()
        self.assertEqual([s.total for s in stats], [0, 0, 0])
        self.assertTrue(all(s.burn_rate == 0.0 for s in stats))

    def test_out_of_order_within_lateness(self):
        agg = SlidingWindowAggregator(lateness_s=60)
        self.assertTrue(agg.add(Event(NOW, 1, False)))
        self.assertTrue(agg.add(Event(NOW - 60, 2, False)))  # on the horizon
        self.assertFalse(agg.add(Event(NOW - 61, 3, False)))
        self.assertTrue(agg.add(Event(NOW - 30, 4, True)))
        self.assertEqual(agg.accepted, 3)
        self.assertEqual(agg.late_dropped, 1)
        self.assertEqual(agg.watermark, NOW)
        self.assertEqual(agg.stats_by_window()["5m"].errors, 1)

    def test_order_independent_results(self):
        events = [Event(NOW - i * 7 % 50, float(i), i % 3 == 0) for i in range(30)]
        a = SlidingWindowAggregator(lateness_s=100)
        b = SlidingWindowAggregator(lateness_s=100)
        a.extend(sorted(events, key=lambda e: e.timestamp))
        b.extend(events)
        self.assertEqual(a.window_stats(NOW), b.window_stats(NOW))

    def test_pruning_keeps_memory_bounded(self):
        agg = SlidingWindowAggregator({"5m": 300}, lateness_s=0)
        for i in range(2000):
            agg.add(Event(NOW + i, 1, False))
        self.assertLessEqual(len(agg), 301)
        self.assertEqual(agg.stats_by_window()["5m"].total, 300)

    def test_invalid_configuration(self):
        with self.assertRaises(ValueError):
            SlidingWindowAggregator({})
        with self.assertRaises(ValueError):
            SlidingWindowAggregator({"x": 0})
        with self.assertRaises(ValueError):
            SlidingWindowAggregator(lateness_s=-1)
        with self.assertRaises(ValueError):
            SlidingWindowAggregator(slo_target=1.0)


class TestParsing(unittest.TestCase):
    def test_parse_valid_record(self):
        record = parse_record(line(NOW, latency=12, status=503))
        self.assertEqual(record.service, "api")
        self.assertEqual(record.route, "/users")
        self.assertEqual(record.latency_ms, 12.0)
        self.assertTrue(record.is_error)

    def test_error_flag_overrides_status(self):
        self.assertFalse(parse_record(line(NOW, status=500, error=False)).is_error)
        record = json.dumps({"ts": NOW, "service": "a", "route": "/", "latency_ms": 1, "error": True})
        self.assertTrue(parse_record(record).is_error)

    def test_iso_timestamps(self):
        self.assertEqual(parse_timestamp("2023-11-14T22:13:20Z"), float(NOW))
        self.assertEqual(parse_timestamp("2023-11-14T23:13:20+01:00"), float(NOW))
        self.assertEqual(parse_timestamp("2023-11-14T22:13:20"), float(NOW))

    def test_malformed_reasons(self):
        cases = {
            "{not json": INVALID_JSON,
            "[1, 2]": NOT_OBJECT,
            json.dumps({"ts": NOW, "service": "a", "route": "/"}): MISSING_FIELD,
            json.dumps({"ts": NOW, "service": "a", "route": "/", "latency_ms": 1}): MISSING_FIELD,
            line("yesterday"): INVALID_FIELD,
            line(True): INVALID_FIELD,
            line(NOW, service=""): INVALID_FIELD,
            line(NOW, route=5): INVALID_FIELD,
            line(NOW, latency=-1): INVALID_FIELD,
            line(NOW, latency="fast"): INVALID_FIELD,
            line(NOW, status=700): INVALID_FIELD,
            line(NOW, status="500"): INVALID_FIELD,
            line(NOW, error="yes"): INVALID_FIELD,
            '{"ts": NaN, "service": "a", "route": "/", "latency_ms": 1, "status": 200}': INVALID_FIELD,
        }
        for text, reason in cases.items():
            with self.subTest(text=text):
                with self.assertRaises(MalformedRecord) as ctx:
                    parse_record(text)
                self.assertEqual(ctx.exception.reason, reason)


class TestAnalyzerIngestion(unittest.TestCase):
    def test_streaming_from_file_and_grouping(self):
        stream = io.StringIO(
            "\n".join(
                [
                    line(NOW - 2, service="api", route="/a"),
                    line(NOW - 1, service="api", route="/b", status=500),
                    line(NOW, service="web", route="/a"),
                    line(NOW, service="api", route="/a", latency=30),
                ]
            )
            + "\n"
        )
        analyzer = LogAnalyzer()
        self.assertEqual(analyzer.ingest(stream), 4)
        self.assertEqual(analyzer.groups(), [("api", "/a"), ("api", "/b"), ("web", "/a")])
        digest = analyzer.evaluate()
        by_key = {(g.service, g.route): g for g in digest.groups}
        self.assertEqual(by_key[("api", "/a")].windows[0].total, 2)
        self.assertEqual(by_key[("api", "/a")].windows[0].p99, 30)
        self.assertEqual(by_key[("api", "/b")].windows[0].errors, 1)

    def test_malformed_lines_counted_without_crash(self):
        lines = [
            line(NOW),
            "garbage",
            "",
            "   ",
            "42",
            json.dumps({"ts": NOW}),
            line(NOW, latency=None),
            b"\xff\xfe",
            None,
            line(NOW + 1),
        ]
        analyzer = LogAnalyzer()
        self.assertEqual(analyzer.ingest(lines), 2)
        digest = analyzer.evaluate()
        self.assertEqual(digest.lines_total, 10)
        self.assertEqual(digest.blank_lines, 2)
        self.assertEqual(digest.accepted, 2)
        self.assertEqual(
            digest.malformed,
            {INVALID_JSON: 3, NOT_OBJECT: 1, MISSING_FIELD: 1, INVALID_FIELD: 1},
        )
        self.assertEqual(digest.malformed_total, 6)

    def test_out_of_order_lateness_horizon_is_global(self):
        analyzer = LogAnalyzer(lateness_s=120)
        analyzer.ingest(
            [
                line(NOW, service="a"),
                line(NOW - 100, service="b"),  # out of order, within horizon
                line(NOW - 121, service="b"),  # too late
                line(NOW + 50, service="a"),
                line(NOW - 60, service="c"),  # within horizon of NOW + 50
                line(NOW - 71, service="c"),  # too late
            ]
        )
        self.assertEqual(analyzer.accepted, 4)
        self.assertEqual(analyzer.late_dropped, 2)
        self.assertEqual(analyzer.watermark, NOW + 50)
        digest = analyzer.evaluate()
        self.assertEqual(digest.late_dropped, 2)
        totals = {g.service: g.windows[0].total for g in digest.groups}
        self.assertEqual(totals, {"a": 2, "b": 1, "c": 1})

    def test_zero_lateness_rejects_any_older_event(self):
        analyzer = LogAnalyzer(lateness_s=0)
        analyzer.ingest([line(NOW), line(NOW), line(NOW - 0.5)])
        self.assertEqual(analyzer.accepted, 2)
        self.assertEqual(analyzer.late_dropped, 1)

    def test_invalid_policy_configuration(self):
        with self.assertRaises(ValueError):
            LogAnalyzer(policies=[AlertPolicy("page", "1d", "5m", 14.4)])
        with self.assertRaises(ValueError):
            LogAnalyzer(policies=[AlertPolicy("warn", "1h", "5m", 14.4)])
        with self.assertRaises(ValueError):
            LogAnalyzer(policies=[AlertPolicy("page", "1h", "5m", 0)])


class TestAlerts(unittest.TestCase):
    def severity(self, lines, **kwargs):
        analyzer = LogAnalyzer(slo_target=0.99, lateness_s=100_000, **kwargs)
        analyzer.ingest(lines)
        digest = analyzer.evaluate()
        self.assertEqual(len(digest.groups), 1)
        return digest.groups[0]

    def test_default_policies(self):
        self.assertEqual(
            [(p.severity, p.long_window, p.short_window, p.burn_rate) for p in DEFAULT_POLICIES],
            [("page", "1h", "5m", 14.4), ("ticket", "6h", "1h", 6.0)],
        )

    def test_page_when_both_short_and_long_burn_fast(self):
        group = self.severity(traffic(NOW, 100, 20))  # 20% errors => burn 20
        self.assertEqual(group.severity, "page")
        self.assertEqual(group.alerts, ("page", "ticket"))

    def test_ticket_when_burn_between_thresholds(self):
        group = self.severity(traffic(NOW, 100, 10))  # burn 10
        self.assertEqual(group.severity, "ticket")
        self.assertEqual(group.alerts, ("ticket",))

    def test_no_alert_below_ticket_threshold(self):
        group = self.severity(traffic(NOW, 100, 5))  # burn 5
        self.assertIsNone(group.severity)
        self.assertEqual(group.alerts, ())

    def test_short_window_spike_alone_does_not_page(self):
        # 1h of healthy traffic, then a short spike of errors in the last 5m.
        lines = traffic(NOW - 400, 3000, 0, spacing=1.0) + traffic(NOW, 20, 20, spacing=1.0)
        group = self.severity(lines)
        stats = {s.window: s for s in group.windows}
        self.assertGreaterEqual(stats["5m"].burn_rate, 14.4)
        self.assertLess(stats["1h"].burn_rate, 14.4)
        self.assertIsNone(group.severity)

    def test_recovered_long_window_does_not_page(self):
        # Errors 50 minutes ago, healthy last 5 minutes.
        lines = traffic(NOW - 3000, 100, 100) + traffic(NOW, 100, 0)
        group = self.severity(lines)
        stats = {s.window: s for s in group.windows}
        self.assertGreaterEqual(stats["1h"].burn_rate, 14.4)
        self.assertEqual(stats["5m"].burn_rate, 0.0)
        self.assertNotIn("page", group.alerts)

    def test_threshold_is_inclusive(self):
        policies = [AlertPolicy("page", "1h", "5m", 2.0)]
        lines = traffic(NOW, 4, 2)  # 50% errors, budget 0.25 => burn exactly 2.0
        analyzer = LogAnalyzer(slo_target=0.75, policies=policies)
        analyzer.ingest(lines)
        self.assertEqual(analyzer.evaluate().groups[0].severity, "page")
        analyzer = LogAnalyzer(slo_target=0.75, policies=[AlertPolicy("page", "1h", "5m", 2.01)])
        analyzer.ingest(lines)
        self.assertIsNone(analyzer.evaluate().groups[0].severity)

    def test_zero_traffic_window_never_alerts(self):
        analyzer = LogAnalyzer(slo_target=0.99, lateness_s=100_000)
        analyzer.ingest(traffic(NOW - 1000, 50, 50))
        digest = analyzer.evaluate(now=NOW)
        stats = {s.window: s for s in digest.groups[0].windows}
        self.assertEqual(stats["5m"].total, 0)
        self.assertEqual(stats["5m"].burn_rate, 0.0)
        self.assertNotIn("page", digest.groups[0].alerts)
        self.assertIn("ticket", digest.groups[0].alerts)

    def test_empty_analyzer_evaluates(self):
        digest = LogAnalyzer().evaluate()
        self.assertIsNone(digest.evaluated_at)
        self.assertEqual(digest.groups, ())
        self.assertIn("No traffic.", render_markdown(digest))
        self.assertEqual(json.loads(render_json(digest))["incidents"], [])


class TestReports(unittest.TestCase):
    def build(self, lines):
        analyzer = LogAnalyzer(slo_target=0.99, lateness_s=100_000)
        analyzer.ingest(lines)
        return analyzer.evaluate()

    def sample(self):
        return (
            traffic(NOW, 100, 20, service="checkout", route="/pay")
            + traffic(NOW, 100, 10, service="api", route="/users")
            + traffic(NOW, 50, 0, service="api", route="/health")
            + ["broken line"]
        )

    def test_json_is_deterministic_regardless_of_input_order(self):
        lines = self.sample()
        first = render_json(self.build(lines))
        second = render_json(self.build(list(reversed(lines))))
        self.assertEqual(first, second)
        data = json.loads(first)
        self.assertEqual(data["malformed_total"], 1)
        self.assertEqual(data["evaluated_at"], NOW)
        self.assertEqual(
            [(i["service"], i["route"], i["severity"]) for i in data["incidents"]],
            [("api", "/users", "ticket"), ("checkout", "/pay", "page")],
        )
        self.assertEqual(
            [(g["service"], g["route"]) for g in data["groups"]],
            [("api", "/health"), ("api", "/users"), ("checkout", "/pay")],
        )
        self.assertEqual([w["window"] for w in data["groups"][0]["windows"]], ["5m", "1h", "6h"])

    def test_markdown_digest_exact(self):
        lines = traffic(NOW, 4, 1, service="api", route="/a|b") + ["{"]
        markdown = render_markdown(self.build(lines))
        expected = "\n".join(
            [
                "# SLO Incident Digest",
                "",
                "- Evaluated at: 2023-11-14T22:13:20Z",
                "- SLO target: 99.0000%",
                "- Lateness horizon: 100000s",
                "- Lines: 5 total, 4 accepted, 0 blank, 0 late, 1 malformed",
                "- Malformed by reason: invalid_json=1",
                "",
                "## Incidents",
                "",
                "| Severity | Service | Route | Alerts |",
                "| --- | --- | --- | --- |",
                "| page | api | /a\\|b | page, ticket |",
                "",
                "## Windows",
                "",
                "| Service | Route | Window | Requests | Errors | Error rate | Burn rate | p50 ms | p95 ms | p99 ms |",
                "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
                "| api | /a\\|b | 5m | 4 | 1 | 25.0000% | 25.00 | 2.00 | 4.00 | 4.00 |",
                "| api | /a\\|b | 1h | 4 | 1 | 25.0000% | 25.00 | 2.00 | 4.00 | 4.00 |",
                "| api | /a\\|b | 6h | 4 | 1 | 25.0000% | 25.00 | 2.00 | 4.00 | 4.00 |",
                "",
            ]
        )
        self.assertEqual(markdown, expected)

    def test_markdown_orders_pages_before_tickets_and_no_incident_text(self):
        markdown = render_markdown(self.build(self.sample()))
        self.assertLess(markdown.index("| page | checkout"), markdown.index("| ticket | api"))
        healthy = render_markdown(self.build(traffic(NOW, 10, 0)))
        self.assertIn("No active incidents.", healthy)
        self.assertNotIn("Malformed by reason", healthy)

    def test_zero_traffic_window_rendered_with_dashes(self):
        analyzer = LogAnalyzer(slo_target=0.99, lateness_s=100_000)
        analyzer.ingest(traffic(NOW - 1000, 2, 0))
        markdown = render_markdown(analyzer.evaluate(now=NOW))
        self.assertIn("| api | /users | 5m | 0 | 0 | 0.0000% | 0.00 | - | - | - |", markdown)
        data = json.loads(render_json(analyzer.evaluate(now=NOW)))
        self.assertIsNone(data["groups"][0]["windows"][0]["p50"])


if __name__ == "__main__":
    unittest.main()
