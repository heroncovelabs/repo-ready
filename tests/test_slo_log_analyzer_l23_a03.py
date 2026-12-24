import json
import unittest

from repo_ready.slo_log_analyzer_l23_a03 import (
    DEFAULT_POLICIES,
    AlertPolicy,
    LogAnalyzer,
    MalformedRecord,
    analyze_lines,
    build_digest,
    parse_record,
    render_digest_json,
    render_digest_markdown,
)
from repo_ready.slo_windows_l23_a03 import (
    DEFAULT_WINDOWS,
    SlidingWindowAggregator,
    burn_rate,
    nearest_rank_percentile,
)

T0 = 1_700_000_000.0


def line(ts, service="api", route="/users", latency=10.0, status=200, **extra):
    record = {"ts": ts, "service": service, "route": route, "latency_ms": latency, "status": status}
    record.update(extra)
    return json.dumps(record)


class TestPercentiles(unittest.TestCase):
    def test_nearest_rank_exact(self) -> None:
        values = [15, 20, 35, 40, 50]
        self.assertEqual(nearest_rank_percentile(values, 30), 20)
        self.assertEqual(nearest_rank_percentile(values, 40), 20)
        self.assertEqual(nearest_rank_percentile(values, 50), 35)
        self.assertEqual(nearest_rank_percentile(values, 100), 50)

    def test_hundred_values(self) -> None:
        values = list(range(100, 0, -1))  # unsorted input
        self.assertEqual(nearest_rank_percentile(values, 50), 50)
        self.assertEqual(nearest_rank_percentile(values, 95), 95)
        self.assertEqual(nearest_rank_percentile(values, 99), 99)

    def test_single_and_empty(self) -> None:
        self.assertEqual(nearest_rank_percentile([7.5], 1), 7.5)
        self.assertIsNone(nearest_rank_percentile([], 99))

    def test_invalid_percentile(self) -> None:
        for bad in (0, -1, 101):
            with self.assertRaises(ValueError):
                nearest_rank_percentile([1], bad)


class TestBurnRate(unittest.TestCase):
    def test_basic(self) -> None:
        self.assertAlmostEqual(burn_rate(1, 1000, 0.999), 1.0)
        self.assertAlmostEqual(burn_rate(10, 100, 0.99), 10.0)

    def test_zero_traffic(self) -> None:
        self.assertEqual(burn_rate(0, 0, 0.999), 0.0)

    def test_invalid(self) -> None:
        with self.assertRaises(ValueError):
            burn_rate(2, 1)
        with self.assertRaises(ValueError):
            burn_rate(0, 1, 1.0)


class TestSlidingWindows(unittest.TestCase):
    def test_window_boundaries(self) -> None:
        agg = SlidingWindowAggregator(slo_target=0.99, lateness_seconds=0)
        agg.add(T0, 100, False)
        agg.add(T0 + 3000, 200, True)
        agg.add(T0 + 3600, 300, False)
        stats = agg.all_stats()
        self.assertEqual(list(stats), list(DEFAULT_WINDOWS))
        self.assertEqual(stats["5m"].total, 1)
        # (now - 3600, now] excludes the event exactly at T0.
        self.assertEqual(stats["1h"].total, 2)
        self.assertEqual(stats["1h"].errors, 1)
        self.assertEqual(stats["6h"].total, 3)
        self.assertEqual(stats["6h"].p50, 200)
        self.assertEqual(stats["6h"].p99, 300)
        self.assertAlmostEqual(stats["1h"].burn_rate, 50.0)

    def test_zero_traffic_window(self) -> None:
        agg = SlidingWindowAggregator()
        empty = agg.stats("5m")
        self.assertEqual((empty.total, empty.errors, empty.error_rate, empty.burn_rate), (0, 0, 0.0, 0.0))
        self.assertIsNone(empty.p50)
        agg.add(T0, 10, True)
        later = agg.stats("5m", now=T0 + 10_000)
        self.assertEqual(later.total, 0)
        self.assertEqual(later.burn_rate, 0.0)
        self.assertIsNone(later.p99)

    def test_out_of_order_within_lateness(self) -> None:
        agg = SlidingWindowAggregator(lateness_seconds=120)
        self.assertTrue(agg.add(T0 + 100, 5, False))
        self.assertTrue(agg.add(T0 + 10, 50, True))
        self.assertTrue(agg.add(T0 - 20, 1, False))  # exactly at the horizon
        self.assertFalse(agg.add(T0 - 21, 1, False))
        self.assertEqual(agg.late_events, 1)
        self.assertEqual(agg.watermark, T0 + 100)
        stats = agg.stats("5m")
        self.assertEqual(stats.total, 3)
        self.assertEqual(stats.p50, 5)

    def test_prunes_old_events(self) -> None:
        agg = SlidingWindowAggregator(lateness_seconds=0)
        agg.add(T0, 1, False)
        agg.add(T0 + 30_000, 1, False)
        self.assertEqual(len(agg), 1)

    def test_invalid_config(self) -> None:
        with self.assertRaises(ValueError):
            SlidingWindowAggregator(windows={})
        with self.assertRaises(ValueError):
            SlidingWindowAggregator(lateness_seconds=-1)
        with self.assertRaises(ValueError):
            SlidingWindowAggregator(slo_target=1.5)
        with self.assertRaises(KeyError):
            SlidingWindowAggregator().stats("1d")


class TestParsing(unittest.TestCase):
    def test_iso_timestamp_and_error_flag(self) -> None:
        record = parse_record(
            {"ts": "2023-11-14T22:13:20Z", "service": "api", "route": "/x", "latency_ms": 3, "error": True}
        )
        self.assertEqual(record.timestamp, T0)
        self.assertTrue(record.is_error)
        naive = parse_record({"ts": "2023-11-14T22:13:20", "service": "a", "route": "/", "latency_ms": 0, "status": 503})
        self.assertEqual(naive.timestamp, T0)
        self.assertTrue(naive.is_error)

    def test_error_overrides_status(self) -> None:
        record = parse_record({"ts": T0, "service": "a", "route": "/", "latency_ms": 1, "status": 500, "error": False})
        self.assertFalse(record.is_error)

    def test_malformed_reasons(self) -> None:
        cases = {
            "not_an_object": [1, 2],
            "invalid_timestamp": {"ts": "yesterday", "service": "a", "route": "/", "latency_ms": 1, "status": 200},
            "invalid_service": {"ts": T0, "service": "", "route": "/", "latency_ms": 1, "status": 200},
            "invalid_route": {"ts": T0, "service": "a", "latency_ms": 1, "status": 200},
            "invalid_latency": {"ts": T0, "service": "a", "route": "/", "latency_ms": -1, "status": 200},
            "invalid_status": {"ts": T0, "service": "a", "route": "/", "latency_ms": 1},
        }
        for reason, obj in cases.items():
            with self.subTest(reason=reason):
                with self.assertRaises(MalformedRecord) as ctx:
                    parse_record(obj)
                self.assertEqual(ctx.exception.reason, reason)


class TestAnalyzer(unittest.TestCase):
    def test_malformed_lines_are_counted(self) -> None:
        lines = [
            line(T0),
            "{not json",
            "",
            "   ",
            "[1, 2]",
            json.dumps({"ts": True, "service": "a", "route": "/", "latency_ms": 1, "status": 200}),
            line(T0, latency="fast"),
            line(T0, status=True),
            b"\xff\xfe",
            "NaN",
            line(T0 + 1, service="web", route="/"),
        ]
        analyzer = analyze_lines(lines)
        self.assertEqual(analyzer.lines_read, 11)
        self.assertEqual(analyzer.blank_lines, 2)
        self.assertEqual(analyzer.accepted, 2)
        self.assertEqual(analyzer.malformed_total, 7)
        self.assertEqual(analyzer.malformed["invalid_json"], 2)
        self.assertEqual(analyzer.malformed["not_an_object"], 2)  # [1,2] and NaN
        self.assertEqual(analyzer.groups(), [("api", "/users"), ("web", "/")])

    def test_groups_per_service_and_route(self) -> None:
        analyzer = analyze_lines(
            [
                line(T0, "api", "/a", 10),
                line(T0 + 1, "api", "/b", 20),
                line(T0 + 2, "api", "/a", 30, 500),
                line(T0 + 3, "db", "/a", 40),
            ]
        )
        stats = analyzer.group_stats()
        self.assertEqual(list(stats), [("api", "/a"), ("api", "/b"), ("db", "/a")])
        self.assertEqual(stats[("api", "/a")]["5m"].total, 2)
        self.assertEqual(stats[("api", "/a")]["5m"].errors, 1)
        self.assertEqual(stats[("api", "/a")]["5m"].p99, 30)

    def test_late_events_use_global_watermark(self) -> None:
        analyzer = LogAnalyzer(lateness_seconds=30)
        analyzer.ingest([line(T0 + 100, "a"), line(T0 + 80, "b"), line(T0 + 69, "b")])
        self.assertEqual(analyzer.accepted, 2)
        self.assertEqual(analyzer.late, 1)
        self.assertEqual(analyzer.watermark, T0 + 100)

    def _burst(self, errors_5m, total_5m, errors_1h, total_1h, errors_6h=0, total_6h=0):
        now = T0 + 21_600
        lines = []
        # 6h-only traffic: between 1h and 6h ago.
        for i in range(total_6h):
            lines.append(line(now - 7200 - i, status=500 if i < errors_6h else 200))
        # 1h-only traffic: between 5m and 1h ago.
        for i in range(total_1h):
            lines.append(line(now - 600 - i, status=500 if i < errors_1h else 200))
        for i in range(total_5m):
            lines.append(line(now - i, status=500 if i < errors_5m else 200))
        lines.sort(key=lambda text: json.loads(text)["ts"])
        return analyze_lines(lines, slo_target=0.99, lateness_seconds=0)

    def test_page_alert_requires_both_windows(self) -> None:
        # 5m: 20% errors -> burn 20; 1h: (20+15)/200 = 17.5% -> burn 17.5.
        analyzer = self._burst(20, 100, 15, 100)
        severities = [a.severity for a in analyzer.evaluate_alerts()]
        self.assertIn("page", severities)
        page = analyzer.evaluate_alerts()[0]
        self.assertEqual(page.severity, "page")
        self.assertAlmostEqual(page.short_burn_rate, 20.0)
        self.assertAlmostEqual(page.long_burn_rate, 17.5)

    def test_page_not_fired_when_long_window_below_threshold(self) -> None:
        # 5m burn 20 but 1h: 20/1100 -> burn ~1.8.
        analyzer = self._burst(20, 100, 0, 1000)
        self.assertEqual([a.severity for a in analyzer.evaluate_alerts()], [])

    def test_page_not_fired_when_short_window_recovered(self) -> None:
        # 5m clean, 1h: 50/200 -> burn 25.
        analyzer = self._burst(0, 100, 50, 100)
        self.assertNotIn("page", [a.severity for a in analyzer.evaluate_alerts()])

    def test_threshold_is_inclusive(self) -> None:
        policy = AlertPolicy("page", "1h", "5m", 10.0)
        analyzer = LogAnalyzer(slo_target=0.99, policies=[policy])
        analyzer.ingest([line(T0 + i, status=500 if i < 10 else 200) for i in range(100)])
        alerts = analyzer.evaluate_alerts()
        self.assertEqual(len(alerts), 1)
        self.assertAlmostEqual(alerts[0].long_burn_rate, 10.0)

    def test_ticket_alert(self) -> None:
        # 1h: 7/100 -> burn 7 (>=6, <14.4); 6h: 7+70 / 1100 -> 7.
        analyzer = self._burst(0, 0, 7, 100, 70, 1000)
        alerts = analyzer.evaluate_alerts()
        self.assertEqual([a.severity for a in alerts], ["ticket"])
        self.assertEqual((alerts[0].long_window, alerts[0].short_window), ("6h", "1h"))

    def test_zero_traffic_no_alert(self) -> None:
        analyzer = LogAnalyzer()
        self.assertEqual(analyzer.evaluate_alerts(), [])
        digest = build_digest(analyzer)
        self.assertEqual(digest["groups"], [])
        self.assertIn("No traffic recorded.", render_digest_markdown(digest))
        analyzer.ingest([line(T0, status=500)])
        self.assertEqual(analyzer.evaluate_alerts(now=T0 + 100_000), [])

    def test_policy_validation(self) -> None:
        with self.assertRaises(ValueError):
            LogAnalyzer(policies=[AlertPolicy("page", "1d", "5m", 1.0)])
        with self.assertRaises(ValueError):
            LogAnalyzer(policies=[AlertPolicy("sms", "1h", "5m", 1.0)])
        self.assertEqual([p.severity for p in DEFAULT_POLICIES], ["page", "ticket"])


class TestDigest(unittest.TestCase):
    LINES = [
        line(T0 + 5, "checkout", "/pay", 120, 500),
        line(T0, "checkout", "/pay", 80, 200),
        "garbage",
        line(T0 + 2, "search", "/q|x", 15, 200),
        line(T0 + 3, "checkout", "/pay", 300, 503),
    ]

    def test_deterministic_output(self) -> None:
        first = build_digest(analyze_lines(self.LINES))
        second = build_digest(analyze_lines(list(self.LINES)))
        self.assertEqual(render_digest_json(first), render_digest_json(second))
        self.assertEqual(render_digest_markdown(first), render_digest_markdown(second))
        parsed = json.loads(render_digest_json(first))
        self.assertEqual(parsed["ingestion"]["malformed"], 1)
        self.assertEqual(parsed["ingestion"]["malformed_by_reason"], {"invalid_json": 1})
        self.assertEqual([a["severity"] for a in parsed["alerts"]], ["page", "ticket"])
        self.assertEqual(parsed["groups"][0]["severity"], "page")
        self.assertIsNone(parsed["groups"][1]["severity"])
        self.assertEqual(parsed["groups"][0]["windows"]["5m"]["p95_ms"], 300)

    def test_markdown_content(self) -> None:
        text = render_digest_markdown(build_digest(analyze_lines(self.LINES)))
        self.assertTrue(text.startswith("# SLO incident digest\n"))
        self.assertIn("- Evaluated at: 2023-11-14T22:13:25Z", text)
        self.assertIn("- SLO target: 99.9%", text)
        self.assertIn("- Alerts: 1 page, 1 ticket", text)
        self.assertIn("### checkout /pay [PAGE]", text)
        self.assertIn("### search /q|x [OK]", text)
        self.assertIn("| PAGE | checkout | /pay | 1h/5m |", text)
        self.assertIn("| 5m | 3 | 2 | 0.667 | 120 | 300 | 300 | 666.667 |", text)
        self.assertTrue(text.endswith("|\n"))

    def test_json_is_sorted_and_stable(self) -> None:
        digest = build_digest(analyze_lines(self.LINES))
        text = render_digest_json(digest)
        self.assertEqual(text, json.dumps(json.loads(text), indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    unittest.main()
