import json
import unittest

from repo_ready.slo_log_analyzer_l23_c03 import (
    DEFAULT_POLICIES,
    MALFORMED_REASONS,
    AlertPolicy,
    LogAnalyzer,
    MalformedRecord,
    build_digest,
    parse_record,
    render_json,
    render_markdown,
)
from repo_ready.slo_windows_l23_c03 import (
    WINDOWS,
    SlidingWindowAggregator,
    burn_rate,
    nearest_rank_percentile,
)

T0 = 1_700_000_000.0


def line(ts, service="api", route="/users", latency=10, status=200, **extra):
    record = {"ts": ts, "service": service, "route": route, "latency_ms": latency, "status": status}
    record.update(extra)
    return json.dumps(record)


class TestPercentiles(unittest.TestCase):
    def test_nearest_rank_exact(self):
        values = list(range(1, 101))
        self.assertEqual(nearest_rank_percentile(values, 50), 50)
        self.assertEqual(nearest_rank_percentile(values, 95), 95)
        self.assertEqual(nearest_rank_percentile(values, 99), 99)
        self.assertEqual(nearest_rank_percentile(values, 100), 100)

    def test_small_and_unsorted(self):
        values = [40, 10, 30, 20]
        self.assertEqual(nearest_rank_percentile(values, 50), 20)
        self.assertEqual(nearest_rank_percentile(values, 95), 40)
        self.assertEqual(nearest_rank_percentile([7], 99), 7)

    def test_empty_and_invalid(self):
        self.assertIsNone(nearest_rank_percentile([], 50))
        with self.assertRaises(ValueError):
            nearest_rank_percentile([1], 0)
        with self.assertRaises(ValueError):
            nearest_rank_percentile([1], 101)
        with self.assertRaises(TypeError):
            nearest_rank_percentile([1], True)


class TestBurnRate(unittest.TestCase):
    def test_values(self):
        self.assertAlmostEqual(burn_rate(1, 1000, 0.999), 1.0)
        self.assertAlmostEqual(burn_rate(10, 100, 0.99), 10.0)
        self.assertEqual(burn_rate(0, 50, 0.999), 0.0)

    def test_zero_traffic(self):
        self.assertEqual(burn_rate(0, 0, 0.999), 0.0)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            burn_rate(2, 1, 0.99)
        with self.assertRaises(ValueError):
            burn_rate(0, 1, 1.0)


class TestSlidingWindowAggregator(unittest.TestCase):
    def test_window_boundaries_half_open(self):
        agg = SlidingWindowAggregator(lateness_s=100_000)
        agg.add(T0, 1, False)
        agg.add(T0 + 3600 - 300, 2, False)  # exactly 5m before end: excluded from 5m
        agg.add(T0 + 3600 - 299, 3, True)
        agg.add(T0 + 3600, 4, False)
        stats = agg.all_stats()
        self.assertEqual(list(stats), list(WINDOWS))
        self.assertEqual(stats["5m"].total, 2)
        self.assertEqual(stats["5m"].errors, 1)
        self.assertEqual(stats["1h"].total, 3)  # T0 is exactly 1h back: excluded
        self.assertEqual(stats["6h"].total, 4)
        self.assertEqual(stats["6h"].p50, 2)
        self.assertEqual(stats["6h"].p99, 4)

    def test_zero_traffic_window(self):
        agg = SlidingWindowAggregator()
        empty = agg.stats("5m")
        self.assertEqual((empty.total, empty.errors, empty.burn_rate, empty.error_rate), (0, 0, 0.0, 0.0))
        self.assertIsNone(empty.p50)
        agg.add(T0, 5, True)
        later = agg.stats("5m", now=T0 + 1000)
        self.assertEqual(later.total, 0)
        self.assertEqual(later.burn_rate, 0.0)
        self.assertIsNone(later.p95)
        self.assertEqual(agg.stats("1h", now=T0 + 1000).total, 1)

    def test_out_of_order_within_horizon(self):
        agg = SlidingWindowAggregator(lateness_s=60)
        self.assertTrue(agg.add(T0 + 100, 30, False))
        self.assertTrue(agg.add(T0 + 50, 10, False))
        self.assertTrue(agg.add(T0 + 40, 20, True))
        self.assertFalse(agg.add(T0 + 39, 99, True))
        self.assertEqual(agg.late_events, 1)
        stats = agg.stats("5m")
        self.assertEqual(stats.total, 3)
        self.assertEqual(stats.errors, 1)
        self.assertEqual(stats.p50, 20)

    def test_pruning_bounds_memory(self):
        agg = SlidingWindowAggregator(lateness_s=0)
        for i in range(100):
            agg.add(T0 + i * 3600, 1, False)
        self.assertLessEqual(len(agg), 7)
        self.assertEqual(agg.stats("6h").total, 6)

    def test_invalid_arguments(self):
        with self.assertRaises(ValueError):
            SlidingWindowAggregator(slo_target=1.5)
        with self.assertRaises(ValueError):
            SlidingWindowAggregator(lateness_s=-1)
        with self.assertRaises(KeyError):
            SlidingWindowAggregator().stats("1d")


class TestParsing(unittest.TestCase):
    def test_valid_record_variants(self):
        rec = parse_record(line(T0, status=503))
        self.assertTrue(rec.is_error)
        rec = parse_record(json.dumps({"ts": "2023-11-14T22:13:20Z", "service": "a", "route": "/", "latency_ms": 1.5, "error": False, "status": 500}))
        self.assertFalse(rec.is_error)
        self.assertEqual(rec.ts, T0)
        rec = parse_record(json.dumps({"ts": "2023-11-14T22:13:20", "service": "a", "route": "/", "latency_ms": 0, "error": True}))
        self.assertTrue(rec.is_error)
        self.assertEqual(rec.ts, T0)

    def test_malformed_reasons(self):
        cases = {
            "{not json": "invalid_json",
            "[1, 2]": "not_object",
            line("yesterday"): "invalid_ts",
            line(True): "invalid_ts",
            line(T0, service=""): "invalid_service",
            line(T0, route=5): "invalid_route",
            line(T0, latency=-1): "invalid_latency",
            line(T0, latency="fast"): "invalid_latency",
            line(T0, status=700): "invalid_status",
            line(T0, status=None): "invalid_status",
            line(T0, error="yes"): "invalid_status",
        }
        for text, reason in cases.items():
            with self.subTest(text=text):
                with self.assertRaises(MalformedRecord) as ctx:
                    parse_record(text)
                self.assertEqual(ctx.exception.reason, reason)
                self.assertIn(reason, MALFORMED_REASONS)


class TestLogAnalyzer(unittest.TestCase):
    def test_groups_by_service_and_route(self):
        analyzer = LogAnalyzer().ingest(
            [
                line(T0, "api", "/users", 10),
                line(T0 + 1, "api", "/orders", 20),
                line(T0 + 2, "api", "/users", 30, 500),
                line(T0 + 3, "web", "/users", 40),
            ]
        )
        self.assertEqual(analyzer.keys(), [("api", "/orders"), ("api", "/users"), ("web", "/users")])
        users = analyzer.stream("api", "/users").stats("5m", now=analyzer.max_ts)
        self.assertEqual((users.total, users.errors, users.p50, users.p99), (2, 1, 10, 30))

    def test_malformed_lines_counted_without_crashing(self):
        analyzer = LogAnalyzer()
        analyzer.ingest(["", "   ", "garbage", "null", b"\xff\xfe", line(T0), line(T0, latency=None), b'{"x": 1}'])
        self.assertEqual(analyzer.lines, 8)
        self.assertEqual(analyzer.blank, 2)
        self.assertEqual(analyzer.records, 1)
        self.assertEqual(analyzer.malformed["invalid_json"], 2)
        self.assertEqual(analyzer.malformed["not_object"], 1)
        self.assertEqual(analyzer.malformed["invalid_latency"], 1)
        self.assertEqual(analyzer.malformed["invalid_ts"], 1)
        self.assertEqual(analyzer.malformed_total, 5)

    def test_out_of_order_global_lateness(self):
        analyzer = LogAnalyzer(lateness_s=30)
        analyzer.ingest([line(T0 + 100, "a"), line(T0 + 80, "b"), line(T0 + 69, "b"), line(T0 + 70, "a")])
        self.assertEqual(analyzer.late, 1)
        self.assertEqual(analyzer.records, 3)
        self.assertEqual(analyzer.stream("b", "/users").stats("5m", now=T0 + 100).total, 1)

    def test_zero_lateness_rejects_any_regression(self):
        analyzer = LogAnalyzer(lateness_s=0)
        analyzer.ingest([line(T0 + 5), line(T0 + 5), line(T0 + 4)])
        self.assertEqual((analyzer.records, analyzer.late), (2, 1))

    def test_empty_analyzer(self):
        analyzer = LogAnalyzer()
        self.assertEqual(analyzer.evaluate_alerts(), [])
        digest = build_digest(analyzer)
        self.assertEqual(digest["status"], "ok")
        self.assertIsNone(digest["generated_at"])
        self.assertIn("No traffic.", render_markdown(digest))


def burst(errors, total, start, span, service="api", route="/pay"):
    out = []
    for i in range(total):
        ts = start + span * i / total
        # Spread the errors evenly over the burst.
        is_error = (i + 1) * errors // total != i * errors // total
        out.append(line(ts, service, route, 100 + i, 500 if is_error else 200))
    return out


class TestAlerts(unittest.TestCase):
    def test_page_fires_when_both_windows_exceed(self):
        # 2% errors at 99.9% target is a burn rate of 20 in every window.
        analyzer = LogAnalyzer(lateness_s=10_000).ingest(burst(20, 1000, T0, 3500))
        alerts = analyzer.evaluate_alerts()
        self.assertEqual([a.severity for a in alerts], ["page", "ticket"])
        self.assertGreater(alerts[0].short_burn_rate, 14.4)
        self.assertGreater(alerts[0].long_burn_rate, 14.4)

    def test_ticket_only_between_thresholds(self):
        # 1% errors -> burn rate 10: above ticket 6, below page 14.4.
        analyzer = LogAnalyzer(lateness_s=10_000).ingest(burst(10, 1000, T0, 3500))
        self.assertEqual([a.severity for a in analyzer.evaluate_alerts()], ["ticket"])

    def test_threshold_is_strict(self):
        policy = AlertPolicy("page", "1h", "5m", 10.0)
        analyzer = LogAnalyzer(slo_target=0.99, lateness_s=10_000, policies=[policy])
        analyzer.ingest(burst(10, 100, T0, 200))  # exactly burn rate 10
        self.assertEqual(analyzer.evaluate_alerts(), [])
        analyzer.ingest(burst(1, 1, T0 + 250, 1))
        self.assertEqual(len(analyzer.evaluate_alerts()), 1)

    def test_short_window_recovery_suppresses_page(self):
        analyzer = LogAnalyzer(lateness_s=10_000)
        analyzer.ingest(burst(50, 500, T0, 1800))
        analyzer.ingest(burst(0, 500, T0 + 3000, 590))
        # 1h burn is still 50 but the last 5m is clean, so nothing pages.
        severities = [a.severity for a in analyzer.evaluate_alerts()]
        self.assertNotIn("page", severities)

    def test_zero_traffic_now_no_alert(self):
        analyzer = LogAnalyzer(lateness_s=10_000).ingest(burst(500, 500, T0, 100))
        self.assertTrue(analyzer.evaluate_alerts())
        self.assertEqual(analyzer.evaluate_alerts(now=T0 + 30_000), [])

    def test_invalid_policy(self):
        with self.assertRaises(ValueError):
            AlertPolicy("sev1", "1h", "5m", 1)
        with self.assertRaises(ValueError):
            AlertPolicy("page", "2h", "5m", 1)
        with self.assertRaises(ValueError):
            AlertPolicy("page", "1h", "5m", 0)
        self.assertEqual(len(DEFAULT_POLICIES), 2)


class TestDigest(unittest.TestCase):
    def make_lines(self):
        traffic = burst(30, 1000, T0, 3500, "api", "/pay") + burst(0, 50, T0, 3500, "web", "/home")
        traffic.sort(key=lambda text: json.loads(text)["ts"])
        return traffic + ["oops", line(T0 - 10_000), ""]

    def test_deterministic_and_order_independent(self):
        lines = self.make_lines()
        a = LogAnalyzer(lateness_s=100_000).ingest(lines)
        b = LogAnalyzer(lateness_s=100_000).ingest(list(reversed(lines)))
        self.assertEqual(render_json(build_digest(a)), render_json(build_digest(b)))
        self.assertEqual(render_markdown(build_digest(a)), render_markdown(build_digest(b)))
        self.assertEqual(render_json(build_digest(a)), render_json(build_digest(a)))

    def test_digest_contents(self):
        analyzer = LogAnalyzer(lateness_s=100).ingest(self.make_lines())
        digest = build_digest(analyzer)
        parsed = json.loads(render_json(digest))
        self.assertEqual(parsed, digest)
        self.assertEqual(digest["status"], "page")
        self.assertEqual(digest["ingest"]["late"], 1)
        self.assertEqual(digest["ingest"]["malformed"], 1)
        self.assertEqual(digest["ingest"]["blank"], 1)
        self.assertEqual([s["service"] for s in digest["streams"]], ["api", "web"])
        self.assertEqual(list(digest["streams"][0]["windows"]), ["5m", "1h", "6h"])
        self.assertTrue(digest["generated_at"].endswith("Z"))
        md = render_markdown(digest)
        self.assertTrue(md.startswith("# SLO incident digest\n"))
        self.assertIn("**PAGE**", md)
        self.assertIn("| page | api | /pay | 1h/5m |", md)
        self.assertIn("- invalid_json: 1", md)
        self.assertNotIn("web | /home | 1h/5m", md)

    def test_markdown_golden(self):
        analyzer = LogAnalyzer().ingest([line(T0, latency=12), line(T0 + 1, latency=8, status=502)])
        expected = (
            "# SLO incident digest\n"
            "\n"
            "- Generated at: 2023-11-14T22:13:21Z\n"
            "- SLO target: 0.999\n"
            "- Status: **PAGE**\n"
            "- Lines: 2 (records 2, blank 0, late 0, malformed 0)\n"
            "\n"
            "## Alerts\n"
            "\n"
            "| Severity | Service | Route | Windows | Burn rates | Threshold |\n"
            "| --- | --- | --- | --- | --- | --- |\n"
            "| page | api | /users | 1h/5m | 500/500 | 14.4 |\n"
            "| ticket | api | /users | 6h/1h | 500/500 | 6 |\n"
            "\n"
            "## Streams\n"
            "\n"
            "| Service | Route | Window | Requests | Errors | Burn rate | p50 | p95 | p99 |\n"
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |\n"
            "| api | /users | 5m | 2 | 1 | 500 | 8 | 12 | 12 |\n"
            "| api | /users | 1h | 2 | 1 | 500 | 8 | 12 | 12 |\n"
            "| api | /users | 6h | 2 | 1 | 500 | 8 | 12 | 12 |\n"
        )
        self.assertEqual(render_markdown(build_digest(analyzer)), expected)


if __name__ == "__main__":
    unittest.main()
