import json
import random
import unittest

from repo_ready.slo_log_analyzer_l23_d03 import (
    DEFAULT_POLICIES,
    INVALID_FIELD,
    INVALID_JSON,
    INVALID_TIMESTAMP,
    MALFORMED_REASONS,
    MISSING_FIELD,
    NOT_AN_OBJECT,
    AlertPolicy,
    LogRecord,
    MalformedRecord,
    SloLogAnalyzer,
    buildDigest,
    evaluateAlerts,
    parseRecord,
    renderJson,
    renderMarkdown,
)
from repo_ready.slo_windows_l23_d03 import (
    WINDOWS,
    SlidingWindowAggregator,
    burnRate,
    nearestRankPercentile,
    windowSeconds,
)

BASE = 1_700_000_000.0


def line(ts, service="api", route="/users", latency=10.0, status=200, **extra):
    payload = {"ts": ts, "service": service, "route": route, "latency_ms": latency, "status": status}
    payload.update(extra)
    return json.dumps(payload)


def traffic(end, seconds, count, error_every=0, service="api", route="/users"):
    """``count`` evenly spaced events in ``(end - seconds, end]``."""
    out = []
    step = seconds / count
    for i in range(count):
        ts = end - seconds + step * (i + 1)
        status = 500 if error_every and i % error_every == 0 else 200
        out.append(line(ts, service, route, latency=float(i % 100), status=status))
    return out


class TestPercentiles(unittest.TestCase):
    def test_nearest_rank_exact(self):
        values = list(range(1, 101))
        self.assertEqual(nearestRankPercentile(values, 50), 50)
        self.assertEqual(nearestRankPercentile(values, 95), 95)
        self.assertEqual(nearestRankPercentile(values, 99), 99)
        self.assertEqual(nearestRankPercentile(values, 100), 100)

    def test_nearest_rank_small_and_unsorted(self):
        self.assertEqual(nearestRankPercentile([15, 20, 35, 40, 50], 30), 20)
        self.assertEqual(nearestRankPercentile([50, 40, 35, 20, 15], 40), 20)
        self.assertEqual(nearestRankPercentile([50, 40, 35, 20, 15], 50), 35)
        self.assertEqual(nearestRankPercentile([7], 1), 7)
        self.assertEqual(nearestRankPercentile([3, 1, 2], 99), 3)

    def test_empty_returns_none(self):
        self.assertIsNone(nearestRankPercentile([], 99))

    def test_invalid_percentile(self):
        with self.assertRaises(ValueError):
            nearestRankPercentile([1], 0)
        with self.assertRaises(ValueError):
            nearestRankPercentile([1], 101)
        with self.assertRaises(TypeError):
            nearestRankPercentile([1], True)


class TestBurnRate(unittest.TestCase):
    def test_burn_rate(self):
        self.assertAlmostEqual(burnRate(1, 1000, 0.999), 1.0)
        self.assertAlmostEqual(burnRate(144, 10000, 0.999), 14.4)
        self.assertAlmostEqual(burnRate(5, 100, 0.99), 5.0)

    def test_zero_traffic(self):
        self.assertEqual(burnRate(0, 0, 0.999), 0.0)

    def test_invalid_target(self):
        for target in (0, 1, 1.5, -0.1):
            with self.assertRaises(ValueError):
                burnRate(1, 10, target)


class TestSlidingWindows(unittest.TestCase):
    def test_window_lengths(self):
        self.assertEqual(list(WINDOWS), ["5m", "1h", "6h"])
        self.assertEqual(windowSeconds("1h"), 3600)
        with self.assertRaises(KeyError):
            windowSeconds("2h")

    def test_window_boundaries_half_open(self):
        agg = SlidingWindowAggregator(0.99)
        agg.add(BASE - 300, 1.0, False)  # exactly on the start: excluded
        agg.add(BASE - 299, 2.0, True)
        agg.add(BASE, 3.0, False)  # exactly on the end: included
        agg.add(BASE + 1, 4.0, False)  # in the future: excluded
        stats = agg.stats("5m", BASE)
        self.assertEqual(stats.requests, 2)
        self.assertEqual(stats.errors, 1)
        self.assertEqual(stats.p50_ms, 2.0)
        self.assertEqual(stats.p99_ms, 3.0)
        self.assertAlmostEqual(stats.burn_rate, 50.0)
        self.assertEqual(agg.stats("1h", BASE).requests, 3)

    def test_zero_traffic_window(self):
        agg = SlidingWindowAggregator()
        agg.add(BASE - 7200, 5.0, True)
        stats = agg.stats("5m", BASE)
        self.assertEqual(stats.requests, 0)
        self.assertEqual(stats.error_rate, 0.0)
        self.assertEqual(stats.burn_rate, 0.0)
        self.assertIsNone(stats.p50_ms)
        self.assertIsNone(stats.p95_ms)
        self.assertIsNone(stats.p99_ms)
        self.assertEqual(agg.stats("6h", BASE).requests, 1)

    def test_arrival_order_does_not_matter(self):
        events = [(BASE - i * 7, float(i * 3 % 17), i % 5 == 0) for i in range(200)]
        a = SlidingWindowAggregator()
        a.extend(events)
        shuffled = list(events)
        random.Random(42).shuffle(shuffled)
        b = SlidingWindowAggregator()
        b.extend(shuffled)
        self.assertEqual(a.allStats(BASE), b.allStats(BASE))

    def test_evict(self):
        agg = SlidingWindowAggregator()
        for i in range(10):
            agg.add(BASE + i, 1.0, False)
        self.assertEqual(agg.evictBefore(BASE + 4), 5)
        self.assertEqual(len(agg), 5)


class TestParsing(unittest.TestCase):
    def test_valid_record(self):
        record = parseRecord(line(BASE, status=503, latency=12))
        self.assertEqual(record, LogRecord(BASE, "api", "/users", 12.0, True))

    def test_iso_timestamp_and_error_flag(self):
        record = parseRecord(json.dumps({
            "ts": "2023-11-14T22:13:20Z", "service": "s", "route": "/r",
            "latency_ms": 1, "status": 200, "error": True,
        }))
        self.assertEqual(record.timestamp, BASE)
        self.assertTrue(record.is_error)
        naive = parseRecord(json.dumps({"ts": "2023-11-14T22:13:20", "service": "s", "route": "/r",
                                        "latency_ms": 1, "error": False}))
        self.assertEqual(naive.timestamp, BASE)
        self.assertFalse(naive.is_error)

    def test_blank_line(self):
        self.assertIsNone(parseRecord("   \n"))

    def test_malformed_reasons(self):
        cases = {
            "{not json": INVALID_JSON,
            "[1, 2]": NOT_AN_OBJECT,
            '"text"': NOT_AN_OBJECT,
            json.dumps({"ts": BASE, "service": "a", "route": "/"}): MISSING_FIELD,
            json.dumps({"ts": BASE, "service": "a", "route": "/", "latency_ms": 1}): MISSING_FIELD,
            line("yesterday"): INVALID_TIMESTAMP,
            line(None): INVALID_TIMESTAMP,
            line(True): INVALID_TIMESTAMP,
            line(BASE, service=""): INVALID_FIELD,
            line(BASE, route=5): INVALID_FIELD,
            line(BASE, latency=-1): INVALID_FIELD,
            line(BASE, latency="fast"): INVALID_FIELD,
            line(BASE, status=999): INVALID_FIELD,
            line(BASE, status="500"): INVALID_FIELD,
            line(BASE, error="yes"): INVALID_FIELD,
            '{"ts": 1, "service": "a", "route": "/", "latency_ms": NaN, "status": 200}': INVALID_FIELD,
        }
        for text, reason in cases.items():
            with self.subTest(text=text):
                result = parseRecord(text, 7)
                self.assertIsInstance(result, MalformedRecord)
                self.assertEqual(result.reason, reason)
                self.assertEqual(result.line_number, 7)


class TestAnalyzerIngestion(unittest.TestCase):
    def test_groups_per_service_and_route(self):
        analyzer = SloLogAnalyzer().ingest([
            line(BASE, "api", "/a"),
            line(BASE + 1, "api", "/b"),
            line(BASE + 2, "web", "/a"),
            line(BASE + 3, "api", "/a", status=500),
        ])
        stats = analyzer.windowStats()
        self.assertEqual(list(stats), [("api", "/a"), ("api", "/b"), ("web", "/a")])
        self.assertEqual(stats[("api", "/a")]["5m"].requests, 2)
        self.assertEqual(stats[("api", "/a")]["5m"].errors, 1)
        self.assertEqual(analyzer.accepted, 4)

    def test_malformed_lines_counted_not_raised(self):
        analyzer = SloLogAnalyzer(max_malformed_samples=2).ingest([
            line(BASE),
            "garbage",
            "",
            "[]",
            line(BASE, latency=None),
            "\x00\xff{",
            line(BASE + 1),
        ])
        self.assertEqual(analyzer.accepted, 2)
        self.assertEqual(analyzer.lines_read, 7)
        self.assertEqual(analyzer.malformed, {INVALID_JSON: 2, NOT_AN_OBJECT: 1, INVALID_FIELD: 1})
        self.assertEqual(analyzer.malformed_total, 4)
        self.assertEqual([s.line_number for s in analyzer.malformed_samples], [2, 4])

    def test_out_of_order_within_lateness(self):
        analyzer = SloLogAnalyzer(lateness_s=60).ingest([
            line(BASE + 100),
            line(BASE + 50, latency=99.0),  # 50s late: accepted
            line(BASE + 40),  # exactly at horizon: accepted
            line(BASE + 39),  # beyond horizon: dropped
            line(BASE + 101),
        ])
        self.assertEqual(analyzer.accepted, 4)
        self.assertEqual(analyzer.out_of_order, 2)
        self.assertEqual(analyzer.late_dropped, 1)
        self.assertEqual(analyzer.watermark, BASE + 101)
        stats = analyzer.windowStats()[("api", "/users")]["5m"]
        self.assertEqual(stats.requests, 4)
        self.assertEqual(stats.p99_ms, 99.0)

    def test_zero_lateness_drops_any_late_event(self):
        analyzer = SloLogAnalyzer(lateness_s=0).ingest([line(BASE + 10), line(BASE + 10), line(BASE + 9)])
        self.assertEqual(analyzer.accepted, 2)
        self.assertEqual(analyzer.late_dropped, 1)

    def test_old_events_evicted(self):
        analyzer = SloLogAnalyzer(lateness_s=0).ingest([line(BASE), line(BASE + 30000)])
        self.assertEqual(len(analyzer.groups[("api", "/users")]), 1)

    def test_invalid_config(self):
        with self.assertRaises(ValueError):
            SloLogAnalyzer(slo_target=1.0)
        with self.assertRaises(ValueError):
            SloLogAnalyzer(lateness_s=-1)

    def test_empty_analyzer(self):
        analyzer = SloLogAnalyzer()
        self.assertEqual(analyzer.windowStats(), {})
        self.assertEqual(evaluateAlerts(analyzer), [])


class TestAlerts(unittest.TestCase):
    def analyzer_with(self, lines):
        return SloLogAnalyzer(slo_target=0.999).ingest(lines)

    def test_page_when_both_windows_burn_fast(self):
        # 2% errors over the last hour -> burn rate 20 in both 1h and 5m.
        analyzer = self.analyzer_with(traffic(BASE, 3600, 1200, error_every=50))
        alerts = evaluateAlerts(analyzer, BASE)
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0].severity, "page")
        self.assertAlmostEqual(alerts[0].long_burn_rate, 20.0)
        self.assertAlmostEqual(alerts[0].short_burn_rate, 20.0)

    def test_page_threshold_is_inclusive(self):
        # 144 errors in 10000 requests = burn 14.4 exactly.
        lines = []
        for i in range(10000):
            lines.append(line(BASE - 299 + (i % 299), status=500 if i < 144 else 200))
        alerts = evaluateAlerts(self.analyzer_with(lines), BASE)
        self.assertEqual([a.severity for a in alerts], ["page"])

    def test_below_page_threshold_is_ticket(self):
        # 1% errors -> burn 10: above ticket (6) but below page (14.4).
        analyzer = self.analyzer_with(traffic(BASE, 6 * 3600, 3600, error_every=100))
        alerts = evaluateAlerts(analyzer, BASE)
        self.assertEqual([(a.severity, a.long_window, a.short_window) for a in alerts], [("ticket", "6h", "1h")])

    def test_short_window_recovered_suppresses_page(self):
        # Errors stopped 10 minutes ago: 1h burns hot but 5m is clean.
        lines = traffic(BASE - 600, 3000, 1000, error_every=10)
        lines += traffic(BASE, 600, 200)
        alerts = evaluateAlerts(self.analyzer_with(lines), BASE)
        self.assertNotIn("page", [a.severity for a in alerts])

    def test_short_spike_alone_does_not_page(self):
        lines = traffic(BASE - 300, 3300, 6600)
        lines += traffic(BASE, 300, 100, error_every=2)
        analyzer = self.analyzer_with(lines)
        stats = analyzer.windowStats(BASE)[("api", "/users")]
        self.assertGreater(stats["5m"].burn_rate, 14.4)
        self.assertLess(stats["1h"].burn_rate, 14.4)
        self.assertEqual([a.severity for a in evaluateAlerts(analyzer, BASE)], ["ticket"])

    def test_healthy_traffic_no_alerts(self):
        self.assertEqual(evaluateAlerts(self.analyzer_with(traffic(BASE, 3600, 1000)), BASE), [])

    def test_zero_traffic_now_no_alerts(self):
        analyzer = self.analyzer_with(traffic(BASE, 600, 100, error_every=1))
        self.assertEqual(evaluateAlerts(analyzer, BASE + 30000), [])

    def test_alert_ordering_and_custom_policy(self):
        lines = traffic(BASE, 3600, 600, error_every=2, service="b")
        lines += traffic(BASE, 3600, 600, error_every=2, service="a")
        lines += traffic(BASE, 3600, 600, error_every=100, service="c")
        analyzer = SloLogAnalyzer(slo_target=0.999, lateness_s=3600).ingest(lines)
        alerts = evaluateAlerts(analyzer, BASE)
        self.assertEqual([(a.severity, a.service) for a in alerts], [("page", "a"), ("page", "b"), ("ticket", "c")])
        strict = (AlertPolicy("ticket", "1h", "5m", 1000.0),)
        self.assertEqual(evaluateAlerts(analyzer, BASE, strict), [])

    def test_policy_validation(self):
        with self.assertRaises(ValueError):
            AlertPolicy("sev1", "1h", "5m", 1)
        with self.assertRaises(ValueError):
            AlertPolicy("page", "2h", "5m", 1)
        with self.assertRaises(ValueError):
            AlertPolicy("page", "1h", "5m", 0)
        self.assertEqual([p.severity for p in DEFAULT_POLICIES], ["page", "ticket"])


class TestDigest(unittest.TestCase):
    def sample_lines(self):
        lines = traffic(BASE, 3600, 600, error_every=20, service="checkout", route="/pay")
        lines += traffic(BASE, 3600, 300, service="search", route="/q")
        lines += ["not json", "{}"]
        return lines

    def test_json_digest_deterministic_and_order_independent(self):
        lines = self.sample_lines()
        first = renderJson(SloLogAnalyzer(lateness_s=1e9).ingest(lines))
        self.assertEqual(first, renderJson(SloLogAnalyzer(lateness_s=1e9).ingest(lines)))
        shuffled = list(lines)
        random.Random(7).shuffle(shuffled)
        second = json.loads(renderJson(SloLogAnalyzer(lateness_s=1e9).ingest(shuffled)))
        expected = json.loads(first)
        self.assertNotEqual(expected["ingest"].pop("out_of_order"), second["ingest"].pop("out_of_order"))
        self.assertEqual(expected, second)
        digest = json.loads(first)
        self.assertEqual(digest["evaluated_at"], BASE)
        self.assertEqual(digest["ingest"]["malformed_total"], 2)
        self.assertEqual(list(digest["ingest"]["malformed"]), sorted(MALFORMED_REASONS))
        self.assertEqual([a["service"] for a in digest["alerts"]], ["checkout"])
        self.assertEqual(digest["alerts"][0]["severity"], "page")
        self.assertEqual([g["service"] for g in digest["groups"]], ["checkout", "search"])
        self.assertEqual(digest["groups"][1]["windows"]["1h"]["burn_rate"], 0.0)

    def test_digest_mapping_matches_json(self):
        analyzer = SloLogAnalyzer().ingest(self.sample_lines())
        self.assertEqual(json.loads(renderJson(analyzer)), json.loads(json.dumps(buildDigest(analyzer))))

    def test_markdown_digest(self):
        lines = [
            line(BASE - 10, "api", "/x", latency=5, status=500),
            line(BASE, "api", "/x", latency=15, status=200),
            "oops",
        ]
        text = renderMarkdown(SloLogAnalyzer(slo_target=0.99).ingest(lines))
        expected = "\n".join([
            "# SLO incident digest",
            "",
            "- Evaluated at: 2023-11-14T22:13:20+00:00",
            "- SLO target: 0.99",
            "- Lines read: 3; accepted: 2; out of order: 0; late dropped: 0; malformed: 1",
            "",
            "## Alerts",
            "",
            "| Severity | Service | Route | Windows | Burn rates | Threshold |",
            "| --- | --- | --- | --- | --- | --- |",
            "| PAGE | api | /x | 1h/5m | 50.00/50.00 | 14.40 |",
            "",
            "## Windows",
            "",
            "| Service | Route | Window | Requests | Errors | Burn rate | p50 ms | p95 ms | p99 ms |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
            "| api | /x | 5m | 2 | 1 | 50.00 | 5.00 | 15.00 | 15.00 |",
            "| api | /x | 1h | 2 | 1 | 50.00 | 5.00 | 15.00 | 15.00 |",
            "| api | /x | 6h | 2 | 1 | 50.00 | 5.00 | 15.00 | 15.00 |",
            "",
            "## Malformed records",
            "",
            "- invalid_json: 1",
            "",
        ])
        self.assertEqual(text, expected)

    def test_markdown_zero_traffic(self):
        analyzer = SloLogAnalyzer().ingest([line(BASE)])
        text = renderMarkdown(analyzer, now=BASE + 50000)
        self.assertIn("No alerts firing.", text)
        self.assertIn("| api | /users | 5m | 0 | 0 | 0.00 | - | - | - |", text)
        self.assertEqual(renderMarkdown(SloLogAnalyzer()).count("No traffic."), 1)


if __name__ == "__main__":
    unittest.main()
