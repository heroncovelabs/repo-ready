import json
import unittest

from repo_ready.slo_log_analyzer_l23_d03 import (
    AlertPolicy,
    LogAnalyzer,
    MalformedRecord,
    analyze_lines,
    evaluate_alerts,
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


def line(ts, service="api", route="/a", latency=10.0, status=200, **extra):
    record = {"ts": ts, "service": service, "route": route, "latency_ms": latency, "status": status}
    record.update(extra)
    return json.dumps(record)


class TestPercentiles(unittest.TestCase):
    def test_nearest_rank_exact(self) -> None:
        values = list(range(1, 101))
        self.assertEqual(nearest_rank_percentile(values, 50), 50)
        self.assertEqual(nearest_rank_percentile(values, 95), 95)
        self.assertEqual(nearest_rank_percentile(values, 99), 99)
        self.assertEqual(nearest_rank_percentile(values, 100), 100)

    def test_nearest_rank_small_and_unsorted(self) -> None:
        values = [40, 10, 30, 20]
        self.assertEqual(nearest_rank_percentile(values, 50), 20)
        self.assertEqual(nearest_rank_percentile(values, 95), 40)
        self.assertEqual(nearest_rank_percentile([7], 1), 7)

    def test_empty_and_invalid(self) -> None:
        self.assertIsNone(nearest_rank_percentile([], 50))
        with self.assertRaises(ValueError):
            nearest_rank_percentile([1], 0)
        with self.assertRaises(ValueError):
            nearest_rank_percentile([1], 101)


class TestBurnRate(unittest.TestCase):
    def test_burn_rate_values(self) -> None:
        self.assertAlmostEqual(burn_rate(1, 1000, 0.999), 1.0)
        self.assertAlmostEqual(burn_rate(144, 10000, 0.999), 14.4)
        self.assertAlmostEqual(burn_rate(0, 50, 0.99), 0.0)

    def test_zero_traffic(self) -> None:
        self.assertEqual(burn_rate(0, 0, 0.999), 0.0)

    def test_invalid_target(self) -> None:
        with self.assertRaises(ValueError):
            burn_rate(0, 1, 1.0)


class TestSlidingWindows(unittest.TestCase):
    def test_window_boundaries(self) -> None:
        agg = SlidingWindowAggregator(lateness_s=0)
        agg.add(BASE, 5, False)  # 6h only (exactly 3600s old -> excluded from 1h)
        agg.add(BASE + 3300, 6, True)  # 1h and 6h
        agg.add(BASE + 3600, 7, False)  # all windows
        stats = agg.all_stats()
        self.assertEqual(list(stats), ["5m", "1h", "6h"])
        self.assertEqual(stats["5m"].total, 1)
        self.assertEqual(stats["1h"].total, 2)
        self.assertEqual(stats["1h"].errors, 1)
        self.assertEqual(stats["6h"].total, 3)
        self.assertEqual(stats["6h"].p50, 6)

    def test_eviction_bounds_memory(self) -> None:
        agg = SlidingWindowAggregator()
        for i in range(100):
            agg.add(BASE + i * 600, 1, False)
        self.assertLessEqual(len(agg), 21600 // 600)

    def test_out_of_order_within_horizon(self) -> None:
        agg = SlidingWindowAggregator(lateness_s=120)
        self.assertTrue(agg.add(BASE + 100, 1, False))
        self.assertTrue(agg.add(BASE + 10, 2, True))  # 90s late: accepted
        self.assertFalse(agg.add(BASE - 30, 3, True))  # 130s late: dropped
        self.assertEqual(agg.late_dropped, 1)
        self.assertEqual(agg.stats("5m").total, 2)
        self.assertEqual(agg.stats("5m").errors, 1)

    def test_zero_traffic_window(self) -> None:
        agg = SlidingWindowAggregator()
        empty = agg.stats("5m")
        self.assertEqual((empty.total, empty.error_rate, empty.burn_rate), (0, 0.0, 0.0))
        self.assertIsNone(empty.p99)
        agg.add(BASE, 1, True)
        agg.advance(BASE + 1000)
        later = agg.stats("5m")
        self.assertEqual(later.total, 0)
        self.assertEqual(later.burn_rate, 0.0)
        self.assertEqual(agg.stats("1h").errors, 1)

    def test_invalid_windows(self) -> None:
        with self.assertRaises(ValueError):
            SlidingWindowAggregator({})
        with self.assertRaises(ValueError):
            SlidingWindowAggregator({"x": 0})
        with self.assertRaises(KeyError):
            SlidingWindowAggregator().stats("2d")


class TestParsing(unittest.TestCase):
    def test_iso_and_error_flag(self) -> None:
        rec = parse_record(
            {"ts": "2023-11-14T22:13:20Z", "service": "s", "route": "/r", "latency_ms": 3, "error": True}
        )
        self.assertEqual(rec.ts, float(BASE))
        self.assertTrue(rec.error)

    def test_status_error(self) -> None:
        self.assertTrue(parse_record(json.loads(line(BASE, status=503))).error)
        self.assertFalse(parse_record(json.loads(line(BASE, status=404))).error)

    def test_reasons(self) -> None:
        cases = {
            "not_object": [1, 2],
            "missing_ts": {"service": "s"},
            "bad_ts": {"ts": "yesterday"},
            "bad_service": {"ts": 1, "route": "/"},
            "bad_latency": {"ts": 1, "service": "s", "route": "/", "latency_ms": -1},
            "bad_status": {"ts": 1, "service": "s", "route": "/", "latency_ms": 1},
        }
        for reason, obj in cases.items():
            with self.assertRaises(MalformedRecord) as ctx:
                parse_record(obj)
            self.assertEqual(ctx.exception.reason, reason)


class TestAnalyzer(unittest.TestCase):
    def test_malformed_lines_counted(self) -> None:
        lines = [
            line(BASE),
            "{not json",
            "",
            "   ",
            "[1, 2]",
            json.dumps({"ts": BASE, "service": "api"}),
            b"\xff\xfe",
            line(BASE + 1, latency=float("nan")),
            line(BASE + 2),
        ]
        analyzer = analyze_lines(lines)
        self.assertEqual(analyzer.lines, 9)
        self.assertEqual(analyzer.records, 2)
        self.assertEqual(analyzer.blank, 2)
        self.assertEqual(analyzer.malformed, 5)
        self.assertEqual(
            analyzer.malformed_reasons,
            {"bad_json": 1, "not_object": 1, "bad_route": 1, "bad_encoding": 1, "bad_latency": 1},
        )

    def test_grouping(self) -> None:
        lines = [
            line(BASE, "api", "/a", 10),
            line(BASE + 1, "api", "/b", 20),
            line(BASE + 2, "web", "/a", 30, status=500),
            line(BASE + 3, "api", "/a", 40),
        ]
        stats = analyze_lines(lines).group_stats()
        self.assertEqual(list(stats), [("api", "/a"), ("api", "/b"), ("web", "/a")])
        self.assertEqual(stats[("api", "/a")]["5m"].total, 2)
        self.assertEqual(stats[("api", "/a")]["5m"].p99, 40)
        self.assertEqual(stats[("web", "/a")]["5m"].errors, 1)

    def test_out_of_order_global_lateness(self) -> None:
        lines = [
            line(BASE + 500, "api"),
            line(BASE + 460, "web"),  # 40s late: ok
            line(BASE + 300, "web"),  # 200s late: dropped
        ]
        analyzer = analyze_lines(lines, lateness_s=60)
        self.assertEqual(analyzer.records, 2)
        self.assertEqual(analyzer.late_dropped, 1)
        self.assertEqual(analyzer.max_seen_ts, BASE + 500)

    def test_zero_traffic_group_in_short_window(self) -> None:
        lines = [line(BASE, "old", status=500), line(BASE + 3000, "new")]
        analyzer = analyze_lines(lines, lateness_s=0)
        stats = analyzer.group_stats()[("old", "/a")]
        self.assertEqual(stats["5m"].total, 0)
        self.assertEqual(stats["5m"].burn_rate, 0.0)
        self.assertEqual(stats["1h"].errors, 1)
        # 5m has no traffic -> no page, but the 1h/6h burn still raises a ticket.
        self.assertEqual([a.severity for a in analyzer.alerts()], ["ticket"])


class TestAlerts(unittest.TestCase):
    def test_page_fires(self) -> None:
        # 4% errors over the last hour: burn ~40 > 14.4 in both 5m and 1h.
        lines = [line(BASE + i * 3.6, status=500 if i % 25 == 0 else 200) for i in range(1000)]
        alerts = analyze_lines(lines).alerts()
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0].severity, "page")

    def test_ticket_fires_below_page(self) -> None:
        # 1% errors: burn 10 -> ticket (>=6) but not page (<14.4).
        lines = [line(BASE + i * 3.6, status=500 if i % 100 == 0 else 200) for i in range(1000)]
        alerts = analyze_lines(lines).alerts()
        self.assertEqual([a.severity for a in alerts], ["ticket"])

    def test_below_thresholds(self) -> None:
        lines = [line(BASE + i * 3.6, status=500 if i % 500 == 0 else 200) for i in range(1000)]
        self.assertEqual(analyze_lines(lines).alerts(), [])

    def test_threshold_is_inclusive(self) -> None:
        analyzer = LogAnalyzer(slo_target=0.9)
        for i in range(10):
            analyzer.ingest_line(line(BASE + i, status=500 if i < 6 else 200))
        stats = analyzer.group_stats()[("api", "/a")]
        self.assertAlmostEqual(stats["5m"].burn_rate, 6.0)
        policy = AlertPolicy("ticket", stats["5m"].burn_rate, ("5m",))
        alerts = evaluate_alerts("api", "/a", stats, [policy])
        self.assertEqual([a.severity for a in alerts], ["ticket"])

    def test_short_spike_does_not_page(self) -> None:
        # Long healthy hour then a 5-minute spike: 5m burns hot, 1h does not.
        lines = [line(BASE + i * 3, status=200) for i in range(1100)]
        lines += [line(BASE + 3300 + i * 3, status=500 if i % 10 == 0 else 200) for i in range(100)]
        alerts = analyze_lines(lines).alerts()
        self.assertNotIn("page", [a.severity for a in alerts])

    def test_alert_sort_order(self) -> None:
        lines = []
        for i in range(200):
            ts = BASE + i * 18
            lines.append(line(ts, "b", "/x", status=500 if i % 20 == 19 else 200))
            lines.append(line(ts, "a", "/x", status=500 if i % 100 == 99 else 200))
            lines.append(line(ts, "c", "/x", status=500 if i % 10 == 9 else 200))
        alerts = analyze_lines(lines).alerts()
        self.assertEqual(
            [(a.severity, a.service) for a in alerts],
            [("page", "b"), ("page", "c"), ("ticket", "a")],
        )


class TestDigest(unittest.TestCase):
    def sample(self):
        lines = [line(BASE, "web", "/home", 12.5)]
        lines += [line(BASE + i * 3.6, status=500 if i % 25 == 0 else 200, latency=float(i)) for i in range(1000)]
        lines += ["garbage", ""]
        return lines

    def test_json_deterministic(self) -> None:
        first = render_json(analyze_lines(self.sample()).digest())
        second = render_json(analyze_lines(self.sample()).digest())
        self.assertEqual(first, second)
        data = json.loads(first)
        self.assertEqual(data["ingest"]["malformed"], 1)
        self.assertEqual(data["ingest"]["blank"], 1)
        self.assertEqual(data["alerts"][0]["severity"], "page")
        self.assertEqual([g["service"] for g in data["groups"]], ["api", "web"])
        self.assertEqual(data["groups"][1]["windows"]["5m"]["total"], 0)
        self.assertIsNone(data["groups"][1]["windows"]["5m"]["p50"])

    def test_markdown_deterministic(self) -> None:
        md = render_markdown(analyze_lines(self.sample()).digest())
        self.assertEqual(md, render_markdown(analyze_lines(self.sample()).digest()))
        self.assertTrue(md.startswith("# SLO Incident Digest\n"))
        self.assertIn("| PAGE | api | /a |", md)
        self.assertIn("### web /home", md)
        self.assertIn("- Malformed reasons: bad_json=1", md)
        self.assertTrue(md.endswith("\n") and not md.endswith("\n\n"))

    def test_empty_digest(self) -> None:
        analyzer = LogAnalyzer()
        digest = analyzer.digest()
        self.assertEqual(digest["groups"], [])
        md = render_markdown(digest)
        self.assertIn("No alerts firing.", md)
        self.assertIn("No traffic recorded.", md)
        self.assertIn("Evaluated at: n/a", md)
        json.loads(render_json(digest))


if __name__ == "__main__":
    unittest.main()
