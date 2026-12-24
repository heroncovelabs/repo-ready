import json
import os
import tempfile
import unittest

from repo_ready.slo_log_analyzer_l23_d03 import (
    DEFAULT_POLICIES,
    AlertPolicy,
    LogAnalyzer,
    parse_record,
    render_json,
    render_markdown,
)
from repo_ready.slo_windows_l23_d03 import (
    WINDOWS,
    SlidingWindow,
    burn_rate,
    nearest_rank_percentile,
)

T0 = 1_700_000_000


def line(ts, service="api", route="/users", latency=10, status=200, **extra) -> str:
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
        self.assertEqual(nearest_rank_percentile(values, 0), 1)

    def test_unsorted_and_small(self) -> None:
        self.assertEqual(nearest_rank_percentile([30, 10, 20], 50), 20)
        self.assertEqual(nearest_rank_percentile([30, 10, 20], 99), 30)
        self.assertEqual(nearest_rank_percentile([7], 95), 7)

    def test_empty_and_invalid(self) -> None:
        self.assertIsNone(nearest_rank_percentile([], 50))
        with self.assertRaises(ValueError):
            nearest_rank_percentile([1], 101)
        with self.assertRaises(TypeError):
            nearest_rank_percentile([1], True)


class TestBurnRate(unittest.TestCase):
    def test_burn_rate(self) -> None:
        self.assertAlmostEqual(burn_rate(1, 1000, 0.999), 1.0)
        self.assertAlmostEqual(burn_rate(10, 100, 0.99), 10.0)

    def test_zero_traffic(self) -> None:
        self.assertEqual(burn_rate(0, 0, 0.999), 0.0)

    def test_invalid(self) -> None:
        with self.assertRaises(ValueError):
            burn_rate(2, 1, 0.99)
        with self.assertRaises(ValueError):
            burn_rate(0, 1, 1.0)


class TestSlidingWindow(unittest.TestCase):
    def test_half_open_interval(self) -> None:
        window = SlidingWindow("5m", 300)
        window.add(T0, 1, False)
        window.add(T0 + 300, 2, True)
        stats = window.stats(T0 + 300, 0.99)
        self.assertEqual(stats.total, 1)
        self.assertEqual(stats.errors, 1)
        self.assertEqual(stats.p50, 2)

    def test_out_of_order_insertion_is_order_independent(self) -> None:
        a, b = SlidingWindow("1h", 3600), SlidingWindow("1h", 3600)
        events = [(T0 + i, float(i * 3 % 17), i % 4 == 0) for i in range(50)]
        for event in events:
            a.add(*event)
        for event in reversed(events):
            b.add(*event)
        self.assertEqual(a.stats(T0 + 49, 0.99), b.stats(T0 + 49, 0.99))

    def test_empty_window(self) -> None:
        stats = SlidingWindow("6h", 21600).stats(T0, 0.999)
        self.assertEqual((stats.total, stats.errors, stats.error_rate, stats.burn_rate), (0, 0, 0.0, 0.0))
        self.assertIsNone(stats.p99)

    def test_evict(self) -> None:
        window = SlidingWindow("5m", 300)
        for i in range(10):
            window.add(T0 + i * 60, 1, False)
        self.assertEqual(window.evict(T0 + 540), 5)
        self.assertEqual(len(window), 5)

    def test_windows(self) -> None:
        self.assertEqual(dict(WINDOWS), {"5m": 300, "1h": 3600, "6h": 21600})


class TestParseRecord(unittest.TestCase):
    def test_iso_timestamp(self) -> None:
        ts, *_ = parse_record(line("2023-11-14T22:13:20Z"))
        self.assertEqual(ts, float(T0))

    def test_error_flag_overrides_status(self) -> None:
        self.assertTrue(parse_record(line(T0, status=200, error=True))[4])
        self.assertTrue(parse_record(line(T0, status=503))[4])
        self.assertFalse(parse_record(line(T0, status=404))[4])


class TestMalformed(unittest.TestCase):
    def test_counts_reasons_without_crashing(self) -> None:
        analyzer = LogAnalyzer()
        lines = [
            "{not json",
            "[1, 2]",
            line("yesterday"),
            line(T0, service=""),
            line(T0, route=None),
            line(T0, latency=-1),
            line(T0, latency="fast"),
            line(T0, status="ok"),
            line(T0, status=True),
            "",
            "   ",
            b"\xff\xfe",
            line(T0),
        ]
        self.assertEqual(analyzer.ingest_lines(lines), 1)
        self.assertEqual(
            analyzer.malformed,
            {
                "invalid_json": 2,
                "not_object": 1,
                "invalid_timestamp": 1,
                "invalid_service": 1,
                "invalid_route": 1,
                "invalid_latency": 2,
                "invalid_status": 2,
            },
        )
        self.assertEqual(analyzer.malformed_total, 10)
        self.assertEqual(analyzer.lines, 11)
        self.assertEqual(analyzer.accepted, 1)

    def test_nan_latency_rejected(self) -> None:
        analyzer = LogAnalyzer()
        self.assertFalse(analyzer.ingest_line('{"ts": 1, "service": "a", "route": "/", "latency_ms": NaN, "status": 200}'))
        self.assertEqual(analyzer.malformed, {"invalid_latency": 1})


class TestOutOfOrder(unittest.TestCase):
    def test_within_horizon_matches_in_order(self) -> None:
        events = [line(T0 + i, latency=i, status=500 if i % 5 == 0 else 200) for i in range(30)]
        shuffled = events[10:20] + events[:10] + events[20:]
        in_order, out_of_order = LogAnalyzer(lateness_seconds=30), LogAnalyzer(lateness_seconds=30)
        in_order.ingest_lines(events)
        out_of_order.ingest_lines(shuffled)
        self.assertEqual(out_of_order.late, 0)
        self.assertEqual(render_json(in_order.digest()), render_json(out_of_order.digest()))

    def test_beyond_horizon_is_dropped(self) -> None:
        analyzer = LogAnalyzer(lateness_seconds=60)
        self.assertTrue(analyzer.ingest_line(line(T0 + 1000)))
        self.assertTrue(analyzer.ingest_line(line(T0 + 940)))
        self.assertFalse(analyzer.ingest_line(line(T0 + 939)))
        self.assertEqual(analyzer.late, 1)
        self.assertEqual(analyzer.accepted, 2)
        self.assertEqual(analyzer.window_stats("api", "/users")["5m"].total, 2)

    def test_zero_lateness(self) -> None:
        analyzer = LogAnalyzer(lateness_seconds=0)
        analyzer.ingest_lines([line(T0 + 10), line(T0 + 10), line(T0 + 9)])
        self.assertEqual((analyzer.accepted, analyzer.late), (2, 1))

    def test_invalid_lateness(self) -> None:
        with self.assertRaises(ValueError):
            LogAnalyzer(lateness_seconds=-1)


class TestGrouping(unittest.TestCase):
    def test_per_service_and_route(self) -> None:
        analyzer = LogAnalyzer()
        analyzer.ingest_lines(
            [
                line(T0, "api", "/a", 10),
                line(T0 + 1, "api", "/b", 20),
                line(T0 + 2, "web", "/a", 30, 500),
                line(T0 + 3, "api", "/a", 40),
            ]
        )
        self.assertEqual(analyzer.groups(), [("api", "/a"), ("api", "/b"), ("web", "/a")])
        stats = analyzer.window_stats("api", "/a")["5m"]
        self.assertEqual((stats.total, stats.p50, stats.p99), (2, 10, 40))
        self.assertEqual(analyzer.window_stats("web", "/a")["1h"].errors, 1)

    def test_windows_differ_by_size(self) -> None:
        analyzer = LogAnalyzer()
        analyzer.ingest_lines([line(T0), line(T0 + 5400), line(T0 + 7200)])
        stats = analyzer.window_stats("api", "/users")
        self.assertEqual((stats["5m"].total, stats["1h"].total, stats["6h"].total), (1, 2, 3))

    def test_eviction_bounds_memory(self) -> None:
        analyzer = LogAnalyzer(lateness_seconds=0)
        analyzer.ingest_lines(line(T0 + i * 600) for i in range(100))
        self.assertLessEqual(len(analyzer._groups[("api", "/users")]["6h"]), 37)

    def test_ingest_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "log.jsonl")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(line(T0) + "\n\nbad\n" + line(T0 + 1) + "\n")
            analyzer = LogAnalyzer()
            self.assertEqual(analyzer.ingest_file(path), 2)
            self.assertEqual(analyzer.malformed, {"invalid_json": 1})


def traffic(analyzer, end, seconds, errors_per_100, route="/users") -> None:
    """One request per second over (end - seconds, end] with the given error share."""
    for i in range(seconds):
        ts = end - seconds + 1 + i
        analyzer.ingest_line(line(ts, route=route, status=500 if i % 100 < errors_per_100 else 200))


class TestAlerts(unittest.TestCase):
    def test_page_when_both_windows_burn_fast(self) -> None:
        analyzer = LogAnalyzer(slo_target=0.99)
        traffic(analyzer, T0 + 3600, 3600, 15)  # burn rate 15 in every window
        alerts = analyzer.evaluate()
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0].severity, "page")
        self.assertEqual((alerts[0].long_window, alerts[0].short_window), ("1h", "5m"))
        self.assertAlmostEqual(alerts[0].long_burn_rate, 15.0)

    def test_threshold_is_inclusive(self) -> None:
        analyzer = LogAnalyzer(slo_target=0.9, policies=[AlertPolicy("page", "1h", "5m", 10.0)])
        traffic(analyzer, T0 + 3600, 3600, 100)  # error rate 1.0 / 0.1 budget = 10
        self.assertEqual([a.severity for a in analyzer.evaluate()], ["page"])

    def test_just_below_threshold_does_not_fire(self) -> None:
        analyzer = LogAnalyzer(slo_target=0.99)
        traffic(analyzer, T0 + 3600, 3600, 14)  # burn rate 14: below page, above ticket
        self.assertEqual([a.severity for a in analyzer.evaluate()], ["ticket"])
        quiet = LogAnalyzer(slo_target=0.99)
        traffic(quiet, T0 + 3600, 3600, 5)  # burn rate 5: below both
        self.assertEqual(quiet.evaluate(), [])

    def test_short_window_recovered_suppresses_page(self) -> None:
        analyzer = LogAnalyzer(slo_target=0.99)
        traffic(analyzer, T0 + 3300, 3300, 20)
        traffic(analyzer, T0 + 3600, 300, 0)
        stats = analyzer.window_stats("api", "/users")
        self.assertGreater(stats["1h"].burn_rate, 14.4)
        self.assertEqual(stats["5m"].burn_rate, 0.0)
        self.assertEqual([a.severity for a in analyzer.evaluate()], ["ticket"])

    def test_ticket_on_slow_burn(self) -> None:
        analyzer = LogAnalyzer(slo_target=0.99)
        traffic(analyzer, T0 + 21600, 21600, 8)  # burn rate 8
        alerts = analyzer.evaluate()
        self.assertEqual([(a.severity, a.long_window, a.short_window) for a in alerts], [("ticket", "6h", "1h")])

    def test_one_alert_per_group_most_severe(self) -> None:
        analyzer = LogAnalyzer(slo_target=0.99, lateness_seconds=21600)
        traffic(analyzer, T0 + 21600, 21600, 50, route="/hot")
        traffic(analyzer, T0 + 21600, 21600, 8, route="/warm")
        alerts = analyzer.evaluate()
        self.assertEqual([(a.route, a.severity) for a in alerts], [("/hot", "page"), ("/warm", "ticket")])

    def test_zero_traffic_window_no_alert_no_error(self) -> None:
        analyzer = LogAnalyzer(slo_target=0.99)
        traffic(analyzer, T0 + 600, 600, 100)
        later = T0 + 600 + 400  # 5m window is now empty
        stats = analyzer.window_stats("api", "/users", later)
        self.assertEqual(stats["5m"].total, 0)
        self.assertEqual(stats["5m"].burn_rate, 0.0)
        self.assertIsNone(stats["5m"].p50)
        # The empty 5m window suppresses the page; the slower ticket still fires.
        self.assertEqual([a.severity for a in analyzer.evaluate(later)], ["ticket"])
        far = T0 + 600 + 21600
        self.assertEqual(analyzer.window_stats("api", "/users", far)["6h"].total, 0)
        self.assertEqual(analyzer.evaluate(far), [])

    def test_empty_analyzer(self) -> None:
        analyzer = LogAnalyzer()
        self.assertEqual(analyzer.evaluate(), [])
        digest = analyzer.digest()
        self.assertEqual(digest["groups"], [])
        self.assertIn("No traffic.", render_markdown(digest))
        stats = analyzer.window_stats("missing", "/x")
        self.assertEqual(stats["6h"].burn_rate, 0.0)

    def test_policy_validation(self) -> None:
        with self.assertRaises(ValueError):
            AlertPolicy("sms", "1h", "5m", 1)
        with self.assertRaises(ValueError):
            AlertPolicy("page", "1d", "5m", 1)
        self.assertEqual([p.severity for p in DEFAULT_POLICIES], ["page", "ticket"])


class TestReports(unittest.TestCase):
    def build(self, order):
        analyzer = LogAnalyzer(slo_target=0.99, lateness_seconds=600)
        lines = [line(T0 + i, "api", "/hot", 100 + i, 500) for i in range(20)]
        lines += [line(T0 + i, "web", "/", 5, 200) for i in range(20)]
        lines += ["garbage"]
        analyzer.ingest_lines(order(lines))
        return analyzer.digest()

    def test_json_deterministic_and_order_independent(self) -> None:
        first = render_json(self.build(lambda xs: xs))
        second = render_json(self.build(lambda xs: list(reversed(xs))))
        self.assertEqual(first, second)
        parsed = json.loads(first)
        self.assertEqual(parsed["ingest"]["malformed"], 1)
        self.assertEqual(parsed["alerts"][0]["severity"], "page")
        self.assertEqual(parsed["groups"][0]["windows"]["5m"]["p95"], 118)
        self.assertTrue(first.endswith("\n"))

    def test_markdown_deterministic(self) -> None:
        digest = self.build(lambda xs: xs)
        text = render_markdown(digest)
        self.assertEqual(text, render_markdown(self.build(lambda xs: list(reversed(xs)))))
        self.assertTrue(text.startswith("# SLO incident digest\n"))
        self.assertIn("| PAGE | api | /hot | 1h/5m | 100.00/100.00 | 14.40 |", text)
        self.assertIn("### web /", text)
        self.assertIn("  - invalid_json: 1", text)
        self.assertIn("| 5m | 20 | 20 | 100.00% | 100.00 | 109.00 | 118.00 | 119.00 |", text)

    def test_markdown_no_alerts(self) -> None:
        analyzer = LogAnalyzer()
        analyzer.ingest_line(line(T0))
        self.assertIn("No alerts.", render_markdown(analyzer.digest()))


if __name__ == "__main__":
    unittest.main()
