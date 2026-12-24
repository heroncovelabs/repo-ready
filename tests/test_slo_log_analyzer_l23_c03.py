import json
import tempfile
import unittest
from pathlib import Path

from repo_ready.slo_log_analyzer_l23_c03 import (
    AlertRule,
    AnalyzerConfig,
    MalformedRecord,
    analyze_file,
    analyze_lines,
    build_digest,
    evaluate_alerts,
    parse_record,
    render_json,
    render_markdown,
)
from repo_ready.slo_windows_l23_c03 import (
    WINDOWS,
    MultiWindowAggregator,
    burn_rate,
    nearest_rank_percentile,
)

T0 = 1_700_000_000.0


def line(ts, service="api", route="/a", latency=10, status=200, **extra):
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

    def test_small_samples_and_unsorted(self):
        self.assertEqual(nearest_rank_percentile([30, 10, 20], 50), 20)
        self.assertEqual(nearest_rank_percentile([30, 10, 20], 99), 30)
        self.assertEqual(nearest_rank_percentile([7], 1), 7)

    def test_empty_and_invalid(self):
        self.assertIsNone(nearest_rank_percentile([], 50))
        with self.assertRaises(ValueError):
            nearest_rank_percentile([1], 0)
        with self.assertRaises(ValueError):
            nearest_rank_percentile([1], 101)


class TestBurnRate(unittest.TestCase):
    def test_basic(self):
        self.assertAlmostEqual(burn_rate(1, 1000, 0.999), 1.0)
        self.assertAlmostEqual(burn_rate(144, 10000, 0.999), 14.4)

    def test_zero_traffic(self):
        self.assertEqual(burn_rate(0, 0, 0.999), 0.0)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            burn_rate(2, 1)
        with self.assertRaises(ValueError):
            burn_rate(0, 1, 1.0)


class TestAggregator(unittest.TestCase):
    def test_default_windows(self):
        self.assertEqual(WINDOWS, {"5m": 300, "1h": 3600, "6h": 21600})

    def test_window_boundaries(self):
        agg = MultiWindowAggregator(lateness_s=0)
        agg.add(T0 - 3600, 100, True)   # exactly 1h old: outside (now-1h, now]
        agg.add(T0 - 3599, 50, False)
        agg.add(T0 - 300, 40, False)    # exactly 5m old: outside 5m window
        agg.add(T0, 30, True)
        snap = agg.snapshot()
        self.assertEqual(snap["5m"].requests, 1)
        self.assertEqual(snap["1h"].requests, 3)
        self.assertEqual(snap["6h"].requests, 4)
        self.assertEqual(snap["6h"].errors, 2)
        self.assertEqual(snap["6h"].p50, 40)
        self.assertEqual(snap["6h"].p99, 100)

    def test_out_of_order_within_horizon_matches_in_order(self):
        events = [(T0 + i, float(i % 7), i % 5 == 0) for i in range(50)]
        ordered = MultiWindowAggregator(lateness_s=120)
        for e in events:
            ordered.add(*e)
        shuffled = MultiWindowAggregator(lateness_s=120)
        for e in list(reversed(events[25:])) + list(reversed(events[:25])):
            self.assertTrue(shuffled.add(*e))
        self.assertEqual(ordered.snapshot(), shuffled.snapshot())
        self.assertGreater(shuffled.out_of_order, 0)
        self.assertEqual(shuffled.late_dropped, 0)

    def test_late_event_dropped(self):
        agg = MultiWindowAggregator(lateness_s=30)
        agg.add(T0, 10, False)
        self.assertTrue(agg.add(T0 - 30, 10, False))
        self.assertFalse(agg.add(T0 - 31, 10, False))
        self.assertEqual(agg.late_dropped, 1)
        self.assertEqual(agg.stats("5m").requests, 2)

    def test_zero_traffic_window(self):
        agg = MultiWindowAggregator()
        agg.add(T0, 10, True)
        stats = agg.stats("5m", now=T0 + 1000)
        self.assertEqual(stats.requests, 0)
        self.assertEqual(stats.burn_rate, 0.0)
        self.assertEqual(stats.error_rate, 0.0)
        self.assertIsNone(stats.p50)
        empty = MultiWindowAggregator().snapshot()
        self.assertTrue(all(s.requests == 0 and s.burn_rate == 0.0 for s in empty.values()))

    def test_eviction_bounds_memory(self):
        agg = MultiWindowAggregator(lateness_s=0)
        for i in range(10):
            agg.add(T0 + i * 10_000, 1, False)
        self.assertLessEqual(len(agg), 4)


class TestParsing(unittest.TestCase):
    def test_parse_valid(self):
        rec = parse_record(line("2023-11-14T22:13:20Z", status=503))
        self.assertEqual(rec.timestamp, T0)
        self.assertTrue(rec.is_error)
        self.assertFalse(parse_record(line(T0, status=404)).is_error)
        self.assertTrue(parse_record(line(T0, status=200, error=True)).is_error)

    def test_malformed_reasons(self):
        cases = {
            "{not json": "invalid_json",
            "[1, 2]": "not_object",
            line("yesterday"): "bad_timestamp",
            line(T0, service=""): "bad_service",
            line(T0, route=5): "bad_route",
            line(T0, latency=-1): "bad_latency",
            line(T0, latency="fast"): "bad_latency",
            line(T0, status="ok"): "bad_status",
        }
        for text, reason in cases.items():
            with self.assertRaises(MalformedRecord) as ctx:
                parse_record(text)
            self.assertEqual(ctx.exception.reason, reason, text)


class TestAnalyzer(unittest.TestCase):
    def test_groups_and_malformed_counted(self):
        lines = [
            line(T0, "api", "/a"),
            line(T0 + 1, "api", "/b", status=500),
            "garbage",
            "",
            '"string"',
            line(T0 + 2, "web", "/a"),
            line(T0 + 3, "api", "/a", latency=None),
        ]
        result = analyze_lines(iter(lines))
        self.assertEqual(sorted(result.groups), [("api", "/a"), ("api", "/b"), ("web", "/a")])
        self.assertEqual(result.records, 3)
        self.assertEqual(result.malformed_total, 3)
        self.assertEqual(dict(result.malformed), {"invalid_json": 1, "not_object": 1, "bad_latency": 1})
        self.assertEqual(result.lines_read, 7)

    def test_global_lateness_horizon(self):
        lines = [line(T0, "a"), line(T0 + 500, "b"), line(T0 + 450, "a"), line(T0 + 100, "c")]
        result = analyze_lines(lines, AnalyzerConfig(lateness_s=60))
        self.assertEqual(result.late_dropped, 1)
        self.assertNotIn(("c", "/a"), result.groups)
        self.assertEqual(result.records, 3)

    def test_quiet_group_has_zero_traffic_windows(self):
        lines = [line(T0, "old", status=500), line(T0 + 7200, "new")]
        stats = analyze_lines(lines).window_stats()
        old = stats[("old", "/a")]
        self.assertEqual(old["5m"].requests, 0)
        self.assertEqual(old["1h"].burn_rate, 0.0)
        self.assertEqual(old["6h"].requests, 1)

    def test_analyze_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "log.jsonl"
            path.write_text(line(T0) + "\nnope\n", encoding="utf-8")
            result = analyze_file(path)
        self.assertEqual(result.records, 1)
        self.assertEqual(result.malformed_total, 1)


def traffic(service, start, seconds, every, error_every):
    out = []
    for i, t in enumerate(range(0, seconds, every)):
        status = 500 if error_every and i % error_every == 0 else 200
        out.append(line(start + t, service, latency=10 + i % 100, status=status))
    return out


class TestAlerts(unittest.TestCase):
    def test_page_fires_on_fast_burn(self):
        # 2% errors over the last hour -> burn 20 in both 1h and 5m.
        result = analyze_lines(traffic("api", T0, 3600, 1, 50))
        alerts = result.alerts()
        self.assertEqual([(a.severity, a.service) for a in alerts], [("page", "api")])

    def test_ticket_on_slow_burn(self):
        # 1% errors -> burn 10: below page threshold 14.4, above ticket 6.
        result = analyze_lines(traffic("api", T0, 6 * 3600, 10, 100))
        self.assertEqual([a.severity for a in result.alerts()], ["ticket"])

    def test_no_alert_below_threshold(self):
        result = analyze_lines(traffic("api", T0, 3600, 1, 500))  # burn 2
        self.assertEqual(result.alerts(), [])

    def test_short_window_must_also_burn(self):
        # Errors only in the first 55 minutes; last 5 minutes clean.
        lines = traffic("api", T0, 3300, 1, 10) + traffic("api", T0 + 3300, 300, 1, 0)
        stats = analyze_lines(lines).window_stats()[("api", "/a")]
        self.assertGreater(stats["1h"].burn_rate, 14.4)
        self.assertEqual(stats["5m"].burn_rate, 0.0)
        self.assertEqual([a.severity for a in analyze_lines(lines).alerts()], ["ticket"])

    def test_threshold_boundary_inclusive(self):
        agg = MultiWindowAggregator()
        # 144 errors out of 10000 => burn exactly 14.4 with slo 0.999
        for i in range(10000):
            agg.add(T0 + i * 0.01, 1, i < 144)
        snap = {("s", "/r"): agg.snapshot()}
        rules = [AlertRule("page", "1h", "5m", 14.4)]
        self.assertEqual(len(evaluate_alerts(snap, rules)), 1)
        rules = [AlertRule("page", "1h", "5m", 14.5)]
        self.assertEqual(evaluate_alerts(snap, rules), [])

    def test_invalid_rule_window(self):
        with self.assertRaises(ValueError):
            AnalyzerConfig(rules=[AlertRule("page", "30m", "5m", 1.0)])
        with self.assertRaises(ValueError):
            AlertRule("warn", "1h", "5m", 1.0)


class TestReports(unittest.TestCase):
    def lines(self):
        return (
            traffic("api", T0, 3600, 1, 50)
            + traffic("web", T0, 3600, 30, 0)
            + ["bad", line(T0, "api", status=None)]
        )

    def test_json_deterministic_regardless_of_order(self):
        a = render_json(analyze_lines(self.lines()))
        b = render_json(analyze_lines(self.lines()))
        self.assertEqual(a, b)
        lines = self.lines()
        mixed = render_json(analyze_lines(lines[3600:] + lines[:3600], AnalyzerConfig(lateness_s=10_000)))
        same = render_json(analyze_lines(lines, AnalyzerConfig(lateness_s=10_000)))
        self.assertEqual(json.loads(mixed)["groups"], json.loads(same)["groups"])
        digest = json.loads(a)
        self.assertEqual(digest["summary"]["pages"], 1)
        self.assertEqual(digest["summary"]["malformed"], {"bad_status": 1, "invalid_json": 1})
        self.assertEqual([g["service"] for g in digest["groups"]], ["api", "web"])
        self.assertEqual(digest["evaluated_at"], "2023-11-14T23:13:19Z")

    def test_markdown_content(self):
        md = render_markdown(analyze_lines(self.lines()))
        self.assertEqual(md, render_markdown(analyze_lines(self.lines())))
        self.assertTrue(md.startswith("# SLO Incident Digest\n"))
        self.assertIn("| PAGE | api | /a | 1h+5m |", md)
        self.assertIn("### web /a", md)
        self.assertIn("  - invalid_json: 1", md)
        self.assertTrue(md.endswith("\n") and not md.endswith("\n\n"))

    def test_empty_input_reports(self):
        result = analyze_lines([])
        md = render_markdown(result)
        self.assertIn("No alerts firing.", md)
        self.assertIn("No traffic.", md)
        digest = build_digest(result)
        self.assertIsNone(digest["evaluated_at"])
        self.assertEqual(digest["groups"], [])


if __name__ == "__main__":
    unittest.main()
