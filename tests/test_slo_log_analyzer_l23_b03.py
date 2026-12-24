import json
import unittest

from repo_ready.slo_log_analyzer_l23_b03 import (
    AlertPolicy,
    LogAnalyzer,
    MalformedRecord,
    analyze_jsonl,
    evaluate_alerts,
    parse_record,
    render_json,
    render_markdown,
)
from repo_ready.slo_windows_l23_b03 import (
    Sample,
    WindowAggregator,
    burn_rate,
    nearest_rank,
)

T0 = 1_700_000_000


def line(ts, service="api", route="/users", latency=10, status=200) -> str:
    return json.dumps(
        {"ts": ts, "service": service, "route": route, "latency_ms": latency, "status": status}
    )


def window(report, service, route, name):
    group = next(g for g in report.groups if (g.service, g.route) == (service, route))
    return next(w for w in group.windows if w.window == name)


class TestNearestRank(unittest.TestCase):
    def test_exact_nearest_rank(self) -> None:
        values = list(range(1, 101))
        self.assertEqual(nearest_rank(values, 50), 50)
        self.assertEqual(nearest_rank(values, 95), 95)
        self.assertEqual(nearest_rank(values, 99), 99)
        self.assertEqual(nearest_rank([7, 9, 30], 50), 9)
        self.assertEqual(nearest_rank([7, 9, 30], 99), 30)
        self.assertEqual(nearest_rank([4], 1), 4)

    def test_empty_is_none(self) -> None:
        self.assertIsNone(nearest_rank([], 99))

    def test_rejects_bad_percentile(self) -> None:
        with self.assertRaises(ValueError):
            nearest_rank([1], 0)
        with self.assertRaises(ValueError):
            nearest_rank([1], 101)


class TestBurnRate(unittest.TestCase):
    def test_budget_ratio(self) -> None:
        self.assertEqual(burn_rate(1, 1000, 0.999), 1.0)
        self.assertEqual(burn_rate(144, 10000, 0.999), 14.4)
        self.assertEqual(burn_rate(0, 50, 0.999), 0.0)

    def test_zero_traffic_does_not_divide(self) -> None:
        self.assertEqual(burn_rate(0, 0, 0.999), 0.0)

    def test_rejects_bad_target(self) -> None:
        for target in (0, 1, 1.5):
            with self.assertRaises(ValueError):
                burn_rate(0, 1, target)


class TestWindowAggregator(unittest.TestCase):
    def test_windows_cover_half_open_ranges(self) -> None:
        agg = WindowAggregator(0.99)
        for offset, latency, error in [(0, 100, True), (1, 50, False), (21300, 5, False), (21600, 1, True)]:
            agg.add(Sample(T0 + offset, latency, error))
        stats = {s.window: s for s in agg.stats(T0 + 21600)}
        self.assertEqual([s.window for s in agg.stats(T0)], ["5m", "1h", "6h"])
        # Windows are (now - d, now]: a sample exactly d seconds old is excluded.
        self.assertEqual(stats["5m"].requests, 1)
        self.assertEqual(stats["1h"].requests, 2)
        self.assertEqual(stats["6h"].requests, 3)
        self.assertEqual(stats["6h"].errors, 1)
        self.assertEqual(stats["6h"].p50_ms, 5)
        self.assertEqual(stats["6h"].p99_ms, 50)

    def test_out_of_order_add_matches_sorted(self) -> None:
        samples = [Sample(T0 + i, float(i % 7), i % 5 == 0) for i in range(50)]
        ordered, shuffled = WindowAggregator(0.999), WindowAggregator(0.999)
        for sample in samples:
            ordered.add(sample)
        for sample in reversed(samples):
            shuffled.add(sample)
        self.assertEqual(ordered.stats(T0 + 49), shuffled.stats(T0 + 49))

    def test_evict_keeps_longest_window(self) -> None:
        agg = WindowAggregator(0.999)
        agg.add(Sample(T0, 1, False))
        agg.add(Sample(T0 + 10, 1, False))
        agg.evict(T0 + 21600)
        self.assertEqual(len(agg), 1)

    def test_empty_window_stats(self) -> None:
        stats = WindowAggregator(0.999).stats(T0)
        for s in stats:
            self.assertEqual((s.requests, s.errors, s.error_rate, s.burn_rate), (0, 0, 0.0, 0.0))
            self.assertIsNone(s.p50_ms)

    def test_rejects_bad_config(self) -> None:
        with self.assertRaises(ValueError):
            WindowAggregator(0.999, {})
        with self.assertRaises(ValueError):
            WindowAggregator(0.999, {"x": 0})


class TestParseRecord(unittest.TestCase):
    def test_valid_record(self) -> None:
        record = parse_record(line(T0, status=503))
        self.assertEqual((record.ts, record.service, record.route), (T0, "api", "/users"))
        self.assertTrue(record.is_error)
        self.assertFalse(parse_record(line(T0, status=404)).is_error)

    def test_iso_timestamp(self) -> None:
        self.assertEqual(parse_record(line("2023-11-14T22:13:20Z")).ts, T0)
        self.assertEqual(parse_record(line("2023-11-14T22:13:20")).ts, T0)

    def test_malformed_reasons(self) -> None:
        cases = {
            "{not json": "invalid_json",
            "[1, 2]": "not_an_object",
            json.dumps({"service": "a"}): "missing_ts",
            line("yesterday"): "invalid_ts",
            line(True): "invalid_ts",
            line(T0, service=""): "invalid_service",
            line(T0, route=None): "invalid_route",
            line(T0, latency=-1): "invalid_latency_ms",
            line(T0, latency="fast"): "invalid_latency_ms",
            line(T0, latency=10**400): "invalid_latency_ms",
            line(T0, status="500"): "invalid_status",
            line(T0, status=False): "invalid_status",
        }
        for text, reason in cases.items():
            with self.subTest(text=text):
                with self.assertRaises(MalformedRecord) as ctx:
                    parse_record(text)
                self.assertEqual(ctx.exception.reason, reason)


class TestIngestion(unittest.TestCase):
    def test_groups_by_service_and_route(self) -> None:
        report = analyze_jsonl(
            [
                line(T0, "api", "/users", 10),
                line(T0 + 1, "api", "/orders", 20, 500),
                line(T0 + 2, "web", "/users", 30),
                line(T0 + 3, "api", "/users", 40),
            ]
        )
        self.assertEqual(
            [(g.service, g.route) for g in report.groups],
            [("api", "/orders"), ("api", "/users"), ("web", "/users")],
        )
        users = window(report, "api", "/users", "5m")
        self.assertEqual((users.requests, users.errors, users.p50_ms, users.p99_ms), (2, 0, 10, 40))
        self.assertEqual(window(report, "api", "/orders", "5m").errors, 1)
        self.assertEqual(report.accepted, 4)

    def test_malformed_lines_are_counted_not_raised(self) -> None:
        report = analyze_jsonl(
            [line(T0), "garbage", "", "   \n", "null", line(T0 + 1, latency=None), line(T0 + 2)]
        )
        self.assertEqual(report.accepted, 2)
        self.assertEqual(report.malformed, 3)
        self.assertEqual(
            report.malformed_reasons,
            {"invalid_json": 1, "invalid_latency_ms": 1, "not_an_object": 1},
        )

    def test_streams_from_iterator(self) -> None:
        analyzer = LogAnalyzer()
        analyzer.ingest(line(T0 + i) + "\n" for i in range(3))
        analyzer.ingest_line(line(T0 + 3))
        self.assertEqual(analyzer.report().accepted, 4)
        self.assertEqual(analyzer.watermark, T0 + 3)


class TestOutOfOrder(unittest.TestCase):
    def test_late_within_horizon_is_merged(self) -> None:
        in_order = analyze_jsonl([line(T0 + i, latency=i) for i in range(0, 60, 10)], lateness_s=60)
        shuffled = analyze_jsonl(
            [line(T0 + i, latency=i) for i in (50, 10, 40, 0, 30, 20)], lateness_s=60
        )
        self.assertEqual(shuffled.late, 0)
        self.assertEqual(shuffled.groups, in_order.groups)
        self.assertEqual(render_json(shuffled), render_json(in_order))

    def test_beyond_horizon_is_dropped(self) -> None:
        report = analyze_jsonl(
            [line(T0 + 100), line(T0 + 40, status=500), line(T0 + 39, status=500)], lateness_s=60
        )
        self.assertEqual(report.accepted, 2)
        self.assertEqual(report.late, 1)
        self.assertEqual(window(report, "api", "/users", "5m").errors, 1)

    def test_zero_lateness_drops_any_regression(self) -> None:
        report = analyze_jsonl([line(T0 + 5), line(T0 + 5), line(T0 + 4)], lateness_s=0)
        self.assertEqual((report.accepted, report.late), (2, 1))

    def test_rejects_negative_lateness(self) -> None:
        with self.assertRaises(ValueError):
            LogAnalyzer(lateness_s=-1)


class TestZeroTraffic(unittest.TestCase):
    def test_idle_group_has_empty_short_window(self) -> None:
        report = analyze_jsonl(
            [line(T0, "api", "/old", status=500), line(T0 + 3600, "api", "/new")]
        )
        idle = window(report, "api", "/old", "5m")
        self.assertEqual((idle.requests, idle.error_rate, idle.burn_rate), (0, 0.0, 0.0))
        self.assertIsNone(idle.p95_ms)
        self.assertEqual(window(report, "api", "/old", "6h").errors, 1)
        self.assertEqual(report.alerts, ())
        self.assertIn("| 5m | 0 | 0 | 0.00% | 0.00 | - | - | - |", render_markdown(report))

    def test_empty_input(self) -> None:
        report = analyze_jsonl([])
        self.assertIsNone(report.watermark)
        self.assertEqual(report.groups, ())
        self.assertIn("No alerts firing.", render_markdown(report))
        self.assertEqual(json.loads(render_json(report))["accepted"], 0)


def traffic(total: int, errors: int, start: int, span: int, **kw) -> list[str]:
    """``total`` evenly spaced requests over ``span`` seconds, errors first."""
    return [
        line(start + i * span // total, status=500 if i < errors else 200, **kw)
        for i in range(total)
    ]


class TestBurnRateAlerts(unittest.TestCase):
    def test_page_at_threshold(self) -> None:
        # 144 errors in 10000 requests within 5 minutes: burn rate exactly 14.4.
        report = analyze_jsonl(traffic(10000, 144, T0, 299))
        self.assertEqual(window(report, "api", "/users", "5m").burn_rate, 14.4)
        self.assertEqual([a.severity for a in report.alerts], ["page", "ticket"])
        page = report.alerts[0]
        self.assertEqual((page.long_window, page.short_window), ("1h", "5m"))
        self.assertEqual((page.long_burn_rate, page.short_burn_rate), (14.4, 14.4))

    def test_just_below_page_threshold_only_tickets(self) -> None:
        report = analyze_jsonl(traffic(10000, 143, T0, 299))
        self.assertEqual([a.severity for a in report.alerts], ["ticket"])

    def test_below_ticket_threshold_is_quiet(self) -> None:
        report = analyze_jsonl(traffic(10000, 59, T0, 299))
        self.assertEqual(report.alerts, ())
        report = analyze_jsonl(traffic(10000, 60, T0, 299))
        self.assertEqual([a.severity for a in report.alerts], ["ticket"])

    def test_page_needs_both_windows(self) -> None:
        # An old burst keeps the 1h burn high, but the last 5m are clean.
        lines = traffic(1000, 1000, T0, 60) + traffic(10000, 0, T0 + 1200, 299)
        report = analyze_jsonl(lines)
        self.assertGreater(window(report, "api", "/users", "1h").burn_rate, 14.4)
        self.assertEqual(window(report, "api", "/users", "5m").burn_rate, 0.0)
        self.assertNotIn("page", [a.severity for a in report.alerts])

    def test_alerts_sorted_by_severity_then_group(self) -> None:
        lines = (
            traffic(1000, 100, T0, 299, service="b")
            + traffic(1000, 100, T0, 299, service="a")
        )
        report = analyze_jsonl(sorted(lines, key=lambda text: json.loads(text)["ts"]))
        self.assertEqual(
            [(a.severity, a.service) for a in report.alerts],
            [("page", "a"), ("page", "b"), ("ticket", "a"), ("ticket", "b")],
        )

    def test_custom_policy(self) -> None:
        policy = AlertPolicy("ticket", long_window="6h", short_window="5m", threshold=1.0)
        report = analyze_jsonl(traffic(1000, 1, T0, 299), policies=[policy])
        self.assertEqual(len(report.alerts), 1)
        group = report.groups[0]
        self.assertEqual(evaluate_alerts("api", "/users", group.windows, [policy]), list(report.alerts))

    def test_rejects_unknown_policy_window(self) -> None:
        with self.assertRaises(ValueError):
            LogAnalyzer(policies=[AlertPolicy("page", "30d", "5m", 1.0)])
        with self.assertRaises(ValueError):
            LogAnalyzer(policies=[AlertPolicy("sms", "1h", "5m", 1.0)])


class TestDigest(unittest.TestCase):
    LINES = [
        line(T0, "api", "/users", 12, 200),
        line(T0 + 5, "api", "/users", 250, 503),
        line(T0 + 2, "web", "/", 7, 200),
        "not json",
    ]

    def test_markdown_is_exact(self) -> None:
        report = analyze_jsonl(self.LINES, slo_target=0.99)
        expected = "\n".join(
            [
                "# SLO incident digest",
                "",
                "- SLO target: 99.0000%",
                f"- Watermark: {T0 + 5:g}",
                "- Records: 3 accepted, 1 malformed, 0 late",
                "  - invalid_json: 1",
                "",
                "## Alerts",
                "",
                "| Severity | Service | Route | Windows | Burn rates | Threshold |",
                "| --- | --- | --- | --- | --- | --- |",
                "| PAGE | api | /users | 1h/5m | 50.00/50.00 | 14.4 |",
                "| TICKET | api | /users | 6h/1h | 50.00/50.00 | 6 |",
                "",
                "## Services",
                "",
                "### api /users",
                "",
                "| Window | Requests | Errors | Error rate | Burn rate | p50 ms | p95 ms | p99 ms |",
                "| --- | --- | --- | --- | --- | --- | --- | --- |",
                "| 5m | 2 | 1 | 50.00% | 50.00 | 12 | 250 | 250 |",
                "| 1h | 2 | 1 | 50.00% | 50.00 | 12 | 250 | 250 |",
                "| 6h | 2 | 1 | 50.00% | 50.00 | 12 | 250 | 250 |",
                "",
                "### web /",
                "",
                "| Window | Requests | Errors | Error rate | Burn rate | p50 ms | p95 ms | p99 ms |",
                "| --- | --- | --- | --- | --- | --- | --- | --- |",
                "| 5m | 1 | 0 | 0.00% | 0.00 | 7 | 7 | 7 |",
                "| 1h | 1 | 0 | 0.00% | 0.00 | 7 | 7 | 7 |",
                "| 6h | 1 | 0 | 0.00% | 0.00 | 7 | 7 | 7 |",
                "",
            ]
        )
        self.assertEqual(render_markdown(report), expected)

    def test_json_is_stable_and_complete(self) -> None:
        first = render_json(analyze_jsonl(self.LINES))
        second = render_json(analyze_jsonl(list(self.LINES)))
        self.assertEqual(first, second)
        data = json.loads(first)
        self.assertEqual(list(data), sorted(data))
        self.assertEqual(data["malformed_reasons"], {"invalid_json": 1})
        self.assertEqual([g["service"] for g in data["groups"]], ["api", "web"])
        self.assertEqual(data["groups"][0]["windows"][0]["p95_ms"], 250.0)
        self.assertEqual(data["alerts"][0]["severity"], "page")


if __name__ == "__main__":
    unittest.main()
