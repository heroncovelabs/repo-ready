import json
import unittest

from repo_ready.slo_log_analyzer_l23_a03 import (
    AlertRule,
    AnalyzerConfig,
    LogAnalyzer,
    analyze_lines,
    evaluate_alert,
    render_json,
    render_markdown,
)
from repo_ready.slo_windows_l23_a03 import WindowAggregator, burn_rate, nearest_rank

T0 = 1_800_000_000  # 2027-01-15T08:00:00Z


def record(ts, service="api", route="/users", latency=10, status=200):
    return json.dumps(
        {"ts": ts, "service": service, "route": route, "latency_ms": latency, "status": status}
    )


def traffic(start, count, errors, step=1, **fields):
    """``count`` records one ``step`` apart; the first ``errors`` return 500."""
    return [
        record(start + i * step, status=500 if i < errors else 200, **fields)
        for i in range(count)
    ]


class TestNearestRank(unittest.TestCase):
    def test_exact_ranks(self) -> None:
        values = list(range(100, 0, -1))
        self.assertEqual(nearest_rank(values, 50), 50)
        self.assertEqual(nearest_rank(values, 95), 95)
        self.assertEqual(nearest_rank(values, 99), 99)
        self.assertEqual(nearest_rank(values, 100), 100)

    def test_small_sample_rounds_rank_up(self) -> None:
        values = [15, 20, 35, 40, 50]
        self.assertEqual(nearest_rank(values, 50), 35)
        self.assertEqual(nearest_rank(values, 95), 50)
        self.assertEqual(nearest_rank([7], 1), 7)

    def test_empty_and_invalid(self) -> None:
        self.assertIsNone(nearest_rank([], 50))
        with self.assertRaises(ValueError):
            nearest_rank([1], 0)
        with self.assertRaises(TypeError):
            nearest_rank([1], 99.5)


class TestBurnRate(unittest.TestCase):
    def test_exact_burn_rate(self) -> None:
        self.assertEqual(burn_rate(144, 10_000, 0.999), 14.4)
        self.assertEqual(burn_rate(1, 1000, 0.999), 1.0)
        self.assertEqual(burn_rate(6, 100, 0.99), 6.0)

    def test_zero_traffic(self) -> None:
        self.assertEqual(burn_rate(0, 0, 0.999), 0.0)

    def test_invalid_target(self) -> None:
        with self.assertRaises(ValueError):
            burn_rate(1, 10, 1.0)


class TestWindowAggregator(unittest.TestCase):
    def test_windows_are_half_open(self) -> None:
        agg = WindowAggregator(0.99)
        agg.add(T0 - 300, 1, True)  # exactly 5m old: outside 5m
        agg.add(T0 - 299, 2, False)
        agg.add(T0 - 3600, 3, False)  # exactly 1h old: outside 1h
        agg.add(T0, 4, False)
        stats = agg.snapshot(T0)
        self.assertEqual(stats["5m"].total, 2)
        self.assertEqual(stats["1h"].total, 3)
        self.assertEqual(stats["6h"].total, 4)
        self.assertEqual(stats["1h"].errors, 1)
        self.assertEqual(list(stats), ["5m", "1h", "6h"])

    def test_out_of_order_inserts_match_sorted(self) -> None:
        events = [(T0 + 5, 50, False), (T0 + 1, 10, True), (T0 + 3, 30, False)]
        shuffled, ordered = WindowAggregator(0.99), WindowAggregator(0.99)
        for event in events:
            shuffled.add(*event)
        for event in sorted(events):
            ordered.add(*event)
        self.assertEqual(shuffled.snapshot(T0 + 5), ordered.snapshot(T0 + 5))
        self.assertEqual(shuffled.snapshot(T0 + 5)["5m"].p50, 30)

    def test_zero_traffic_window(self) -> None:
        agg = WindowAggregator(0.999)
        agg.add(T0, 10, True)
        stats = agg.snapshot(T0 + 3600)
        self.assertEqual(stats["5m"].total, 0)
        self.assertEqual(stats["5m"].error_rate, 0.0)
        self.assertEqual(stats["5m"].burn_rate, 0.0)
        self.assertIsNone(stats["5m"].p99)
        self.assertEqual(stats["6h"].total, 1)
        self.assertEqual(WindowAggregator(0.999).snapshot(T0)["1h"].total, 0)

    def test_evict_drops_events_outside_largest_window(self) -> None:
        agg = WindowAggregator(0.999)
        agg.add(T0, 1, False)
        agg.add(T0 + 10, 1, False)
        agg.evict(T0 + 21600)
        self.assertEqual(len(agg), 1)


class TestIngestion(unittest.TestCase):
    def test_groups_per_service_and_route(self) -> None:
        lines = [
            record(T0, latency=10),
            record(T0 + 1, latency=30),
            record(T0 + 2, route="/orders", latency=20, status=503),
            record(T0 + 3, service="billing", latency=5),
        ]
        report = analyze_lines(lines)
        keys = [(g.service, g.route) for g in report.groups]
        self.assertEqual(keys, [("api", "/orders"), ("api", "/users"), ("billing", "/users")])
        users = report.groups[1].windows["5m"]
        self.assertEqual((users.total, users.errors, users.p50, users.p99), (2, 0, 10, 30))
        self.assertEqual(report.groups[0].windows["5m"].errors, 1)
        self.assertEqual(report.accepted, 4)

    def test_malformed_lines_are_counted_not_raised(self) -> None:
        lines = [
            "{not json",
            "[1, 2]",
            json.dumps({"ts": "yesterday", "service": "a", "route": "/", "latency_ms": 1, "status": 200}),
            json.dumps({"ts": T0, "service": "", "route": "/", "latency_ms": 1, "status": 200}),
            json.dumps({"ts": T0, "service": "a", "latency_ms": 1, "status": 200}),
            record(T0, latency=-1),
            record(T0, latency=True),
            record(T0, status="500"),
            record(T0, status=700),
            "",
            "   ",
            record(T0),
        ]
        report = analyze_lines(lines)
        self.assertEqual(report.lines, 10)
        self.assertEqual(report.accepted, 1)
        self.assertEqual(report.malformed_total, 9)
        self.assertEqual(
            report.malformed,
            {
                "invalid_json": 1,
                "not_an_object": 1,
                "invalid_timestamp": 1,
                "invalid_service": 1,
                "invalid_route": 1,
                "invalid_latency": 2,
                "invalid_status": 2,
            },
        )

    def test_iso_timestamps(self) -> None:
        lines = [
            record("2027-01-15T08:00:00Z"),
            record("2027-01-15T09:00:00+01:00"),
            record("2027-01-15T08:00:00"),
        ]
        report = analyze_lines(lines)
        self.assertEqual(report.as_of, float(T0))
        self.assertEqual(report.groups[0].windows["5m"].total, 3)

    def test_streams_from_iterator(self) -> None:
        analyzer = LogAnalyzer()
        analyzer.ingest(iter(traffic(T0, 3, 0)))
        analyzer.ingest_line(record(T0 + 3))
        self.assertEqual(analyzer.report().accepted, 4)

    def test_empty_input(self) -> None:
        report = analyze_lines([])
        self.assertIsNone(report.as_of)
        self.assertEqual((report.groups, report.alerts), ((), ()))


class TestLateness(unittest.TestCase):
    def test_out_of_order_within_horizon_is_accepted(self) -> None:
        config = AnalyzerConfig(lateness_s=60)
        report = analyze_lines([record(T0 + 100), record(T0 + 40), record(T0 + 70)], config)
        self.assertEqual(report.accepted, 3)
        self.assertEqual(report.late_dropped, 0)
        self.assertEqual(report.as_of, T0 + 100)

    def test_events_beyond_horizon_are_dropped(self) -> None:
        config = AnalyzerConfig(lateness_s=60)
        report = analyze_lines([record(T0 + 100), record(T0 + 39, status=500)], config)
        self.assertEqual(report.accepted, 1)
        self.assertEqual(report.late_dropped, 1)
        self.assertEqual(report.groups[0].windows["6h"].errors, 0)

    def test_zero_lateness_rejects_any_regression(self) -> None:
        config = AnalyzerConfig(lateness_s=0)
        report = analyze_lines([record(T0 + 1), record(T0 + 1), record(T0)], config)
        self.assertEqual((report.accepted, report.late_dropped), (2, 1))

    def test_invalid_config(self) -> None:
        with self.assertRaises(ValueError):
            AnalyzerConfig(lateness_s=-1)
        with self.assertRaises(ValueError):
            AnalyzerConfig(slo_target=0)
        with self.assertRaises(ValueError):
            AnalyzerConfig(rules=(AlertRule("page", "3d", "5m", 1.0),))


class TestAlerts(unittest.TestCase):
    def config(self):
        return AnalyzerConfig(slo_target=0.99, lateness_s=0)

    def test_page_fires_at_threshold(self) -> None:
        # 0.99 SLO: 14.4x burn means a 14.4% error rate; 18 of 125 is exactly that.
        report = analyze_lines(traffic(T0, 125, 18), self.config())
        self.assertEqual(len(report.alerts), 1)
        alert = report.alerts[0]
        self.assertEqual(alert.severity, "page")
        self.assertEqual((alert.long_burn_rate, alert.short_burn_rate), (14.4, 14.4))

    def test_just_below_page_threshold_tickets(self) -> None:
        report = analyze_lines(traffic(T0, 125, 17), self.config())
        self.assertEqual([a.severity for a in report.alerts], ["ticket"])

    def test_ticket_fires_at_threshold(self) -> None:
        report = analyze_lines(traffic(T0, 100, 6), self.config())
        self.assertEqual([a.severity for a in report.alerts], ["ticket"])
        report = analyze_lines(traffic(T0, 100, 5), self.config())
        self.assertEqual(report.alerts, ())

    def test_page_requires_short_window_to_burn(self) -> None:
        # An error burst 30 minutes ago, healthy traffic in the last 5 minutes.
        lines = traffic(T0, 50, 50) + traffic(T0 + 1800, 50, 0)
        report = analyze_lines(lines, self.config())
        windows = report.groups[0].windows
        self.assertEqual(windows["1h"].burn_rate, 50.0)
        self.assertEqual(windows["5m"].burn_rate, 0.0)
        self.assertEqual([a.severity for a in report.alerts], ["ticket"])

    def test_quiet_group_has_zero_traffic_and_no_alert(self) -> None:
        lines = traffic(T0, 10, 10, service="old") + [record(T0 + 7200, service="new")]
        report = analyze_lines(lines, self.config())
        old = next(g for g in report.groups if g.service == "old")
        self.assertEqual(old.windows["5m"].total, 0)
        self.assertEqual(old.windows["1h"].burn_rate, 0.0)
        self.assertEqual(old.windows["6h"].total, 10)
        self.assertEqual(report.alerts, ())

    def test_evaluate_alert_custom_rules(self) -> None:
        agg = WindowAggregator(0.9)
        agg.add(T0, 1, True)
        agg.add(T0 + 1, 1, False)
        windows = agg.snapshot(T0 + 1)
        rules = (AlertRule("ticket", "6h", "5m", 6.0), AlertRule("page", "1h", "5m", 5.0))
        alert = evaluate_alert("svc", "/", windows, rules)
        self.assertEqual((alert.severity, alert.long_burn_rate), ("page", 5.0))
        self.assertIsNone(evaluate_alert("svc", "/", windows, rules[:1]))

    def test_alerts_sorted_by_severity_then_group(self) -> None:
        lines = []
        for service, errors in (("b", 18), ("a", 6), ("c", 20)):
            lines += traffic(T0, 100, errors, step=0, service=service)
        report = analyze_lines(lines, self.config())
        self.assertEqual(
            [(a.severity, a.service) for a in report.alerts],
            [("page", "b"), ("page", "c"), ("ticket", "a")],
        )


class TestDigest(unittest.TestCase):
    LINES = [
        record(T0, latency=12),
        record(T0 + 1, latency=40, status=502),
        record(T0 + 2, route="/orders", latency=7),
        "oops",
    ]

    def test_json_is_deterministic_and_complete(self) -> None:
        first = render_json(analyze_lines(self.LINES, AnalyzerConfig(slo_target=0.9)))
        second = render_json(analyze_lines(self.LINES, AnalyzerConfig(slo_target=0.9)))
        self.assertEqual(first, second)
        data = json.loads(first)
        self.assertEqual(data["malformed"], {"invalid_json": 1})
        self.assertEqual(data["malformed_total"], 1)
        self.assertEqual(data["as_of"], T0 + 2)
        self.assertEqual(data["alerts"], [])
        users = data["groups"][1]
        self.assertEqual(users["route"], "/users")
        self.assertEqual(users["windows"]["5m"]["burn_rate"], 5.0)
        self.assertEqual(users["windows"]["5m"]["p95"], 40)

    def test_markdown_golden(self) -> None:
        config = AnalyzerConfig(
            slo_target=0.9, rules=(AlertRule("page", "1h", "5m", 4.0),)
        )
        report = analyze_lines(self.LINES, config)
        expected = "\n".join(
            [
                "# SLO Incident Digest",
                "",
                "- As of: 2027-01-15T08:00:02Z",
                "- SLO target: 90%",
                "- Lines: 4 (accepted 3, malformed 1, late dropped 0)",
                "- Malformed reasons: invalid_json=1",
                "",
                "## Alerts",
                "",
                "| Severity | Service | Route | Windows | Burn rates | Threshold |",
                "| --- | --- | --- | --- | --- | --- |",
                "| PAGE | api | /users | 1h/5m | 5.00/5.00 | 4 |",
                "",
                "## Service metrics",
                "",
                "| Service | Route | Window | Requests | Errors | Burn rate | p50 | p95 | p99 |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
                "| api | /orders | 5m | 1 | 0 | 0.00 | 7 | 7 | 7 |",
                "| api | /orders | 1h | 1 | 0 | 0.00 | 7 | 7 | 7 |",
                "| api | /orders | 6h | 1 | 0 | 0.00 | 7 | 7 | 7 |",
                "| api | /users | 5m | 2 | 1 | 5.00 | 12 | 40 | 40 |",
                "| api | /users | 1h | 2 | 1 | 5.00 | 12 | 40 | 40 |",
                "| api | /users | 6h | 2 | 1 | 5.00 | 12 | 40 | 40 |",
            ]
        )
        self.assertEqual(render_markdown(report), expected + "\n")
        self.assertEqual(render_markdown(analyze_lines(self.LINES, config)), expected + "\n")

    def test_markdown_without_records(self) -> None:
        text = render_markdown(analyze_lines(["oops"]))
        self.assertIn("- As of: n/a", text)
        self.assertIn("No alerts firing.", text)
        self.assertIn("No records accepted.", text)


if __name__ == "__main__":
    unittest.main()
