import json
import unittest

from repo_ready.slo_log_analyzer_l23_a03 import (
    AlertRule,
    LogAnalyzer,
    MalformedRecord,
    analyze_lines,
    evaluate_alert,
    parse_record,
    render_json,
    render_markdown,
)
from repo_ready.slo_windows_l23_a03 import (
    Event,
    SlidingWindowSet,
    burn_rate,
    nearest_rank,
)

BASE_TS = 1_767_225_600  # 2026-01-01T00:00:00Z


def line(offset: float, status: int = 200, latency: float = 10.0, service: str = "api", route: str = "/users") -> str:
    return json.dumps(
        {"ts": BASE_TS + offset, "service": service, "route": route, "latency_ms": latency, "status": status}
    )


def window(report, service: str, route: str, name: str):
    for route_report in report.routes:
        if (route_report.service, route_report.route) == (service, route):
            return next(stats for stats in route_report.windows if stats.window == name)
    raise AssertionError(f"no route {service} {route}")


class TestNearestRank(unittest.TestCase):
    def test_exact_ranks(self) -> None:
        values = list(range(1, 101))
        self.assertEqual(nearest_rank(values, 50), 50)
        self.assertEqual(nearest_rank(values, 95), 95)
        self.assertEqual(nearest_rank(values, 99), 99)
        self.assertEqual(nearest_rank(values, 100), 100)

    def test_small_samples_round_rank_up(self) -> None:
        self.assertEqual(nearest_rank([10, 20, 30, 40], 50), 20)
        self.assertEqual(nearest_rank([10, 20, 30, 40], 95), 40)
        self.assertEqual(nearest_rank([7], 99), 7)
        self.assertEqual(nearest_rank(list(range(1, 21)), 95), 19)

    def test_empty_and_invalid(self) -> None:
        self.assertIsNone(nearest_rank([], 50))
        with self.assertRaises(ValueError):
            nearest_rank([1], 0)
        with self.assertRaises(ValueError):
            nearest_rank([1], 101)


class TestBurnRate(unittest.TestCase):
    def test_burn_rate_relative_to_budget(self) -> None:
        self.assertAlmostEqual(burn_rate(1, 1000, 0.999), 1.0)
        self.assertAlmostEqual(burn_rate(144, 10_000, 0.99), 1.44)
        self.assertEqual(burn_rate(0, 50, 0.999), 0.0)

    def test_zero_traffic_has_no_division_error(self) -> None:
        self.assertEqual(burn_rate(0, 0, 0.999), 0.0)


class TestSlidingWindowSet(unittest.TestCase):
    def test_windows_are_half_open_and_trailing(self) -> None:
        series = SlidingWindowSet(slo_target=0.99)
        for ts in (0, 3600 - 300, 3600 - 299, 3600):
            series.add(Event(timestamp=ts, latency_ms=float(ts), is_error=False))
        stats = {s.window: s for s in series.stats(now=3600)}
        self.assertEqual(stats["5m"].total, 2)  # 3600-300 lies on the excluded edge
        self.assertEqual(stats["1h"].total, 3)  # ts 0 lies on the excluded edge
        self.assertEqual(stats["6h"].total, 4)

    def test_percentiles_per_window(self) -> None:
        series = SlidingWindowSet()
        for latency in range(1, 101):
            series.add(Event(timestamp=1000, latency_ms=float(latency), is_error=False))
        five_min = series.stats(now=1000)[0]
        self.assertEqual((five_min.p50_ms, five_min.p95_ms, five_min.p99_ms), (50.0, 95.0, 99.0))

    def test_empty_window_reports_zero_and_none(self) -> None:
        series = SlidingWindowSet()
        series.add(Event(timestamp=0, latency_ms=5.0, is_error=True))
        five_min = series.stats(now=1000)[0]
        self.assertEqual((five_min.total, five_min.errors), (0, 0))
        self.assertEqual((five_min.error_rate, five_min.burn_rate), (0.0, 0.0))
        self.assertIsNone(five_min.p99_ms)

    def test_evict_drops_events_beyond_retention(self) -> None:
        series = SlidingWindowSet()
        series.add(Event(timestamp=0, latency_ms=1.0, is_error=False))
        series.add(Event(timestamp=21_601, latency_ms=1.0, is_error=False))
        series.evict(now=21_601)
        self.assertEqual(len(series), 1)

    def test_invalid_slo_target(self) -> None:
        for target in (0.0, 1.0, 1.5):
            with self.assertRaises(ValueError):
                SlidingWindowSet(slo_target=target)


class TestParseRecord(unittest.TestCase):
    def test_parses_iso_and_epoch_timestamps(self) -> None:
        iso = json.dumps(
            {"ts": "2026-01-01T00:00:00Z", "service": "api", "route": "/a", "latency_ms": 3, "status": 503}
        )
        service, route, event = parse_record(iso)
        self.assertEqual((service, route), ("api", "/a"))
        self.assertEqual(event, Event(timestamp=BASE_TS, latency_ms=3.0, is_error=True))
        self.assertFalse(parse_record(line(0, status=404))[2].is_error)

    def test_reason_codes(self) -> None:
        cases = {
            "{not json": "invalid_json",
            "[1, 2]": "not_an_object",
            '{"service": "a"}': "missing_ts",
            '{"ts": "yesterday", "service": "a", "route": "/", "latency_ms": 1, "status": 200}': "invalid_ts",
            '{"ts": true, "service": "a", "route": "/", "latency_ms": 1, "status": 200}': "invalid_ts",
            '{"ts": 1, "service": "", "route": "/", "latency_ms": 1, "status": 200}': "invalid_service",
            '{"ts": 1, "service": "a", "latency_ms": 1, "status": 200}': "invalid_route",
            '{"ts": 1, "service": "a", "route": "/", "latency_ms": -1, "status": 200}': "invalid_latency_ms",
            '{"ts": 1, "service": "a", "route": "/", "latency_ms": NaN, "status": 200}': "invalid_latency_ms",
            '{"ts": 1, "service": "a", "route": "/", "latency_ms": 1, "status": "500"}': "invalid_status",
            '{"ts": 1, "service": "a", "route": "/", "latency_ms": 1, "status": 700}': "invalid_status",
        }
        for text, reason in cases.items():
            with self.subTest(text=text):
                with self.assertRaises(MalformedRecord) as ctx:
                    parse_record(text)
                self.assertEqual(ctx.exception.reason, reason)


class TestIngestion(unittest.TestCase):
    def test_groups_per_service_and_route(self) -> None:
        report = analyze_lines(
            [
                line(0, route="/a"),
                line(1, route="/b", status=500),
                line(2, service="web", route="/a"),
                line(3, route="/a"),
            ]
        )
        keys = [(r.service, r.route) for r in report.routes]
        self.assertEqual(keys, [("api", "/a"), ("api", "/b"), ("web", "/a")])
        self.assertEqual(window(report, "api", "/a", "5m").total, 2)
        self.assertEqual(window(report, "api", "/b", "5m").errors, 1)
        self.assertEqual(report.records_accepted, 4)

    def test_malformed_lines_are_counted_not_fatal(self) -> None:
        report = analyze_lines(
            [line(0), "garbage", "", "   ", '"string"', '{"ts": 1}', line(1), "\x00\xff"]
        )
        self.assertEqual(report.lines_read, 6)
        self.assertEqual(report.records_accepted, 2)
        self.assertEqual(
            report.malformed, {"invalid_json": 2, "not_an_object": 1, "invalid_service": 1}
        )
        self.assertEqual(report.malformed_total, 4)

    def test_out_of_order_within_lateness_is_accepted(self) -> None:
        in_order = analyze_lines([line(0, latency=1), line(30, latency=2), line(60, latency=3)])
        shuffled = analyze_lines(
            [line(60, latency=3), line(0, latency=1), line(30, latency=2)], lateness_s=60
        )
        self.assertEqual(shuffled.late_dropped, 0)
        self.assertEqual(render_json(shuffled), render_json(in_order))

    def test_events_beyond_lateness_are_dropped(self) -> None:
        report = analyze_lines([line(100), line(39, status=500), line(40, status=500)], lateness_s=60)
        self.assertEqual(report.late_dropped, 1)
        self.assertEqual(report.records_accepted, 2)
        self.assertEqual(window(report, "api", "/users", "5m").errors, 1)

    def test_zero_lateness_drops_any_reordering(self) -> None:
        report = analyze_lines([line(10), line(10), line(9)], lateness_s=0)
        self.assertEqual((report.records_accepted, report.late_dropped), (2, 1))

    def test_quiet_route_reports_zero_traffic_windows(self) -> None:
        report = analyze_lines([line(0, route="/quiet", status=500), line(4000, route="/busy")])
        quiet_5m = window(report, "api", "/quiet", "5m")
        self.assertEqual((quiet_5m.total, quiet_5m.burn_rate), (0, 0.0))
        self.assertIsNone(quiet_5m.p50_ms)
        self.assertEqual(window(report, "api", "/quiet", "6h").errors, 1)

    def test_empty_stream(self) -> None:
        report = analyze_lines([])
        self.assertIsNone(report.as_of)
        self.assertEqual(report.routes, ())
        self.assertIn("No alerts firing.", render_markdown(report))
        self.assertEqual(json.loads(render_json(report))["as_of"], None)

    def test_invalid_configuration(self) -> None:
        with self.assertRaises(ValueError):
            LogAnalyzer(lateness_s=-1)
        with self.assertRaises(ValueError):
            LogAnalyzer(rules=[AlertRule("page", "3d", "5m", 14.4)])


def traffic(error_ratio_by_minute: dict[int, float], requests_per_minute: int = 100) -> list[str]:
    """One minute of evenly spaced traffic per key, ending at minute ``max(key)``."""
    lines = []
    for minute in sorted(error_ratio_by_minute):
        errors = round(error_ratio_by_minute[minute] * requests_per_minute)
        for i in range(requests_per_minute):
            offset = minute * 60 + i * 60 / requests_per_minute
            lines.append(line(offset, status=500 if i < errors else 200))
    return lines


class TestAlerts(unittest.TestCase):
    def test_page_when_1h_and_5m_burn_fast(self) -> None:
        # 2% errors against a 99.9% target burns at 20x in every window.
        report = analyze_lines(traffic({m: 0.02 for m in range(60)}))
        (alert,) = report.alerts
        self.assertEqual((alert.severity, alert.long_window, alert.short_window), ("page", "1h", "5m"))
        self.assertAlmostEqual(alert.long_burn_rate, 20.0)

    def test_ticket_when_burn_is_moderate(self) -> None:
        # 1% errors burns at 10x: above the ticket threshold, below the page one.
        report = analyze_lines(traffic({m: 0.01 for m in range(60)}))
        (alert,) = report.alerts
        self.assertEqual((alert.severity, alert.long_window, alert.short_window), ("ticket", "6h", "1h"))

    def test_no_page_when_short_window_has_recovered(self) -> None:
        # The 1h window still burns at ~18x, but the last five minutes are clean.
        minutes = {m: 0.02 for m in range(55)}
        minutes.update({m: 0.0 for m in range(55, 60)})
        report = analyze_lines(traffic(minutes))
        self.assertEqual(window(report, "api", "/users", "5m").burn_rate, 0.0)
        self.assertEqual([a.severity for a in report.alerts], ["ticket"])

    def test_short_spike_alone_does_not_alert(self) -> None:
        # One minute at 20% errors: the 5m window burns at 40x, the 1h at ~3.3x.
        minutes = {m: 0.0 for m in range(59)}
        minutes[59] = 0.2
        report = analyze_lines(traffic(minutes))
        self.assertAlmostEqual(window(report, "api", "/users", "5m").burn_rate, 40.0)
        self.assertLess(window(report, "api", "/users", "1h").burn_rate, 6.0)
        self.assertEqual(report.alerts, ())

    def test_threshold_is_inclusive(self) -> None:
        series = SlidingWindowSet(slo_target=0.99)
        # 6 errors in 100 requests at 99% target burns at exactly 6x.
        for i in range(100):
            series.add(Event(timestamp=1000, latency_ms=1.0, is_error=i < 6))
        stats = series.stats(now=1000)
        alert = evaluate_alert("api", "/x", stats)
        self.assertIsNotNone(alert)
        self.assertEqual(alert.severity, "ticket")
        below = evaluate_alert("api", "/x", stats, [AlertRule("ticket", "6h", "1h", 6.01)])
        self.assertIsNone(below)

    def test_zero_traffic_never_alerts(self) -> None:
        series = SlidingWindowSet()
        self.assertIsNone(evaluate_alert("api", "/x", series.stats(now=0)))


class TestDigest(unittest.TestCase):
    LINES = [
        line(0, latency=12.0),
        line(1, status=503, latency=250.0),
        line(2, route="/orders", latency=40.0),
        "oops",
    ]

    def test_json_digest_is_deterministic_and_complete(self) -> None:
        first = render_json(analyze_lines(self.LINES))
        second = render_json(analyze_lines(list(self.LINES)))
        self.assertEqual(first, second)
        data = json.loads(first)
        self.assertEqual(data["as_of"], "2026-01-01T00:00:02Z")
        self.assertEqual(data["malformed"], {"invalid_json": 1})
        self.assertEqual([r["route"] for r in data["routes"]], ["/orders", "/users"])
        users_5m = data["routes"][1]["windows"][0]
        self.assertEqual(users_5m["total"], 2)
        self.assertEqual(users_5m["burn_rate"], 500.0)
        self.assertEqual((users_5m["p50_ms"], users_5m["p99_ms"]), (12.0, 250.0))
        self.assertEqual(data["alerts"][0]["severity"], "page")

    def test_markdown_digest_snapshot(self) -> None:
        expected = "\n".join(
            [
                "# SLO Incident Digest",
                "",
                "- As of: 2026-01-01T00:00:02Z",
                "- SLO target: 99.900%",
                "- Lines read: 4",
                "- Records accepted: 3",
                "- Late records dropped: 0",
                "- Malformed records: 1",
                "",
                "## Alerts",
                "",
                "| Severity | Service | Route | Long burn | Short burn | Threshold |",
                "| --- | --- | --- | --- | --- | --- |",
                "| PAGE | api | /users | 1h: 500.00x | 5m: 500.00x | 14.4x |",
                "",
                "## Routes",
                "",
                "### api /orders",
                "",
                "| Window | Requests | Errors | Error rate | Burn rate | p50 ms | p95 ms | p99 ms |",
                "| --- | --- | --- | --- | --- | --- | --- | --- |",
                "| 5m | 1 | 0 | 0.00% | 0.00x | 40.0 | 40.0 | 40.0 |",
                "| 1h | 1 | 0 | 0.00% | 0.00x | 40.0 | 40.0 | 40.0 |",
                "| 6h | 1 | 0 | 0.00% | 0.00x | 40.0 | 40.0 | 40.0 |",
                "",
                "### api /users",
                "",
                "| Window | Requests | Errors | Error rate | Burn rate | p50 ms | p95 ms | p99 ms |",
                "| --- | --- | --- | --- | --- | --- | --- | --- |",
                "| 5m | 2 | 1 | 50.00% | 500.00x | 12.0 | 250.0 | 250.0 |",
                "| 1h | 2 | 1 | 50.00% | 500.00x | 12.0 | 250.0 | 250.0 |",
                "| 6h | 2 | 1 | 50.00% | 500.00x | 12.0 | 250.0 | 250.0 |",
                "",
                "## Malformed records",
                "",
                "| Reason | Count |",
                "| --- | --- |",
                "| invalid_json | 1 |",
                "",
            ]
        )
        self.assertEqual(render_markdown(analyze_lines(self.LINES)), expected)


if __name__ == "__main__":
    unittest.main()
