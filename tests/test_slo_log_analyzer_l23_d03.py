import json
import random
import unittest

from repo_ready.slo_log_analyzer_l23_d03 import (
    PAGE,
    TICKET,
    AlertRule,
    LogAnalyzer,
    MalformedRecord,
    parse_record,
    render_json,
    render_markdown,
)
from repo_ready.slo_windows_l23_d03 import (
    Event,
    SlidingWindowAggregator,
    burn_rate,
    nearest_rank,
)

T = 1_700_000_000.0


def record(ts, status=200, latency=10.0, service="api", route="/users") -> str:
    return json.dumps(
        {"ts": ts, "service": service, "route": route, "latency_ms": latency, "status": status}
    )


def requests(ts, total, errors, **kwargs) -> list[str]:
    return [record(ts, 500 if i < errors else 200, **kwargs) for i in range(total)]


def by_window(group):
    return {stats.window: stats for stats in group.windows}


class TestNearestRank(unittest.TestCase):
    def test_exact_percentiles(self) -> None:
        values = list(range(1, 101))
        self.assertEqual(nearest_rank(values, 50), 50)
        self.assertEqual(nearest_rank(values, 95), 95)
        self.assertEqual(nearest_rank(values, 99), 99)
        self.assertEqual(nearest_rank(values, 100), 100)

    def test_small_samples_round_rank_up(self) -> None:
        self.assertEqual(nearest_rank([7.0], 50), 7.0)
        self.assertEqual(nearest_rank([1, 2, 3, 4], 50), 2)
        self.assertEqual(nearest_rank([1, 2, 3, 4], 95), 4)

    def test_empty_and_invalid(self) -> None:
        self.assertIsNone(nearest_rank([], 99))
        with self.assertRaises(ValueError):
            nearest_rank([1], 0)
        with self.assertRaises(ValueError):
            nearest_rank([1], 101)


class TestBurnRate(unittest.TestCase):
    def test_exact_threshold_value(self) -> None:
        self.assertEqual(burn_rate(144, 10_000, 0.999), 14.4)
        self.assertEqual(burn_rate(6, 1_000, 0.999), 6.0)
        self.assertEqual(burn_rate(1, 1_000, 0.999), 1.0)

    def test_zero_traffic_has_zero_burn(self) -> None:
        self.assertEqual(burn_rate(0, 0, 0.999), 0.0)

    def test_invalid_target(self) -> None:
        for target in (0, 1, 1.5, -0.1):
            with self.assertRaises(ValueError):
                burn_rate(1, 10, target)


class TestSlidingWindowAggregator(unittest.TestCase):
    def test_window_bounds_are_half_open(self) -> None:
        agg = SlidingWindowAggregator(0.99)
        agg.add(Event(T - 300, 1.0, True))  # just outside 5m
        agg.add(Event(T - 299, 2.0, False))
        agg.add(Event(T, 3.0, False))
        agg.add(Event(T + 1, 4.0, True))  # after now
        stats = {s.window: s for s in agg.stats(T)}
        self.assertEqual((stats["5m"].count, stats["5m"].errors), (2, 0))
        self.assertEqual((stats["1h"].count, stats["1h"].errors), (3, 1))
        self.assertEqual(stats["5m"].p99_ms, 3.0)

    def test_arrival_order_does_not_matter(self) -> None:
        events = [Event(T - i * 7, float(i % 13), i % 5 == 0) for i in range(500)]
        ordered = SlidingWindowAggregator(0.999)
        shuffled = SlidingWindowAggregator(0.999)
        for event in events:
            ordered.add(event)
        random.Random(3).shuffle(events)
        for event in events:
            shuffled.add(event)
        self.assertEqual(ordered.stats(T), shuffled.stats(T))

    def test_empty_window_stats(self) -> None:
        stats = SlidingWindowAggregator(0.999).stats(T)
        self.assertEqual([s.window for s in stats], ["5m", "1h", "6h"])
        for item in stats:
            self.assertEqual((item.count, item.error_rate, item.burn_rate), (0, 0.0, 0.0))
            self.assertIsNone(item.p50_ms)

    def test_evict_through(self) -> None:
        agg = SlidingWindowAggregator(0.999)
        for offset in (0, 10, 20):
            agg.add(Event(T + offset, 1.0, False))
        agg.evict_through(T + 10)
        self.assertEqual(len(agg), 1)


class TestParsing(unittest.TestCase):
    def test_iso_timestamp(self) -> None:
        _, _, event = parse_record(record("2023-11-14T22:13:20Z"))
        self.assertEqual(event.timestamp, T)
        _, _, naive = parse_record(record("2023-11-14T22:13:20"))
        self.assertEqual(naive.timestamp, T)

    def test_error_classification(self) -> None:
        self.assertTrue(parse_record(record(T, status=503))[2].is_error)
        self.assertFalse(parse_record(record(T, status=404))[2].is_error)

    def test_reasons(self) -> None:
        cases = {
            "{not json": "invalid_json",
            "[1, 2]": "not_object",
            json.dumps({"ts": T}): "missing_field:service",
            record("yesterday"): "invalid_field:ts",
            record(True): "invalid_field:ts",
            record(T, service=""): "invalid_field:service",
            record(T, route=7): "invalid_field:route",
            record(T, latency=-1): "invalid_field:latency_ms",
            record(T, latency="fast"): "invalid_field:latency_ms",
            record(T, status=200.0): "invalid_field:status",
            record(T, status=700): "invalid_field:status",
        }
        for line, reason in cases.items():
            with self.subTest(line=line):
                with self.assertRaises(MalformedRecord) as ctx:
                    parse_record(line)
                self.assertEqual(ctx.exception.reason, reason)


class TestIngestion(unittest.TestCase):
    def test_malformed_lines_are_counted_not_fatal(self) -> None:
        analyzer = LogAnalyzer()
        analyzer.ingest(
            [
                record(T),
                "garbage\n",
                "\n",
                "   ",
                "null",
                '{"ts": NaN, "service": "a", "route": "/", "latency_ms": 1, "status": 200}',
                record(T + 1, route="/orders"),
            ]
        )
        self.assertEqual(analyzer.lines, 5)
        self.assertEqual(analyzer.accepted, 2)
        self.assertEqual(
            dict(analyzer.malformed),
            {"invalid_json": 1, "not_object": 1, "invalid_field:ts": 1},
        )
        digest = analyzer.digest()
        self.assertEqual(
            [(g.service, g.route) for g in digest.groups], [("api", "/orders"), ("api", "/users")]
        )

    def test_groups_by_service_and_route(self) -> None:
        analyzer = LogAnalyzer()
        analyzer.ingest(
            [
                record(T, latency=5, service="web", route="/"),
                record(T, latency=50, service="api", route="/"),
                record(T, latency=500, service="api", route="/users"),
            ]
        )
        digest = analyzer.digest()
        p50 = {(g.service, g.route): by_window(g)["5m"].p50_ms for g in digest.groups}
        self.assertEqual(p50, {("api", "/"): 50.0, ("api", "/users"): 500.0, ("web", "/"): 5.0})

    def test_out_of_order_within_lateness_is_accepted(self) -> None:
        analyzer = LogAnalyzer(lateness_s=120)
        analyzer.ingest([record(T, latency=1), record(T - 120, latency=2), record(T - 30, latency=3)])
        self.assertEqual((analyzer.accepted, analyzer.late_dropped), (3, 0))
        self.assertEqual(analyzer.watermark, T)
        self.assertEqual(by_window(analyzer.digest().groups[0])["5m"].count, 3)

    def test_events_beyond_lateness_are_dropped(self) -> None:
        analyzer = LogAnalyzer(lateness_s=120)
        accepted = [analyzer.ingest_line(line) for line in (record(T), record(T - 121))]
        self.assertEqual(accepted, [True, False])
        self.assertEqual((analyzer.accepted, analyzer.late_dropped), (1, 1))
        self.assertEqual(by_window(analyzer.digest().groups[0])["5m"].count, 1)

    def test_zero_lateness_drops_any_older_event(self) -> None:
        analyzer = LogAnalyzer(lateness_s=0)
        analyzer.ingest([record(T), record(T), record(T - 0.5)])
        self.assertEqual((analyzer.accepted, analyzer.late_dropped), (2, 1))

    def test_invalid_configuration(self) -> None:
        with self.assertRaises(ValueError):
            LogAnalyzer(lateness_s=-1)
        with self.assertRaises(ValueError):
            LogAnalyzer(slo_target=1.0)
        with self.assertRaises(ValueError):
            LogAnalyzer(rules=[AlertRule(PAGE, "2h", "5m", 14.4)])

    def test_old_events_are_evicted(self) -> None:
        analyzer = LogAnalyzer()
        analyzer.ingest([record(T - 21_600), record(T)])
        windows = by_window(analyzer.digest().groups[0])
        self.assertEqual(windows["6h"].count, 1)


class TestZeroTraffic(unittest.TestCase):
    def test_empty_analyzer_digest(self) -> None:
        digest = LogAnalyzer().digest()
        self.assertEqual(digest.groups, ())
        self.assertEqual(digest.status, "ok")
        self.assertIn("No traffic recorded.", render_markdown(digest))
        self.assertIsNone(json.loads(render_json(digest))["report_time"])

    def test_quiet_windows_report_zero_burn(self) -> None:
        analyzer = LogAnalyzer(slo_target=0.99)
        analyzer.ingest(requests(T, 100, 50))
        windows = by_window(analyzer.digest(now=T + 3600).groups[0])
        self.assertEqual(windows["5m"].count, 0)
        self.assertEqual(windows["1h"].count, 0)
        self.assertEqual(windows["1h"].burn_rate, 0.0)
        self.assertIsNone(windows["1h"].p95_ms)
        self.assertEqual(windows["6h"].count, 100)

    def test_digest_cannot_go_back_in_time(self) -> None:
        analyzer = LogAnalyzer()
        analyzer.ingest([record(T)])
        with self.assertRaises(ValueError):
            analyzer.digest(now=T - 1)


class TestAlerts(unittest.TestCase):
    def severities(self, lines, now=None):
        analyzer = LogAnalyzer(slo_target=0.99, lateness_s=86_400)
        analyzer.ingest(lines)
        return [alert.severity for alert in analyzer.digest(now).alerts]

    def test_page_fires_at_exact_threshold(self) -> None:
        self.assertEqual(self.severities(requests(T, 1000, 144)), [PAGE, TICKET])

    def test_just_below_page_threshold_is_ticket(self) -> None:
        self.assertEqual(self.severities(requests(T, 1000, 143)), [TICKET])

    def test_below_ticket_threshold_is_silent(self) -> None:
        self.assertEqual(self.severities(requests(T, 1000, 59)), [])
        self.assertEqual(self.severities(requests(T, 1000, 60)), [TICKET])

    def test_page_requires_short_window(self) -> None:
        # 1h burns at 25x, but the last 5 minutes are clean: the incident is over.
        lines = requests(T - 1800, 100, 50) + requests(T, 100, 0)
        self.assertEqual(self.severities(lines), [TICKET])

    def test_ticket_requires_long_and_short_window(self) -> None:
        # Errors only older than 1h: 6h burns at 7x but 1h is clean.
        lines = requests(T - 10_800, 100, 14) + requests(T, 100, 0)
        self.assertEqual(self.severities(lines), [])
        lines = requests(T - 10_800, 100, 7) + requests(T - 1800, 100, 7)
        self.assertEqual(self.severities(lines), [TICKET])

    def test_alert_details(self) -> None:
        analyzer = LogAnalyzer(slo_target=0.99)
        analyzer.ingest(requests(T, 100, 20, route="/pay") + requests(T, 100, 0))
        digest = analyzer.digest()
        self.assertEqual(digest.status, PAGE)
        page = digest.alerts[0]
        self.assertEqual((page.service, page.route), ("api", "/pay"))
        self.assertEqual((page.long_burn_rate, page.short_burn_rate), (20.0, 20.0))

    def test_custom_rules(self) -> None:
        rules = [AlertRule(TICKET, long_window="6h", short_window="5m", burn_threshold=1.0)]
        analyzer = LogAnalyzer(slo_target=0.99, rules=rules)
        analyzer.ingest(requests(T, 100, 1))
        self.assertEqual([a.severity for a in analyzer.digest().alerts], [TICKET])


class TestReports(unittest.TestCase):
    def lines(self) -> list[str]:
        lines = [record(T - i, 500 if i % 4 == 0 else 200, latency=float(i)) for i in range(40)]
        lines += [record(T - 2 * i, latency=float(i), service="web", route="/") for i in range(20)]
        return lines + ["oops"]

    def test_output_independent_of_arrival_order(self) -> None:
        outputs = set()
        for seed in range(5):
            lines = self.lines()
            random.Random(seed).shuffle(lines)
            analyzer = LogAnalyzer(slo_target=0.99, lateness_s=300)
            analyzer.ingest(lines)
            digest = analyzer.digest()
            outputs.add((render_json(digest), render_markdown(digest)))
        self.assertEqual(len(outputs), 1)

    def test_json_digest(self) -> None:
        analyzer = LogAnalyzer(slo_target=0.99, lateness_s=300)
        analyzer.ingest(self.lines())
        data = json.loads(render_json(analyzer.digest()))
        self.assertEqual(data["report_time"], "2023-11-14T22:13:20Z")
        self.assertEqual(data["status"], PAGE)
        self.assertEqual(data["malformed"], {"invalid_json": 1})
        self.assertEqual((data["lines"], data["accepted"]), (61, 60))
        api = data["groups"][0]
        self.assertEqual((api["service"], api["route"]), ("api", "/users"))
        self.assertEqual(
            api["windows"][0],
            {
                "window": "5m",
                "duration_s": 300.0,
                "count": 40,
                "errors": 10,
                "p50_ms": 19.0,
                "p95_ms": 37.0,
                "p99_ms": 39.0,
                "error_rate": 0.25,
                "burn_rate": 25.0,
            },
        )

    def test_markdown_digest(self) -> None:
        analyzer = LogAnalyzer(slo_target=0.99, lateness_s=300)
        analyzer.ingest(self.lines())
        expected = """\
# SLO incident digest

- Status: **PAGE**
- Report time: 2023-11-14T22:13:20Z
- SLO target: 99.0000%
- Lateness horizon: 300s
- Lines: 61 (accepted 60, late 0, malformed 1)

## Alerts

| Severity | Service | Route | Windows | Long burn | Short burn | Threshold |
| --- | --- | --- | --- | --- | --- | --- |
| page | api | /users | 1h/5m | 25.00 | 25.00 | 14.40 |
| ticket | api | /users | 6h/1h | 25.00 | 25.00 | 6.00 |

## Malformed records

| Reason | Count |
| --- | --- |
| invalid_json | 1 |

## Windows

| Service | Route | Window | Requests | Errors | p50 ms | p95 ms | p99 ms | Burn rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| api | /users | 5m | 40 | 10 | 19.00 | 37.00 | 39.00 | 25.00 |
| api | /users | 1h | 40 | 10 | 19.00 | 37.00 | 39.00 | 25.00 |
| api | /users | 6h | 40 | 10 | 19.00 | 37.00 | 39.00 | 25.00 |
| web | / | 5m | 20 | 0 | 9.00 | 18.00 | 19.00 | 0.00 |
| web | / | 1h | 20 | 0 | 9.00 | 18.00 | 19.00 | 0.00 |
| web | / | 6h | 20 | 0 | 9.00 | 18.00 | 19.00 | 0.00 |
"""
        self.assertEqual(render_markdown(analyzer.digest()), expected)


if __name__ == "__main__":
    unittest.main()
