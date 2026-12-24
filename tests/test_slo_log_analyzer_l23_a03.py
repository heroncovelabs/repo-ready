import json
import tempfile
import unittest
from pathlib import Path

from repo_ready.slo_log_analyzer_l23_a03 import (
    INVALID_FIELD,
    INVALID_JSON,
    MISSING_FIELD,
    NOT_AN_OBJECT,
    PAGE,
    TICKET,
    AlertRule,
    MalformedRecord,
    SloLogAnalyzer,
    parse_record,
)
from repo_ready.slo_windows_l23_a03 import (
    Sample,
    SlidingWindowAggregator,
    burn_rate,
    nearest_rank,
)

T0 = 1_767_225_600  # 2026-01-01T00:00:00Z


def record(
    offset: float,
    status: int = 200,
    latency: float = 10.0,
    service: str = "api",
    route: str = "/items",
) -> str:
    return json.dumps(
        {
            "timestamp": T0 + offset,
            "service": service,
            "route": route,
            "latency_ms": latency,
            "status": status,
        }
    )


def burst(offset: float, total: int, errors: int, **kwargs: object) -> list[str]:
    return [record(offset, status=500 if i < errors else 200, **kwargs) for i in range(total)]


class TestNearestRank(unittest.TestCase):
    def test_exact_ranks(self) -> None:
        values = [float(v) for v in range(1, 101)]
        self.assertEqual(nearest_rank(values, 50), 50.0)
        self.assertEqual(nearest_rank(values, 95), 95.0)
        self.assertEqual(nearest_rank(values, 99), 99.0)
        self.assertEqual(nearest_rank(values, 100), 100.0)

    def test_rank_rounds_up_without_float_error(self) -> None:
        values = list(range(1, 21))
        self.assertEqual(nearest_rank(values, 95), 19)
        self.assertEqual(nearest_rank(values, 50), 10)
        self.assertEqual(nearest_rank(list(range(1, 101)), 29), 29)
        self.assertEqual(nearest_rank([7.0], 99), 7.0)

    def test_empty_and_invalid(self) -> None:
        self.assertIsNone(nearest_rank([], 99))
        with self.assertRaises(ValueError):
            nearest_rank([1.0], 0)
        with self.assertRaises(ValueError):
            nearest_rank([1.0], 101)


class TestBurnRate(unittest.TestCase):
    def test_burn_rate_is_exact(self) -> None:
        self.assertEqual(burn_rate(144, 10_000, 0.999), 14.4)
        self.assertEqual(burn_rate(18, 125, 0.99), 14.4)
        self.assertEqual(burn_rate(1, 1000, 0.999), 1.0)

    def test_zero_traffic_has_zero_burn(self) -> None:
        self.assertEqual(burn_rate(0, 0, 0.999), 0.0)

    def test_invalid_target(self) -> None:
        for target in (0, 1, 1.5, -0.1):
            with self.assertRaises(ValueError):
                burn_rate(1, 10, target)


class TestSlidingWindowAggregator(unittest.TestCase):
    def test_window_bounds_are_half_open(self) -> None:
        agg = SlidingWindowAggregator(0.99)
        agg.add(Sample(timestamp=0.0, latency_ms=5.0, is_error=True))
        agg.add(Sample(timestamp=300.0, latency_ms=7.0, is_error=False))
        stats = agg.snapshot(now=300.0)
        self.assertEqual(list(stats), ["5m", "1h", "6h"])
        self.assertEqual((stats["5m"].total, stats["5m"].errors), (1, 0))
        self.assertEqual((stats["1h"].total, stats["1h"].errors), (2, 1))
        self.assertEqual(stats["1h"].error_rate, 0.5)
        self.assertEqual(stats["1h"].burn_rate, 50.0)

    def test_percentiles_per_window(self) -> None:
        agg = SlidingWindowAggregator(0.999)
        for i, latency in enumerate(range(100, 0, -1)):
            agg.add(Sample(timestamp=float(i), latency_ms=float(latency), is_error=False))
        stats = agg.window_stats("1h", now=99.0)
        self.assertEqual((stats.p50_ms, stats.p95_ms, stats.p99_ms), (50.0, 95.0, 99.0))

    def test_out_of_order_insert_keeps_windows_correct(self) -> None:
        agg = SlidingWindowAggregator(0.999)
        agg.add(Sample(timestamp=1000.0, latency_ms=1.0, is_error=False))
        agg.add(Sample(timestamp=650.0, latency_ms=2.0, is_error=False))
        agg.add(Sample(timestamp=800.0, latency_ms=3.0, is_error=False))
        self.assertEqual(agg.latest, 1000.0)
        self.assertEqual(agg.window_stats("5m", now=1000.0).total, 2)
        self.assertEqual(agg.window_stats("1h", now=1000.0).total, 3)

    def test_old_samples_are_pruned(self) -> None:
        agg = SlidingWindowAggregator(0.999)
        agg.add(Sample(timestamp=0.0, latency_ms=1.0, is_error=False))
        agg.add(Sample(timestamp=21_600.0, latency_ms=1.0, is_error=False))
        self.assertEqual(len(agg), 1)

    def test_zero_traffic_window(self) -> None:
        stats = SlidingWindowAggregator(0.999).window_stats("6h", now=0.0)
        self.assertEqual((stats.total, stats.errors, stats.error_rate, stats.burn_rate), (0, 0, 0.0, 0.0))
        self.assertIsNone(stats.p50_ms)
        self.assertIsNone(stats.p99_ms)


class TestParseRecord(unittest.TestCase):
    def test_valid_record(self) -> None:
        parsed = parse_record(
            '{"timestamp": "2026-01-01T00:00:00Z", "service": "api", "route": "/x",'
            ' "latency_ms": 12, "status": 503}'
        )
        self.assertEqual((parsed.service, parsed.route), ("api", "/x"))
        self.assertEqual(parsed.sample, Sample(timestamp=float(T0), latency_ms=12.0, is_error=True))

    def test_naive_iso_timestamp_is_utc(self) -> None:
        line = record(0).replace(str(T0), '"2026-01-01T00:00:00"')
        self.assertEqual(parse_record(line).sample.timestamp, float(T0))

    def test_malformed_reasons(self) -> None:
        cases = {
            "{not json": INVALID_JSON,
            "[1, 2]": NOT_AN_OBJECT,
            '{"service": "api"}': MISSING_FIELD,
            record(0, status=99): INVALID_FIELD,
            record(0, latency=-1): INVALID_FIELD,
            record(0, service=""): INVALID_FIELD,
            record(0).replace('"status": 200', '"status": true'): INVALID_FIELD,
            record(0).replace('"latency_ms": 10.0', '"latency_ms": "fast"'): INVALID_FIELD,
            record(0).replace(str(T0), '"yesterday"'): INVALID_FIELD,
            record(0).replace('"latency_ms": 10.0', '"latency_ms": NaN'): INVALID_FIELD,
        }
        for line, reason in cases.items():
            with self.subTest(line=line):
                with self.assertRaises(MalformedRecord) as ctx:
                    parse_record(line)
                self.assertEqual(ctx.exception.reason, reason)


class TestIngestion(unittest.TestCase):
    def test_malformed_lines_are_counted_not_raised(self) -> None:
        analyzer = SloLogAnalyzer()
        analyzer.ingest(["{oops", record(0), "", "   ", "42", '{"route": "/x"}', record(1)])
        self.assertEqual(analyzer.lines_read, 5)
        self.assertEqual(analyzer.records_accepted, 2)
        self.assertEqual(dict(analyzer.malformed), {INVALID_JSON: 1, NOT_AN_OBJECT: 1, MISSING_FIELD: 1})
        self.assertEqual(analyzer.digest().malformed_total, 3)

    def test_groups_per_service_and_route(self) -> None:
        analyzer = SloLogAnalyzer()
        analyzer.ingest(
            [
                record(0, route="/b"),
                record(1, route="/a"),
                record(2, route="/a", status=500),
                record(3, service="auth", route="/a"),
            ]
        )
        groups = {(g.service, g.route): g.windows[0] for g in analyzer.digest().groups}
        self.assertEqual(list(groups), [("api", "/a"), ("api", "/b"), ("auth", "/a")])
        self.assertEqual((groups[("api", "/a")].total, groups[("api", "/a")].errors), (2, 1))
        self.assertEqual(groups[("api", "/b")].total, 1)

    def test_streams_from_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "service.jsonl"
            path.write_text("\n".join([record(0), "garbage", record(5)]) + "\n", encoding="utf-8")
            analyzer = SloLogAnalyzer()
            with path.open(encoding="utf-8") as handle:
                analyzer.ingest(handle)
        self.assertEqual(analyzer.records_accepted, 2)
        self.assertEqual(analyzer.malformed[INVALID_JSON], 1)


class TestOutOfOrder(unittest.TestCase):
    def test_late_events_within_horizon_are_accepted(self) -> None:
        analyzer = SloLogAnalyzer(lateness_s=60)
        self.assertTrue(analyzer.ingest_line(record(100, latency=1)))
        self.assertTrue(analyzer.ingest_line(record(50, latency=3)))
        self.assertTrue(analyzer.ingest_line(record(40, latency=2)))
        self.assertFalse(analyzer.ingest_line(record(39.5)))
        self.assertEqual(analyzer.watermark, T0 + 100)
        self.assertEqual(analyzer.late_dropped, 1)
        stats = analyzer.digest().groups[0].windows[0]
        self.assertEqual(stats.total, 3)
        self.assertEqual(stats.p50_ms, 2.0)

    def test_lateness_horizon_is_configurable(self) -> None:
        strict = SloLogAnalyzer(lateness_s=0)
        strict.ingest([record(10), record(10), record(9)])
        self.assertEqual((strict.records_accepted, strict.late_dropped), (2, 1))

        lenient = SloLogAnalyzer(lateness_s=3600)
        lenient.ingest([record(3600), record(0)])
        self.assertEqual((lenient.records_accepted, lenient.late_dropped), (2, 0))

    def test_negative_lateness_rejected(self) -> None:
        with self.assertRaises(ValueError):
            SloLogAnalyzer(lateness_s=-1)

    def test_shuffled_input_gives_identical_digest(self) -> None:
        lines = [record(i * 10, status=500 if i % 7 == 0 else 200, latency=i) for i in range(30)]
        ordered = SloLogAnalyzer(lateness_s=600)
        ordered.ingest(lines)
        shuffled = SloLogAnalyzer(lateness_s=600)
        shuffled.ingest(lines[::-1])
        self.assertEqual(ordered.digest().to_json(), shuffled.digest().to_json())
        self.assertEqual(ordered.digest().to_markdown(), shuffled.digest().to_markdown())


class TestAlerts(unittest.TestCase):
    def test_page_fires_exactly_at_threshold(self) -> None:
        analyzer = SloLogAnalyzer(slo_target=0.99)
        analyzer.ingest(burst(0, total=125, errors=18))
        alerts = analyzer.evaluate()
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0].severity, PAGE)
        self.assertEqual((alerts[0].long_burn_rate, alerts[0].short_burn_rate), (14.4, 14.4))

    def test_just_below_page_threshold_opens_ticket(self) -> None:
        analyzer = SloLogAnalyzer(slo_target=0.99)
        analyzer.ingest(burst(0, total=125, errors=17))
        alerts = analyzer.evaluate()
        self.assertEqual([alert.severity for alert in alerts], [TICKET])
        self.assertEqual(alerts[0].long_burn_rate, 13.6)

    def test_page_requires_short_window_to_still_burn(self) -> None:
        analyzer = SloLogAnalyzer(slo_target=0.99)
        analyzer.ingest(burst(0, total=100, errors=20) + [record(1800)])
        alerts = analyzer.evaluate()
        self.assertEqual([alert.severity for alert in alerts], [TICKET])
        self.assertEqual(alerts[0].short_window, "1h")

    def test_ticket_threshold_boundary(self) -> None:
        firing = SloLogAnalyzer(slo_target=0.99)
        firing.ingest(burst(0, total=100, errors=6))
        self.assertEqual([a.severity for a in firing.evaluate()], [TICKET])

        quiet = SloLogAnalyzer(slo_target=0.99)
        quiet.ingest(burst(0, total=100, errors=5))
        self.assertEqual(quiet.evaluate(), [])

    def test_slow_burn_outside_short_window_does_not_ticket(self) -> None:
        analyzer = SloLogAnalyzer(slo_target=0.99)
        analyzer.ingest(burst(0, total=100, errors=50) + burst(7200, total=100, errors=0))
        self.assertEqual(analyzer.evaluate(), [])

    def test_alerts_are_per_group(self) -> None:
        analyzer = SloLogAnalyzer(slo_target=0.99)
        analyzer.ingest(
            burst(0, total=10, errors=10, route="/bad") + burst(0, total=10, errors=0, route="/good")
        )
        self.assertEqual([(a.route, a.severity) for a in analyzer.evaluate()], [("/bad", PAGE)])

    def test_custom_rules_and_validation(self) -> None:
        analyzer = SloLogAnalyzer(slo_target=0.99, rules=[AlertRule(TICKET, "6h", "5m", 1.0)])
        analyzer.ingest(burst(0, total=100, errors=1))
        self.assertEqual([a.severity for a in analyzer.evaluate()], [TICKET])
        with self.assertRaises(ValueError):
            SloLogAnalyzer(rules=[AlertRule(PAGE, "1d", "5m", 1.0)])
        with self.assertRaises(ValueError):
            SloLogAnalyzer(slo_target=1.0)


class TestZeroTraffic(unittest.TestCase):
    def test_empty_digest(self) -> None:
        digest = SloLogAnalyzer().digest()
        self.assertEqual(digest.groups, ())
        self.assertEqual(digest.alerts, ())
        payload = json.loads(digest.to_json())
        self.assertIsNone(payload["evaluated_at"])
        self.assertIn("No traffic recorded.", digest.to_markdown())
        self.assertIn("No alerts firing.", digest.to_markdown())

    def test_idle_group_reports_empty_recent_windows(self) -> None:
        analyzer = SloLogAnalyzer(slo_target=0.99)
        analyzer.ingest(burst(0, total=4, errors=4, route="/idle") + [record(7200, route="/busy")])
        groups = {g.route: {w.window: w for w in g.windows} for g in analyzer.digest().groups}
        idle = groups["/idle"]
        for window in ("5m", "1h"):
            self.assertEqual((idle[window].total, idle[window].burn_rate), (0, 0.0))
            self.assertIsNone(idle[window].p95_ms)
        self.assertEqual(idle["6h"].burn_rate, 100.0)
        self.assertEqual(analyzer.evaluate(), [])


class TestDigestOutput(unittest.TestCase):
    def build(self) -> SloLogAnalyzer:
        analyzer = SloLogAnalyzer(slo_target=0.99, lateness_s=120)
        analyzer.ingest(
            [
                record(0, status=500, latency=250, route="/pay"),
                record(10, latency=20, route="/pay"),
                "not json",
                record(20, latency=30, service="auth", route="/login"),
                record(-200),
            ]
        )
        return analyzer

    def test_markdown_is_exact(self) -> None:
        expected = """\
# SLO incident digest

- Evaluated at: 2026-01-01T00:00:20Z
- SLO target: 99.0000%
- Lateness horizon: 120s
- Lines read: 5
- Records accepted: 3
- Late records dropped: 1
- Malformed records: 1 (invalid_json: 1)

## Alerts

| Severity | Service | Route | Windows | Long burn | Short burn | Threshold |
| --- | --- | --- | --- | --- | --- | --- |
| PAGE | api | /pay | 1h/5m | 50.00 | 50.00 | 14.40 |

## Windows

| Service | Route | Window | Requests | Errors | Error rate | Burn rate | p50 ms | p95 ms | p99 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| api | /pay | 5m | 2 | 1 | 50.0000% | 50.00 | 20.00 | 250.00 | 250.00 |
| api | /pay | 1h | 2 | 1 | 50.0000% | 50.00 | 20.00 | 250.00 | 250.00 |
| api | /pay | 6h | 2 | 1 | 50.0000% | 50.00 | 20.00 | 250.00 | 250.00 |
| auth | /login | 5m | 1 | 0 | 0.0000% | 0.00 | 30.00 | 30.00 | 30.00 |
| auth | /login | 1h | 1 | 0 | 0.0000% | 0.00 | 30.00 | 30.00 | 30.00 |
| auth | /login | 6h | 1 | 0 | 0.0000% | 0.00 | 30.00 | 30.00 | 30.00 |
"""
        self.assertEqual(self.build().digest().to_markdown(), expected)

    def test_json_is_deterministic_and_complete(self) -> None:
        first = self.build().digest().to_json()
        self.assertEqual(first, self.build().digest().to_json())
        payload = json.loads(first)
        self.assertEqual(payload["evaluated_at"], "2026-01-01T00:00:20Z")
        self.assertEqual(payload["malformed"], {INVALID_JSON: 1})
        self.assertEqual(payload["late_dropped"], 1)
        self.assertEqual([g["route"] for g in payload["groups"]], ["/pay", "/login"])
        self.assertEqual(payload["groups"][0]["windows"][0]["p95_ms"], 250.0)
        self.assertEqual(
            payload["alerts"],
            [
                {
                    "service": "api",
                    "route": "/pay",
                    "severity": PAGE,
                    "long_window": "1h",
                    "short_window": "5m",
                    "threshold": 14.4,
                    "long_burn_rate": 50.0,
                    "short_burn_rate": 50.0,
                }
            ],
        )


if __name__ == "__main__":
    unittest.main()
