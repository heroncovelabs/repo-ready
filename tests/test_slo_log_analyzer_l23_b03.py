import json
import tempfile
import unittest
from pathlib import Path

from repo_ready.slo_log_analyzer_l23_b03 import (
    MalformedRecord,
    SloLogAnalyzer,
    analyze_file,
    parse_record,
    render_json,
    render_markdown,
)
from repo_ready.slo_windows_l23_b03 import (
    DEFAULT_POLICIES,
    SlidingWindowAggregator,
    burn_rate,
    evaluate_alerts,
    nearest_rank,
)

BASE = 1_800_000_000


def line(ts, service="api", route="/users", latency_ms=10, status=200):
    return json.dumps(
        {"ts": ts, "service": service, "route": route, "latency_ms": latency_ms, "status": status}
    )


def group(digest, service="api", route="/users"):
    return next(g for g in digest["groups"] if (g["service"], g["route"]) == (service, route))


class TestNearestRank(unittest.TestCase):
    def test_exact_nearest_rank(self) -> None:
        values = list(range(1, 101))
        self.assertEqual(nearest_rank(values, 50), 50)
        self.assertEqual(nearest_rank(values, 95), 95)
        self.assertEqual(nearest_rank(values, 99), 99)
        self.assertEqual(nearest_rank(values, 100), 100)

    def test_small_samples_round_rank_up(self) -> None:
        self.assertEqual(nearest_rank([7], 50), 7)
        self.assertEqual(nearest_rank([1, 2, 3, 4], 50), 2)
        self.assertEqual(nearest_rank([1, 2, 3, 4], 95), 4)
        self.assertEqual(nearest_rank([10, 20, 30, 40, 50], 30), 20)

    def test_empty_and_invalid(self) -> None:
        self.assertIsNone(nearest_rank([], 99))
        with self.assertRaises(ValueError):
            nearest_rank([1], 0)
        with self.assertRaises(ValueError):
            nearest_rank([1], 101)


class TestBurnRate(unittest.TestCase):
    def test_burn_rate_is_error_rate_over_budget(self) -> None:
        self.assertEqual(burn_rate(1, 1000, 0.999), 1.0)
        self.assertEqual(burn_rate(144, 10000, 0.999), 14.4)
        self.assertEqual(burn_rate(5, 100, 0.99), 5.0)

    def test_zero_traffic_has_zero_burn(self) -> None:
        self.assertEqual(burn_rate(0, 0, 0.999), 0.0)

    def test_invalid_target(self) -> None:
        for target in (0, 1, 1.5):
            with self.assertRaises(ValueError):
                burn_rate(1, 10, target)


class TestSlidingWindowAggregator(unittest.TestCase):
    def test_windows_cover_half_open_intervals(self) -> None:
        agg = SlidingWindowAggregator()
        now = BASE + 21600
        agg.add(now - 21600, 1, False)  # exactly 6h old: outside every window
        agg.add(now - 3600, 2, False)  # exactly 1h old: only in 6h
        agg.add(now - 300, 3, False)  # exactly 5m old: in 1h and 6h
        agg.add(now, 4, True)
        snap = agg.snapshot(now, 0.999)
        self.assertEqual(snap["5m"].total, 1)
        self.assertEqual(snap["1h"].total, 2)
        self.assertEqual(snap["6h"].total, 3)
        self.assertEqual(snap["5m"].errors, 1)
        self.assertEqual(snap["6h"].p50, 3)

    def test_out_of_order_insertion_matches_sorted(self) -> None:
        ordered = SlidingWindowAggregator()
        shuffled = SlidingWindowAggregator()
        events = [(BASE + i, float(i), i % 4 == 0) for i in range(20)]
        for event in events:
            ordered.add(*event)
        for event in reversed(events):
            shuffled.add(*event)
        now = BASE + 19
        self.assertEqual(ordered.snapshot(now, 0.99), shuffled.snapshot(now, 0.99))

    def test_zero_traffic_window(self) -> None:
        agg = SlidingWindowAggregator()
        agg.add(BASE, 50, True)
        stats = agg.stats("5m", BASE + 3000, 0.999)
        self.assertEqual(stats.total, 0)
        self.assertEqual(stats.error_rate, 0.0)
        self.assertEqual(stats.burn_rate, 0.0)
        self.assertIsNone(stats.p99)

    def test_prune_drops_events_outside_largest_window(self) -> None:
        agg = SlidingWindowAggregator()
        agg.add(BASE, 1, False)
        agg.add(BASE + 100, 1, False)
        agg.prune(BASE + 21600)
        self.assertEqual(len(agg), 1)


class TestAlertEvaluation(unittest.TestCase):
    def snapshot(self, errors_by_window):
        agg = SlidingWindowAggregator()
        now = BASE + 21600
        offsets = {"5m": 0, "1h": 600, "6h": 7200}
        for window, (errors, total) in errors_by_window.items():
            for i in range(total):
                agg.add(now - offsets[window], 10, i < errors)
        return agg.snapshot(now, 0.999)

    def test_page_fires_at_exact_threshold(self) -> None:
        # 5m: 144/10000 burns at exactly 14.4; the 1h window shares those events.
        stats = self.snapshot({"5m": (144, 10000)})
        self.assertEqual(stats["5m"].burn_rate, 14.4)
        self.assertEqual(stats["1h"].burn_rate, 14.4)
        severities = [a.severity for a in evaluate_alerts(stats)]
        self.assertEqual(severities, ["page", "ticket"])

    def test_page_needs_both_windows(self) -> None:
        # The 1h window burns hot but the last 5 minutes are healthy.
        stats = self.snapshot({"5m": (0, 1000), "1h": (300, 1000)})
        self.assertGreaterEqual(stats["1h"].burn_rate, 14.4)
        self.assertLess(stats["5m"].burn_rate, 14.4)
        self.assertNotIn("page", [a.severity for a in evaluate_alerts(stats)])

    def test_ticket_only_between_thresholds(self) -> None:
        stats = self.snapshot({"5m": (7, 1000)})
        self.assertEqual(stats["1h"].burn_rate, 7.0)
        alerts = evaluate_alerts(stats)
        self.assertEqual([a.severity for a in alerts], ["ticket"])
        self.assertEqual(alerts[0].long_window, "6h")
        self.assertEqual(alerts[0].short_window, "1h")

    def test_just_below_threshold_does_not_fire(self) -> None:
        stats = self.snapshot({"5m": (59, 10000)})
        self.assertLess(stats["6h"].burn_rate, 6.0)
        self.assertEqual(evaluate_alerts(stats), [])

    def test_zero_traffic_does_not_alert(self) -> None:
        stats = SlidingWindowAggregator().snapshot(BASE, 0.999)
        self.assertEqual(evaluate_alerts(stats, DEFAULT_POLICIES), [])


class TestParseRecord(unittest.TestCase):
    def test_valid_record(self) -> None:
        record = parse_record(line("2027-01-15T08:00:00Z", status=503, latency_ms=12.5))
        self.assertEqual(record.ts, float(BASE))
        self.assertTrue(record.is_error)
        self.assertEqual(record.latency_ms, 12.5)
        self.assertFalse(parse_record(line(BASE, status=404)).is_error)

    def test_naive_iso_timestamp_is_utc(self) -> None:
        self.assertEqual(
            parse_record(line("2027-01-15T08:00:00")).ts,
            parse_record(line("2027-01-15T08:00:00+00:00")).ts,
        )

    def test_malformed_reasons(self) -> None:
        cases = {
            "{not json": "invalid_json",
            "[1, 2]": "not_object",
            json.dumps({"service": "api"}): "missing_field:ts",
            line("yesterday"): "invalid_field:ts",
            line(True): "invalid_field:ts",
            line(BASE, service=""): "invalid_field:service",
            line(BASE, route=7): "invalid_field:route",
            line(BASE, latency_ms=-1): "invalid_field:latency_ms",
            line(BASE, latency_ms="fast"): "invalid_field:latency_ms",
            line(BASE, status="500"): "invalid_field:status",
            line(BASE, status=999): "invalid_field:status",
            '{"ts": NaN, "service": "a", "route": "/", "latency_ms": 1, "status": 200}': (
                "invalid_field:ts"
            ),
        }
        for text, reason in cases.items():
            with self.subTest(text=text):
                with self.assertRaises(MalformedRecord) as ctx:
                    parse_record(text)
                self.assertEqual(ctx.exception.reason, reason)


class TestSloLogAnalyzer(unittest.TestCase):
    def test_groups_by_service_and_route(self) -> None:
        analyzer = SloLogAnalyzer().ingest(
            [
                line(BASE, "api", "/users", 10),
                line(BASE + 1, "api", "/orders", 20, 500),
                line(BASE + 2, "web", "/users", 30),
                line(BASE + 3, "api", "/users", 40),
            ]
        )
        digest = analyzer.digest()
        keys = [(g["service"], g["route"]) for g in digest["groups"]]
        self.assertEqual(keys, [("api", "/orders"), ("api", "/users"), ("web", "/users")])
        users = group(digest)["windows"]["5m"]
        self.assertEqual((users["total"], users["p50_ms"], users["p99_ms"]), (2, 10, 40))
        self.assertEqual(group(digest, "api", "/orders")["windows"]["5m"]["errors"], 1)
        self.assertEqual(digest["evaluated_at"], BASE + 3)

    def test_malformed_lines_are_counted_not_raised(self) -> None:
        analyzer = SloLogAnalyzer()
        analyzer.ingest(
            [line(BASE), "garbage", "", "   ", "null", line(BASE, latency_ms=None), line(BASE + 1)]
        )
        ingest = analyzer.digest()["ingest"]
        self.assertEqual(ingest["lines"], 5)
        self.assertEqual(ingest["accepted"], 2)
        self.assertEqual(ingest["malformed"], 3)
        self.assertEqual(
            ingest["malformed_reasons"],
            {"invalid_field:latency_ms": 1, "invalid_json": 1, "not_object": 1},
        )

    def test_out_of_order_within_lateness_is_accepted(self) -> None:
        analyzer = SloLogAnalyzer(lateness_s=60)
        self.assertTrue(analyzer.ingest_line(line(BASE + 100)))
        self.assertTrue(analyzer.ingest_line(line(BASE + 40, status=500)))  # exactly 60s late
        self.assertFalse(analyzer.ingest_line(line(BASE + 39)))  # beyond the horizon
        digest = analyzer.digest()
        self.assertEqual(digest["ingest"]["late"], 1)
        self.assertEqual(digest["ingest"]["accepted"], 2)
        self.assertEqual(digest["evaluated_at"], BASE + 100)
        self.assertEqual(group(digest)["windows"]["5m"]["errors"], 1)

    def test_lateness_is_configurable(self) -> None:
        strict = SloLogAnalyzer(lateness_s=0).ingest([line(BASE + 10), line(BASE + 9)])
        lenient = SloLogAnalyzer(lateness_s=3600).ingest([line(BASE + 10), line(BASE + 9)])
        self.assertEqual(strict.late, 1)
        self.assertEqual(lenient.late, 0)
        with self.assertRaises(ValueError):
            SloLogAnalyzer(lateness_s=-1)

    def test_watermark_is_shared_across_groups(self) -> None:
        analyzer = SloLogAnalyzer(lateness_s=60)
        analyzer.ingest([line(BASE + 1000, "api"), line(BASE, "web")])
        self.assertEqual(analyzer.late, 1)

    def test_quiet_group_reports_zero_traffic_windows(self) -> None:
        analyzer = SloLogAnalyzer().ingest(
            [line(BASE, "batch", "/job", status=500), line(BASE + 7200, "api")]
        )
        windows = group(analyzer.digest(), "batch", "/job")["windows"]
        self.assertEqual(windows["5m"]["total"], 0)
        self.assertEqual(windows["5m"]["burn_rate"], 0.0)
        self.assertIsNone(windows["1h"]["p95_ms"])
        self.assertEqual(windows["6h"]["errors"], 1)

    def test_empty_stream(self) -> None:
        digest = SloLogAnalyzer().digest()
        self.assertIsNone(digest["evaluated_at"])
        self.assertEqual(digest["groups"], [])
        markdown = render_markdown(digest)
        self.assertIn("No SLO alerts firing.", markdown)
        self.assertIn("No traffic recorded.", markdown)

    def test_page_severity_for_error_spike(self) -> None:
        lines = [line(BASE + i, status=500 if i % 10 == 0 else 200) for i in range(200)]
        digest = SloLogAnalyzer().ingest(lines).digest()
        users = group(digest)
        self.assertEqual(users["severity"], "page")
        self.assertEqual([a["severity"] for a in users["alerts"]], ["page", "ticket"])

    def test_ticket_severity_for_slow_burn(self) -> None:
        # 0.8% errors against a 99.9% SLO burns at 8x: ticket but not page.
        lines = [line(BASE + i, status=500 if i % 125 == 0 else 200) for i in range(1000)]
        users = group(SloLogAnalyzer().ingest(lines).digest())
        self.assertEqual(users["severity"], "ticket")
        self.assertEqual(users["windows"]["1h"]["burn_rate"], 8.0)

    def test_healthy_traffic_is_ok(self) -> None:
        users = group(SloLogAnalyzer().ingest([line(BASE + i) for i in range(50)]).digest())
        self.assertEqual(users["severity"], "ok")
        self.assertEqual(users["alerts"], [])

    def test_analyze_file_streams_from_disk(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "requests.jsonl"
            path.write_text("\n".join([line(BASE), "oops", line(BASE + 1, status=502)]) + "\n")
            digest = analyze_file(path, slo_target=0.99)
        self.assertEqual(digest["slo_target"], 0.99)
        self.assertEqual(digest["ingest"]["malformed"], 1)
        self.assertEqual(group(digest)["windows"]["5m"]["errors"], 1)


class TestReports(unittest.TestCase):
    LINES = [
        line(BASE + 5, "web", "/home", 30),
        line(BASE, "api", "/users", 12.5, 500),
        "not json",
        line(BASE + 2, "api", "/users", 20),
        line(BASE + 1, "api", "/users", 7),
    ]

    def test_reports_are_independent_of_group_arrival_order(self) -> None:
        forward = SloLogAnalyzer(lateness_s=600).ingest(self.LINES).digest()
        backward = SloLogAnalyzer(lateness_s=600).ingest(reversed(self.LINES)).digest()
        self.assertEqual(render_json(forward), render_json(backward))
        self.assertEqual(render_markdown(forward), render_markdown(backward))

    def test_json_report_round_trips(self) -> None:
        digest = SloLogAnalyzer(lateness_s=600).ingest(self.LINES).digest()
        text = render_json(digest)
        self.assertTrue(text.endswith("\n"))
        self.assertEqual(json.loads(text), digest)

    def test_markdown_report_snapshot(self) -> None:
        digest = SloLogAnalyzer(lateness_s=600).ingest(self.LINES).digest()
        expected = "\n".join(
            [
                "# SLO incident digest",
                "",
                "- Evaluated at: 2027-01-15T08:00:05Z",
                "- SLO target: 99.9%",
                "- Lateness horizon: 600s",
                "- Lines: 5 (accepted 4, late 0, malformed 1: invalid_json: 1)",
                "",
                "## Alerts",
                "",
                "| Severity | Service | Route | Windows | Burn rate | Threshold |",
                "| --- | --- | --- | --- | --- | --- |",
                "| page | api | /users | 1h/5m | 333.333/333.333 | 14.4 |",
                "| ticket | api | /users | 6h/1h | 333.333/333.333 | 6 |",
                "",
                "## Latency and burn rate",
                "",
                "| Service | Route | Window | Requests | Errors | p50 ms | p95 ms | p99 ms | Burn rate |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
                "| api | /users | 5m | 3 | 1 | 12.5 | 20 | 20 | 333.333 |",
                "| api | /users | 1h | 3 | 1 | 12.5 | 20 | 20 | 333.333 |",
                "| api | /users | 6h | 3 | 1 | 12.5 | 20 | 20 | 333.333 |",
                "| web | /home | 5m | 1 | 0 | 30 | 30 | 30 | 0 |",
                "| web | /home | 1h | 1 | 0 | 30 | 30 | 30 | 0 |",
                "| web | /home | 6h | 1 | 0 | 30 | 30 | 30 | 0 |",
                "",
            ]
        )
        self.assertEqual(render_markdown(digest), expected)


if __name__ == "__main__":
    unittest.main()
