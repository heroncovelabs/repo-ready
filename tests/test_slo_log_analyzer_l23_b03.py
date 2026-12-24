import io
import json
import unittest

from repo_ready.slo_log_analyzer_l23_b03 import (
    DEFAULT_RULES,
    INVALID_FIELD,
    INVALID_JSON,
    MISSING_FIELD,
    NOT_AN_OBJECT,
    AlertRule,
    SloLogAnalyzer,
    render_json,
    render_markdown,
)
from repo_ready.slo_windows_l23_b03 import (
    DEFAULT_WINDOWS,
    SlidingWindowAggregator,
    burn_rate,
    nearest_rank,
)

T0 = 1_800_000_000


def line(ts, status=200, latency=10, service="api", route="/orders") -> str:
    return json.dumps(
        {"ts": ts, "service": service, "route": route, "latency_ms": latency, "status": status}
    )


def traffic(end, count, errors, spacing=1, **kwargs) -> list:
    """``count`` chronological requests ending at ``end``, the last ``errors`` failing."""
    return [
        line(end - index * spacing, status=500 if index < errors else 200, **kwargs)
        for index in reversed(range(count))
    ]


class TestNearestRank(unittest.TestCase):
    def test_exact_ranks(self) -> None:
        values = list(range(1, 101))
        self.assertEqual(nearest_rank(values, 50), 50)
        self.assertEqual(nearest_rank(values, 95), 95)
        self.assertEqual(nearest_rank(values, 99), 99)
        self.assertEqual(nearest_rank(values, 100), 100)

    def test_small_samples_return_observed_values(self) -> None:
        values = [15, 20, 35, 40, 50]
        self.assertEqual(nearest_rank(values, 30), 20)
        self.assertEqual(nearest_rank(values, 50), 35)
        self.assertEqual(nearest_rank(values, 99), 50)
        self.assertEqual(nearest_rank([7], 1), 7)

    def test_rank_avoids_float_rounding(self) -> None:
        # 0.95 * 20 is not exactly 19 in binary floating point.
        self.assertEqual(nearest_rank(list(range(1, 21)), 95), 19)

    def test_empty_and_invalid(self) -> None:
        self.assertIsNone(nearest_rank([], 50))
        with self.assertRaises(ValueError):
            nearest_rank([1], 0)
        with self.assertRaises(ValueError):
            nearest_rank([1], 101)


class TestBurnRate(unittest.TestCase):
    def test_burn_rate_is_exact(self) -> None:
        self.assertEqual(burn_rate(144, 10_000, 0.999), 14.4)
        self.assertEqual(burn_rate(1, 1000, 0.999), 1.0)
        self.assertEqual(burn_rate(0, 50, 0.99), 0.0)

    def test_zero_traffic_does_not_divide(self) -> None:
        self.assertEqual(burn_rate(0, 0, 0.999), 0.0)

    def test_invalid_target(self) -> None:
        for target in (0, 1, 1.5):
            with self.assertRaises(ValueError):
                burn_rate(1, 10, target)


class TestSlidingWindowAggregator(unittest.TestCase):
    def test_windows_select_half_open_intervals(self) -> None:
        agg = SlidingWindowAggregator()
        agg.add(T0 - 300, 1, False)  # just outside 5m
        agg.add(T0 - 299, 2, True)
        agg.add(T0 - 3600, 3, False)  # just outside 1h
        agg.add(T0 - 21599, 4, True)
        agg.add(T0, 5, False)
        snap = agg.snapshot(T0, 0.99)
        self.assertEqual(list(snap), ["5m", "1h", "6h"])
        self.assertEqual((snap["5m"].total, snap["5m"].errors), (2, 1))
        self.assertEqual((snap["1h"].total, snap["1h"].errors), (3, 1))
        self.assertEqual((snap["6h"].total, snap["6h"].errors), (5, 2))
        self.assertEqual(snap["5m"].burn_rate, 50.0)
        self.assertEqual(snap["6h"].p50, 3)

    def test_out_of_order_inserts_match_sorted_inserts(self) -> None:
        samples = [(T0 - offset, float(offset % 97), offset % 7 == 0) for offset in range(0, 600, 13)]
        ordered, shuffled = SlidingWindowAggregator(), SlidingWindowAggregator()
        for sample in sorted(samples):
            ordered.add(*sample)
        for sample in samples:
            shuffled.add(*sample)
        self.assertEqual(ordered.snapshot(T0, 0.999), shuffled.snapshot(T0, 0.999))

    def test_samples_beyond_longest_window_are_evicted(self) -> None:
        agg = SlidingWindowAggregator()
        agg.add(T0, 1, False)
        agg.add(T0 + DEFAULT_WINDOWS["6h"], 1, False)
        self.assertEqual(len(agg), 1)

    def test_zero_traffic_window(self) -> None:
        stats = SlidingWindowAggregator().stats("1h", T0, 0.999)
        self.assertEqual((stats.total, stats.errors, stats.error_rate, stats.burn_rate), (0, 0, 0.0, 0.0))
        self.assertEqual((stats.p50, stats.p95, stats.p99), (None, None, None))

    def test_unknown_or_invalid_window(self) -> None:
        with self.assertRaises(KeyError):
            SlidingWindowAggregator().stats("1d", T0, 0.999)
        with self.assertRaises(ValueError):
            SlidingWindowAggregator({"bad": 0})


class TestIngestion(unittest.TestCase):
    def test_groups_by_service_and_route(self) -> None:
        analyzer = SloLogAnalyzer()
        analyzer.ingest(
            [
                line(T0, service="api", route="/a", latency=10),
                line(T0, service="api", route="/a", latency=30),
                line(T0, service="api", route="/b", latency=20),
                line(T0, service="web", route="/a", latency=40, status=503),
            ]
        )
        digest = analyzer.digest()
        keys = [(group.service, group.route) for group in digest.groups]
        self.assertEqual(keys, [("api", "/a"), ("api", "/b"), ("web", "/a")])
        api_a = digest.groups[0].windows["5m"]
        self.assertEqual((api_a.total, api_a.p50, api_a.p99), (2, 10, 30))
        self.assertEqual(digest.groups[2].windows["5m"].errors, 1)

    def test_streams_from_file_object(self) -> None:
        analyzer = SloLogAnalyzer()
        analyzer.ingest(io.StringIO("\n".join(traffic(T0, 5, 1)) + "\n\n"))
        self.assertEqual((analyzer.records, analyzer.accepted), (5, 5))

    def test_malformed_lines_are_counted_not_raised(self) -> None:
        analyzer = SloLogAnalyzer()
        analyzer.ingest(
            [
                "{not json",
                "[1, 2]",
                '"text"',
                json.dumps({"ts": T0, "service": "api", "route": "/a", "status": 200}),
                line(T0, latency=-1),
                line(T0, latency=True),
                line(T0, status="200"),
                line(T0, status=700),
                line("yesterday"),
                line(T0, service=""),
                json.dumps({"ts": T0, "service": "api", "route": 5, "latency_ms": 1, "status": 200}),
                "   ",
                line(T0),
            ]
        )
        self.assertEqual(
            analyzer.malformed,
            {INVALID_JSON: 1, NOT_AN_OBJECT: 2, MISSING_FIELD: 1, INVALID_FIELD: 7},
        )
        self.assertEqual((analyzer.records, analyzer.accepted), (12, 1))
        self.assertEqual(analyzer.digest().to_dict()["ingest"]["malformed_total"], 11)

    def test_iso_timestamps(self) -> None:
        analyzer = SloLogAnalyzer()
        analyzer.ingest([line("2027-01-15T08:00:00Z"), line("2027-01-15T08:00:30")])
        digest = analyzer.digest()
        self.assertEqual(digest.evaluated_at, 1800000030.0)
        self.assertEqual(digest.groups[0].windows["5m"].total, 2)


class TestLateness(unittest.TestCase):
    def test_out_of_order_within_horizon_is_accepted(self) -> None:
        analyzer = SloLogAnalyzer(lateness_s=60)
        analyzer.ingest([line(T0), line(T0 - 60, status=500), line(T0 - 30)])
        digest = analyzer.digest()
        self.assertEqual((analyzer.accepted, analyzer.late_dropped), (3, 0))
        self.assertEqual(digest.evaluated_at, T0)
        self.assertEqual(digest.groups[0].windows["5m"].errors, 1)

    def test_events_beyond_horizon_are_dropped(self) -> None:
        analyzer = SloLogAnalyzer(lateness_s=60)
        analyzer.ingest([line(T0), line(T0 - 61, status=500), line(T0 - 30, service="web")])
        self.assertEqual((analyzer.accepted, analyzer.late_dropped), (2, 1))
        self.assertEqual(analyzer.digest().groups[0].windows["6h"].errors, 0)

    def test_horizon_is_global_across_groups(self) -> None:
        analyzer = SloLogAnalyzer(lateness_s=10)
        analyzer.ingest([line(T0, service="api"), line(T0 - 11, service="web")])
        self.assertEqual(analyzer.late_dropped, 1)

    def test_zero_lateness_rejects_any_regression(self) -> None:
        analyzer = SloLogAnalyzer(lateness_s=0)
        analyzer.ingest([line(T0), line(T0), line(T0 - 1)])
        self.assertEqual((analyzer.accepted, analyzer.late_dropped), (2, 1))

    def test_invalid_configuration(self) -> None:
        with self.assertRaises(ValueError):
            SloLogAnalyzer(lateness_s=-1)
        with self.assertRaises(ValueError):
            SloLogAnalyzer(slo_target=1.0)
        with self.assertRaises(ValueError):
            SloLogAnalyzer(rules=[AlertRule("page", "1d", "5m", 1.0)])
        with self.assertRaises(ValueError):
            SloLogAnalyzer(rules=[AlertRule("sms", "1h", "5m", 1.0)])


class TestAlerts(unittest.TestCase):
    def severities(self, lines, now=None, **kwargs) -> list:
        analyzer = SloLogAnalyzer(slo_target=0.99, **kwargs)
        analyzer.ingest(lines)
        return [alert.severity for alert in analyzer.digest(now).alerts]

    def test_page_fires_at_exact_threshold(self) -> None:
        # 144 / 1000 errors over a 1% budget burns at exactly 14.4.
        self.assertEqual(self.severities(traffic(T0, 1000, 144, spacing=0.1)), ["page", "ticket"])

    def test_page_does_not_fire_just_below_threshold(self) -> None:
        self.assertEqual(self.severities(traffic(T0, 1000, 143, spacing=0.1)), ["ticket"])

    def test_ticket_only_when_short_window_has_recovered(self) -> None:
        # Errors spread through the last hour but none in the last 5 minutes.
        old = traffic(T0 - 600, 100, 10, spacing=30)
        self.assertEqual(self.severities(old, now=T0), ["ticket"])

    def test_page_requires_both_windows(self) -> None:
        # A short spike burns hot in 5m but the hour is diluted by healthy traffic.
        healthy = traffic(T0 - 400, 3000, 0, spacing=1)
        spike = traffic(T0, 20, 20, spacing=1)
        self.assertEqual(self.severities(healthy + spike, now=T0), [])

    def test_ticket_threshold_boundary(self) -> None:
        self.assertEqual(self.severities(traffic(T0 - 600, 100, 6, spacing=30), now=T0), ["ticket"])
        self.assertEqual(self.severities(traffic(T0 - 600, 100, 5, spacing=30), now=T0), [])

    def test_zero_traffic_raises_no_alerts(self) -> None:
        digest = SloLogAnalyzer().digest()
        self.assertEqual((digest.alerts, digest.groups, digest.evaluated_at), ((), (), 0.0))
        # Traffic has aged out of every window by the evaluation time.
        stale = self.severities(traffic(T0, 10, 10), now=T0 + DEFAULT_WINDOWS["6h"] + 1)
        self.assertEqual(stale, [])

    def test_alerts_sorted_by_severity_then_group(self) -> None:
        lines = traffic(T0, 100, 50, service="web") + traffic(T0, 100, 50, service="api")
        analyzer = SloLogAnalyzer(slo_target=0.99, lateness_s=200)
        analyzer.ingest(lines)
        alerts = [(a.severity, a.service) for a in analyzer.digest().alerts]
        self.assertEqual(alerts, [("page", "api"), ("page", "web"), ("ticket", "api"), ("ticket", "web")])

    def test_default_rules(self) -> None:
        self.assertEqual(
            [(r.severity, r.long_window, r.short_window, r.threshold) for r in DEFAULT_RULES],
            [("page", "1h", "5m", 14.4), ("ticket", "6h", "1h", 6.0)],
        )


class TestDigestRendering(unittest.TestCase):
    LINES = [
        *traffic(T0, 50, 25, service="checkout", route="/pay"),
        line(T0 - 5, latency=120, service="search", route="/q"),
        line(T0 - 3, latency=80, service="search", route="/q"),
        "garbage",
    ]

    def digest(self, lines):
        analyzer = SloLogAnalyzer(slo_target=0.99, lateness_s=120)
        analyzer.ingest(lines)
        return analyzer.digest()

    def test_output_is_deterministic(self) -> None:
        first, second = self.digest(self.LINES), self.digest(self.LINES)
        self.assertEqual(render_json(first), render_json(second))
        self.assertEqual(render_markdown(first), render_markdown(second))

    def test_json_structure(self) -> None:
        payload = json.loads(render_json(self.digest(self.LINES)))
        self.assertEqual(payload["evaluated_at"], T0)
        self.assertEqual(payload["ingest"]["malformed"][INVALID_JSON], 1)
        self.assertEqual([a["severity"] for a in payload["alerts"]], ["page", "ticket"])
        self.assertEqual([g["service"] for g in payload["groups"]], ["checkout", "search"])
        search = payload["groups"][1]["windows"]["5m"]
        self.assertEqual((search["total"], search["p50"], search["p99"]), (2, 80.0, 120.0))

    def test_markdown_report(self) -> None:
        markdown = render_markdown(self.digest(self.LINES))
        self.assertTrue(markdown.startswith("# SLO Incident Digest\n"))
        self.assertIn("- Evaluated at: 2027-01-15T08:00:00+00:00", markdown)
        self.assertIn("  - invalid_json: 1", markdown)
        self.assertIn("| PAGE | checkout | /pay | 1h/5m | 50.00 | 50.00 | 14.4 |", markdown)
        self.assertIn("| search | /q | 5m | 2 | 0 | 0.00 | 80 | 120 | 120 |", markdown)

    def test_empty_markdown(self) -> None:
        markdown = render_markdown(self.digest([]))
        self.assertIn("No alerts firing.", markdown)
        self.assertIn("No traffic recorded.", markdown)


if __name__ == "__main__":
    unittest.main()
