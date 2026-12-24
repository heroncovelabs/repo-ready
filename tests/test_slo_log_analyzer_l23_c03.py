import json
import unittest

from repo_ready.slo_log_analyzer_l23_c03 import (
    PAGE_BURN_RATE,
    TICKET_BURN_RATE,
    SloLogAnalyzer,
    evaluate_alert,
    render_json_digest,
    render_markdown_digest,
)
from repo_ready.slo_windows_l23_c03 import (
    SlidingWindowAggregator,
    WindowStats,
    burn_rate,
    nearest_rank_percentile,
)


def _line(ts, service="api", route="/a", latency=100, status=200):
    return json.dumps(
        {"ts": ts, "service": service, "route": route, "latency_ms": latency, "status": status}
    )


def _stats(b5, b1, b6):
    def make(name, burn):
        return WindowStats(name, 10, 1, 0.1, 1.0, 1.0, 1.0, burn)

    return {"5m": make("5m", b5), "1h": make("1h", b1), "6h": make("6h", b6)}


class TestNearestRank(unittest.TestCase):
    def test_exact_ranks_over_ten_values(self):
        values = list(range(1, 11))
        self.assertEqual(nearest_rank_percentile(values, 50), 5.0)
        self.assertEqual(nearest_rank_percentile(values, 95), 10.0)
        self.assertEqual(nearest_rank_percentile(values, 99), 10.0)

    def test_unsorted_input_and_single_value(self):
        self.assertEqual(nearest_rank_percentile([300, 100, 200], 50), 200.0)
        self.assertEqual(nearest_rank_percentile([7], 99), 7.0)

    def test_empty_and_out_of_range_raise(self):
        with self.assertRaises(ValueError):
            nearest_rank_percentile([], 50)
        with self.assertRaises(ValueError):
            nearest_rank_percentile([1, 2], 0)
        with self.assertRaises(ValueError):
            nearest_rank_percentile([1, 2], 101)


class TestBurnRate(unittest.TestCase):
    def test_exact_budget_consumption_is_one(self):
        self.assertEqual(burn_rate(0.01, 0.99), 1.0)

    def test_zero_errors_is_zero(self):
        self.assertEqual(burn_rate(0.0, 0.999), 0.0)

    def test_invalid_inputs_raise(self):
        with self.assertRaises(ValueError):
            burn_rate(0.1, 1.0)
        with self.assertRaises(ValueError):
            burn_rate(1.5, 0.99)


class TestAlertThresholds(unittest.TestCase):
    def test_page_when_fast_windows_both_hit_threshold(self):
        self.assertEqual(evaluate_alert(_stats(PAGE_BURN_RATE, PAGE_BURN_RATE, 0.0)), "page")
        self.assertEqual(evaluate_alert(_stats(20, 15, 0.0)), "page")

    def test_ticket_when_hour_and_six_hours_hit_threshold(self):
        self.assertEqual(evaluate_alert(_stats(20, 7, 7)), "ticket")
        self.assertEqual(evaluate_alert(_stats(1, TICKET_BURN_RATE, TICKET_BURN_RATE)), "ticket")

    def test_ok_below_thresholds(self):
        self.assertEqual(evaluate_alert(_stats(100, 5, 100)), "ok")
        self.assertEqual(evaluate_alert(_stats(0.0, 0.0, 0.0)), "ok")

    def test_short_spike_without_hour_burn_is_not_page(self):
        self.assertEqual(evaluate_alert(_stats(50, 1, 1)), "ok")


class TestAggregator(unittest.TestCase):
    def test_window_bounds_are_open_at_start(self):
        agg = SlidingWindowAggregator(slo_target=0.99)
        for ts in (0, 100, 200, 300):
            agg.add(ts, 10.0 * (ts // 100 + 1), error=(ts == 100))
        stats = agg.stats("5m")
        # Window is (0, 300]: the event at ts=0 is excluded.
        self.assertEqual(stats.count, 3)
        self.assertEqual(stats.errors, 1)
        self.assertEqual(stats.p50_ms, 30.0)
        self.assertEqual(stats.p99_ms, 40.0)

    def test_out_of_order_within_horizon_is_accepted_in_order(self):
        agg = SlidingWindowAggregator(slo_target=0.99, max_lateness_seconds=50)
        self.assertTrue(agg.add(100, 1.0, False))
        self.assertTrue(agg.add(80, 2.0, False))
        self.assertTrue(agg.add(50, 3.0, True))  # exactly at horizon: accepted
        self.assertEqual(agg.accepted, 3)
        self.assertEqual(agg.late_dropped, 0)
        self.assertEqual(agg.watermark, 100)

    def test_event_beyond_horizon_is_dropped(self):
        agg = SlidingWindowAggregator(slo_target=0.99, max_lateness_seconds=50)
        agg.add(100, 1.0, False)
        self.assertFalse(agg.add(49, 1.0, False))
        self.assertEqual(agg.late_dropped, 1)
        self.assertEqual(agg.stats("5m").count, 1)

    def test_zero_traffic_windows_do_not_divide_by_zero(self):
        empty = SlidingWindowAggregator()
        stats = empty.stats("1h")
        self.assertEqual((stats.count, stats.errors), (0, 0))
        self.assertIsNone(stats.p50_ms)
        self.assertEqual(stats.burn_rate, 0.0)

        agg = SlidingWindowAggregator(slo_target=0.99)
        agg.add(1000, 5.0, True)
        quiet = agg.stats("5m", now=100000)
        self.assertEqual(quiet.count, 0)
        self.assertIsNone(quiet.p99_ms)
        self.assertEqual(quiet.burn_rate, 0.0)

    def test_invalid_constructor_and_events_raise(self):
        with self.assertRaises(ValueError):
            SlidingWindowAggregator(slo_target=1.0)
        with self.assertRaises(ValueError):
            SlidingWindowAggregator(max_lateness_seconds=-1)
        agg = SlidingWindowAggregator()
        with self.assertRaises(ValueError):
            agg.add(1, -5.0, False)
        with self.assertRaises(ValueError):
            agg.stats("7d")


class TestAnalyzerIngestion(unittest.TestCase):
    def test_malformed_lines_are_counted_not_fatal(self):
        analyzer = SloLogAnalyzer(slo_target=0.99, max_lateness_seconds=10)
        lines = [
            _line(1000, latency=100, status=200),
            _line(1010, latency=200, status=503),
            "not json",
            '{"ts": 1020, "service": "api", "route": "/a", "latency_ms": -1, "status": 200}',
            "",
            "[1, 2]",
            _line(1005, latency=300, status=200),
            _line(999, latency=50, status=200),
            '{"ts": 1, "service": "", "route": "/a", "latency_ms": 1, "status": 200}',
        ]
        result = analyzer.ingest_lines(lines)
        self.assertEqual(result.accepted, 3)
        self.assertEqual(result.malformed, 4)
        self.assertEqual(result.late, 1)
        self.assertEqual(result.blank, 1)

    def test_report_values_for_one_group(self):
        analyzer = SloLogAnalyzer(slo_target=0.99, max_lateness_seconds=10)
        analyzer.ingest_lines(
            [
                _line(1000, latency=100, status=200),
                _line(1010, latency=200, status=503),
                _line(1005, latency=300, status=200),
            ]
        )
        (group,) = analyzer.reports()
        self.assertEqual((group.service, group.route), ("api", "/a"))
        self.assertEqual(group.windows["5m"].count, 3)
        self.assertEqual(group.windows["5m"].errors, 1)
        self.assertEqual(group.windows["5m"].p50_ms, 200.0)
        self.assertEqual(group.windows["5m"].p95_ms, 300.0)
        self.assertAlmostEqual(group.windows["5m"].burn_rate, (1 / 3) / 0.01)
        self.assertEqual(group.severity, "page")

    def test_groups_are_separated_by_service_and_route(self):
        analyzer = SloLogAnalyzer()
        analyzer.ingest_lines(
            [
                _line(1, service="web", route="/x"),
                _line(2, service="api", route="/y"),
                _line(3, service="api", route="/x"),
            ]
        )
        keys = [(g.service, g.route) for g in analyzer.reports()]
        self.assertEqual(keys, [("api", "/x"), ("api", "/y"), ("web", "/x")])

    def test_empty_input_gives_no_groups(self):
        analyzer = SloLogAnalyzer()
        result = analyzer.ingest_lines([])
        self.assertEqual((result.accepted, result.malformed, result.late, result.blank), (0, 0, 0, 0))
        self.assertEqual(analyzer.reports(), [])

    def test_invalid_analyzer_settings_raise(self):
        with self.assertRaises(ValueError):
            SloLogAnalyzer(slo_target=0)


class TestDigests(unittest.TestCase):
    def _analyzer(self):
        analyzer = SloLogAnalyzer(slo_target=0.99, max_lateness_seconds=10)
        analyzer.ingest_lines(
            [
                _line(1000, latency=100, status=200),
                _line(1010, latency=200, status=503),
                _line(1005, latency=300, status=200),
                "garbage",
            ]
        )
        return analyzer

    def test_json_digest_is_deterministic_and_parses(self):
        first = render_json_digest(self._analyzer())
        second = render_json_digest(self._analyzer())
        self.assertEqual(first, second)
        data = json.loads(first)
        self.assertEqual(data["counters"]["malformed"], 1)
        self.assertEqual(data["groups"][0]["severity"], "page")
        self.assertEqual(data["groups"][0]["windows"]["5m"]["p50_ms"], 200.0)

    def test_markdown_digest_contains_exact_row(self):
        text = render_markdown_digest(self._analyzer())
        self.assertEqual(text, render_markdown_digest(self._analyzer()))
        self.assertIn("- malformed: 1", text)
        self.assertIn("| api | /a | page | 5m | 3 | 1 | 200 | 300 | 300 | 33.3333 |", text)

    def test_empty_digest_has_no_group_rows(self):
        text = render_markdown_digest(SloLogAnalyzer())
        self.assertIn("## Groups", text)
        self.assertNotIn("| api |", text)


if __name__ == "__main__":
    unittest.main()
