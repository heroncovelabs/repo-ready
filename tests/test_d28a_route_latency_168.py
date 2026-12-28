import unittest

from repo_ready.d28a_route_latency_168 import (
    RouteLatencyError,
    Sample,
    parse_samples,
    percentile,
    sliding_window_breaches,
    summarize,
)


def rec(route="/a", ts=0, lat=10, **kw):
    return {"route": route, "timestamp": ts, "latency_ms": lat, **kw}


class TestPercentile(unittest.TestCase):
    def test_nearest_rank(self):
        values = list(range(1, 101))
        self.assertEqual(percentile(values, 50), 50)
        self.assertEqual(percentile(values, 95), 95)
        self.assertEqual(percentile(values, 99), 99)
        self.assertEqual(percentile(values, 100), 100)
        self.assertEqual(percentile([7], 1), 7)

    def test_errors(self):
        for pct in (0, -1, 101, True, "5"):
            with self.subTest(pct=pct), self.assertRaises(RouteLatencyError):
                percentile([1], pct)
        with self.assertRaises(RouteLatencyError):
            percentile([], 50)


class TestParse(unittest.TestCase):
    def test_valid(self):
        got = parse_samples([rec(timed_out=True), rec("/b", 1.5, 2.5)])
        self.assertEqual(got, [Sample("/a", 0.0, 10.0, True), Sample("/b", 1.5, 2.5, False)])

    def test_empty(self):
        self.assertEqual(parse_samples([]), [])

    def test_invalid(self):
        bad = [
            "x",
            {"route": "/a", "timestamp": 0},
            rec(route=""),
            rec(route=3),
            rec(ts=-1),
            rec(lat=-0.004),
            rec(lat=float("nan")),
            rec(lat=float("inf")),
            rec(lat=True),
            rec(lat="5"),
            rec(timed_out=1),
            rec(extra=1),
        ]
        for r in bad:
            with self.subTest(r=r), self.assertRaises(RouteLatencyError):
                parse_samples([r])
        with self.assertRaises(RouteLatencyError):
            parse_samples("abc")


class TestSummarize(unittest.TestCase):
    def test_summary_sorted_and_excludes_timeouts(self):
        samples = parse_samples(
            [rec("/z", 0, 5)]
            + [rec("/a", i, i + 1) for i in range(10)]
            + [rec("/a", 11, 9999, timed_out=True)]
        )
        out = summarize(samples)
        self.assertEqual([s.route for s in out], ["/a", "/z"])
        a = out[0]
        self.assertEqual((a.count, a.timeouts), (11, 1))
        self.assertAlmostEqual(a.timeout_rate, 1 / 11)
        self.assertEqual((a.p50, a.p95, a.p99), (5, 10, 10))
        self.assertEqual(out[1].p50, 5)

    def test_all_timeouts_and_empty(self):
        out = summarize([Sample("/a", 0, 1, True)])
        self.assertEqual((out[0].timeout_rate, out[0].p50, out[0].p99), (1.0, None, None))
        self.assertEqual(summarize([]), [])

    def test_rejects_non_samples(self):
        with self.assertRaises(RouteLatencyError):
            summarize([rec()])
        with self.assertRaises(RouteLatencyError):
            summarize("abc")


class TestWindows(unittest.TestCase):
    def test_breaches(self):
        samples = parse_samples(
            [rec("/b", 0, 1), rec("/a", 0, 10), rec("/a", 5, 500), rec("/a", 20, 10, timed_out=True)]
        )
        out = sliding_window_breaches(samples, 10, 100, 0.5)
        self.assertEqual([(w.route, w.start) for w in out], [("/a", 0.0), ("/a", 5.0), ("/a", 20.0), ("/b", 0.0)])
        self.assertEqual([w.breached for w in out], [True, True, True, False])
        self.assertEqual((out[0].count, out[0].end, out[0].p95), (2, 10.0, 500))
        self.assertEqual(out[1].count, 1)

    def test_threshold_boundary_not_breached(self):
        samples = [Sample("/a", 0, 100), Sample("/a", 1, 100, True)]
        out = sliding_window_breaches(samples, 10, 100, 0.5)
        self.assertFalse(out[0].breached)
        self.assertEqual(out[0].timeout_rate, 0.5)

    def test_window_end_exclusive(self):
        out = sliding_window_breaches([Sample("/a", 0, 1), Sample("/a", 10, 1)], 10, 5, 1)
        self.assertEqual([w.count for w in out], [1, 1])

    def test_empty(self):
        self.assertEqual(sliding_window_breaches([], 1, 1, 0), [])

    def test_invalid_args(self):
        for args in ((0, 1, 0), (-1, 1, 0), (True, 1, 0), (float("inf"), 1, 0), (1, -1, 0), (1, 1, 1.01), (1, 1, -0.1), (1, "1", 0)):
            with self.subTest(args=args), self.assertRaises(RouteLatencyError):
                sliding_window_breaches([], *args)


if __name__ == "__main__":
    unittest.main()
