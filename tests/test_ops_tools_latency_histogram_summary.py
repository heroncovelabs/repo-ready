import unittest

from repo_ready.ops_tools_latency_histogram_summary import (
    LatencySummary,
    percentile,
    summarize_latencies,
)


class TestSummarize(unittest.TestCase):
    def test_one_to_hundred(self) -> None:
        s = summarize_latencies(range(1, 101))
        self.assertEqual(s, LatencySummary(100, 50, 90, 95, 99, 100))

    def test_single_sample(self) -> None:
        s = summarize_latencies([7.5])
        self.assertEqual(s, LatencySummary(1, 7.5, 7.5, 7.5, 7.5, 7.5))

    def test_order_independent(self) -> None:
        data = [5, 1, 9, 3, 7, 2, 8, 4, 6, 10]
        s = summarize_latencies(data)
        self.assertEqual(s, summarize_latencies(sorted(data)))
        self.assertEqual((s.p50, s.p90, s.p99), (5, 9, 10))

    def test_duplicates(self) -> None:
        s = summarize_latencies([10, 10, 10, 500])
        self.assertEqual((s.p50, s.p90, s.max), (10, 500, 500))

    def test_iterator_and_no_mutation(self) -> None:
        data = [3, 1, 2]
        summarize_latencies(data)
        self.assertEqual(data, [3, 1, 2])
        self.assertEqual(summarize_latencies(iter(data)).count, 3)

    def test_to_dict(self) -> None:
        d = summarize_latencies([1, 2]).to_dict()
        self.assertEqual(list(d), ["count", "p50", "p90", "p95", "p99", "max"])
        self.assertEqual(d["max"], 2)

    def test_zero_allowed(self) -> None:
        self.assertEqual(summarize_latencies([0]).max, 0)


class TestPercentile(unittest.TestCase):
    def test_values(self) -> None:
        self.assertEqual(percentile([4, 1, 3, 2], 50), 2)
        self.assertEqual(percentile([4, 1, 3, 2], 100), 4)
        self.assertEqual(percentile([4, 1, 3, 2], 0.1), 1)

    def test_invalid_percentile(self) -> None:
        for bad in (0, -1, 101, float("nan"), float("inf"), True, "50"):
            with self.assertRaises(ValueError):
                percentile([1], bad)  # type: ignore[arg-type]


class TestInvalid(unittest.TestCase):
    def test_invalid_samples(self) -> None:
        bad_inputs = [[], [-1], [float("nan")], [float("inf")], [True], ["1"], [None], [1, -0.5]]
        for bad in bad_inputs:
            with self.assertRaises(ValueError):
                summarize_latencies(bad)  # type: ignore[arg-type]

    def test_error_does_not_echo_value(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            summarize_latencies(["secret"])  # type: ignore[list-item]
        self.assertNotIn("secret", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
