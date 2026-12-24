import math
import unittest

from repo_ready.cockpit_latency import summarize_latency


class TestEmptyAndSingle(unittest.TestCase):
    def test_empty_input_is_all_zero(self) -> None:
        self.assertEqual(
            summarize_latency([]),
            {"count": 0, "min_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0},
        )

    def test_single_sample(self) -> None:
        result = summarize_latency([7])
        self.assertEqual(result["count"], 1)
        self.assertEqual(result["min_ms"], 7.0)
        self.assertEqual(result["p50_ms"], 7.0)
        self.assertEqual(result["p95_ms"], 7.0)
        self.assertEqual(result["max_ms"], 7.0)

    def test_single_zero_sample(self) -> None:
        result = summarize_latency([0.0])
        self.assertEqual(result["count"], 1)
        self.assertEqual(result["max_ms"], 0.0)


class TestSorting(unittest.TestCase):
    def test_unsorted_samples(self) -> None:
        result = summarize_latency([5, 1, 3])
        self.assertEqual(result["count"], 3)
        self.assertEqual(result["min_ms"], 1.0)
        self.assertEqual(result["p50_ms"], 3.0)
        self.assertAlmostEqual(result["p95_ms"], 4.8)
        self.assertEqual(result["max_ms"], 5.0)

    def test_sorted_samples_match_unsorted(self) -> None:
        self.assertEqual(summarize_latency([1, 3, 5]), summarize_latency([5, 1, 3]))

    def test_interpolated_p50_for_even_count(self) -> None:
        result = summarize_latency([10, 20, 30, 40])
        self.assertAlmostEqual(result["p50_ms"], 25.0)
        self.assertAlmostEqual(result["p95_ms"], 38.5)

    def test_input_list_not_mutated(self) -> None:
        samples = [3.0, 1.0, 2.0]
        summarize_latency(samples)
        self.assertEqual(samples, [3.0, 1.0, 2.0])


class TestRejection(unittest.TestCase):
    def test_negative_sample_rejected(self) -> None:
        with self.assertRaises(ValueError):
            summarize_latency([1.0, -0.5])

    def test_nan_sample_rejected(self) -> None:
        with self.assertRaises(ValueError):
            summarize_latency([1.0, math.nan])

    def test_infinite_sample_rejected(self) -> None:
        with self.assertRaises(ValueError):
            summarize_latency([math.inf])
        with self.assertRaises(ValueError):
            summarize_latency([-math.inf])

    def test_non_numeric_sample_rejected(self) -> None:
        with self.assertRaises(TypeError):
            summarize_latency([1.0, "2"])
        with self.assertRaises(TypeError):
            summarize_latency([True])

    def test_string_input_rejected(self) -> None:
        with self.assertRaises(TypeError):
            summarize_latency("123")


if __name__ == "__main__":
    unittest.main()
