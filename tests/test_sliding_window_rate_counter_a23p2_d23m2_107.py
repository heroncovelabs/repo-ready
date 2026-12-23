import unittest

from repo_ready.sliding_window_rate_counter_a23p2_d23m2_107 import (
    SlidingWindowRateCounter,
)


class TestCounting(unittest.TestCase):
    def test_empty_counter_is_zero(self) -> None:
        self.assertEqual(SlidingWindowRateCounter(10, 5).count(0), 0)

    def test_record_returns_running_total(self) -> None:
        counter = SlidingWindowRateCounter(10, 5)
        self.assertEqual(counter.record(0), 1)
        self.assertEqual(counter.record(1, 3), 4)
        self.assertEqual(counter.record(1), 5)
        self.assertEqual(counter.count(9), 5)

    def test_buckets_expire_one_at_a_time(self) -> None:
        counter = SlidingWindowRateCounter(10, 5)
        counter.record(1, 2)  # bucket 0
        counter.record(3, 5)  # bucket 1
        self.assertEqual(counter.count(9.5), 7)
        self.assertEqual(counter.count(10), 5)
        self.assertEqual(counter.count(11.5), 5)
        self.assertEqual(counter.count(12), 0)

    def test_long_gap_clears_everything(self) -> None:
        counter = SlidingWindowRateCounter(10, 5)
        counter.record(0, 4)
        self.assertEqual(counter.record(1000), 1)

    def test_single_bucket_is_a_fixed_window(self) -> None:
        counter = SlidingWindowRateCounter(10, 1)
        counter.record(9, 3)
        self.assertEqual(counter.count(9.5), 3)
        self.assertEqual(counter.count(10), 0)

    def test_fractional_width(self) -> None:
        counter = SlidingWindowRateCounter(1, 4)
        counter.record(0.0)
        counter.record(0.25)
        self.assertEqual(counter.count(0.75), 2)
        self.assertEqual(counter.count(1.0), 1)
        self.assertEqual(counter.count(1.25), 0)

    def test_width_not_representable_as_float_is_exact(self) -> None:
        counter = SlidingWindowRateCounter(1, 3)
        counter.record(0)
        self.assertEqual(counter.count(0.875), 1)
        self.assertEqual(counter.count(1), 0)

    def test_negative_timestamps(self) -> None:
        counter = SlidingWindowRateCounter(10, 5)
        counter.record(-1)  # bucket -1
        self.assertEqual(counter.count(7.5), 1)
        self.assertEqual(counter.count(8), 0)

    def test_huge_integer_timestamp(self) -> None:
        counter = SlidingWindowRateCounter(10, 5)
        self.assertEqual(counter.record(10**400), 1)

    def test_same_inputs_give_same_outputs(self) -> None:
        def run() -> list[int]:
            counter = SlidingWindowRateCounter(6, 3)
            return [counter.record(t) for t in (0, 1, 2, 5, 6, 9)]

        self.assertEqual(run(), [1, 2, 3, 4, 3, 3])
        self.assertEqual(run(), run())


class TestErrors(unittest.TestCase):
    def test_constructor_type_errors(self) -> None:
        for window, buckets in (("10", 5), (True, 5), (None, 5), (10, 5.0), (10, True)):
            with self.subTest(window=window, buckets=buckets):
                with self.assertRaises(TypeError):
                    SlidingWindowRateCounter(window, buckets)  # type: ignore[arg-type]

    def test_constructor_value_errors(self) -> None:
        bad = ((0, 5), (-1, 5), (float("inf"), 5), (float("nan"), 5), (10, 0), (10, -2))
        for window, buckets in bad:
            with self.subTest(window=window, buckets=buckets):
                with self.assertRaises(ValueError):
                    SlidingWindowRateCounter(window, buckets)

    def test_invalid_timestamps(self) -> None:
        counter = SlidingWindowRateCounter(10, 5)
        for method in (counter.record, counter.count):
            for value in ("1", None, False):
                with self.subTest(method=method.__name__, value=value):
                    with self.assertRaises(TypeError):
                        method(value)  # type: ignore[arg-type]
            for value in (float("nan"), float("inf"), float("-inf")):
                with self.subTest(method=method.__name__, value=value):
                    with self.assertRaises(ValueError):
                        method(value)

    def test_invalid_requests(self) -> None:
        counter = SlidingWindowRateCounter(10, 5)
        for value in (1.0, True, "1"):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    counter.record(0, value)  # type: ignore[arg-type]
        for value in (0, -1):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    counter.record(0, value)

    def test_time_cannot_go_backwards(self) -> None:
        counter = SlidingWindowRateCounter(10, 5)
        counter.record(5)
        with self.assertRaises(ValueError):
            counter.record(4.5)
        with self.assertRaises(ValueError):
            counter.count(4)

    def test_query_also_advances_time(self) -> None:
        counter = SlidingWindowRateCounter(10, 5)
        counter.count(20)
        with self.assertRaises(ValueError):
            counter.record(19)

    def test_rejected_calls_leave_state_unchanged(self) -> None:
        counter = SlidingWindowRateCounter(10, 5)
        counter.record(1, 2)
        with self.assertRaises(ValueError):
            counter.record(100, 0)
        with self.assertRaises(ValueError):
            counter.record(0)
        self.assertEqual(counter.count(1), 2)


if __name__ == "__main__":
    unittest.main()
