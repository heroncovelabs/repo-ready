import hashlib
import math
import unittest

from repo_ready.retry_jitter_schedule_c23p1 import (
    BackoffPolicy,
    RetryScheduleError,
    capped_delay,
    delay_for_attempt,
    schedule,
)


class TestBackoffPolicyValidation(unittest.TestCase):
    def test_defaults(self) -> None:
        policy = BackoffPolicy(base=1)
        self.assertEqual(policy.base, 1.0)
        self.assertEqual(policy.factor, 2.0)
        self.assertEqual(policy.max_delay, 60.0)
        self.assertEqual(policy.jitter, 0.0)
        self.assertEqual(policy.seed, 0)

    def test_values_are_normalized_to_float(self) -> None:
        policy = BackoffPolicy(base=1, factor=3, max_delay=10, jitter=1, seed=7)
        self.assertIsInstance(policy.base, float)
        self.assertIsInstance(policy.factor, float)
        self.assertIsInstance(policy.max_delay, float)
        self.assertIsInstance(policy.jitter, float)

    def test_rejects_non_positive_base(self) -> None:
        for bad in (0, -1, -0.5):
            with self.subTest(base=bad), self.assertRaises(RetryScheduleError):
                BackoffPolicy(base=bad)

    def test_rejects_factor_below_one(self) -> None:
        for bad in (0, 0.5, -2):
            with self.subTest(factor=bad), self.assertRaises(RetryScheduleError):
                BackoffPolicy(base=1, factor=bad)

    def test_rejects_non_positive_max_delay(self) -> None:
        for bad in (0, -1):
            with self.subTest(max_delay=bad), self.assertRaises(RetryScheduleError):
                BackoffPolicy(base=1, max_delay=bad)

    def test_rejects_jitter_outside_unit_interval(self) -> None:
        for bad in (-0.1, 1.5):
            with self.subTest(jitter=bad), self.assertRaises(RetryScheduleError):
                BackoffPolicy(base=1, jitter=bad)

    def test_rejects_non_finite_numbers(self) -> None:
        for field in ("base", "factor", "max_delay", "jitter"):
            for bad in (math.nan, math.inf, -math.inf):
                kwargs = {"base": 1.0, field: bad}
                with self.subTest(field=field, value=bad), self.assertRaises(RetryScheduleError):
                    BackoffPolicy(**kwargs)

    def test_rejects_non_numeric_and_bool_values(self) -> None:
        with self.assertRaises(RetryScheduleError):
            BackoffPolicy(base="1")  # type: ignore[arg-type]
        with self.assertRaises(RetryScheduleError):
            BackoffPolicy(base=True)  # type: ignore[arg-type]
        with self.assertRaises(RetryScheduleError):
            BackoffPolicy(base=1, seed=1.0)  # type: ignore[arg-type]
        with self.assertRaises(RetryScheduleError):
            BackoffPolicy(base=1, seed=False)  # type: ignore[arg-type]

    def test_policy_is_frozen(self) -> None:
        policy = BackoffPolicy(base=1)
        with self.assertRaises(AttributeError):
            policy.base = 2  # type: ignore[misc]


class TestCappedDelay(unittest.TestCase):
    def test_pure_exponential_without_cap(self) -> None:
        policy = BackoffPolicy(base=0.5, factor=2, max_delay=1000)
        self.assertEqual(
            [capped_delay(policy, n) for n in range(5)],
            [0.5, 1.0, 2.0, 4.0, 8.0],
        )

    def test_clamps_to_max_delay(self) -> None:
        policy = BackoffPolicy(base=1, factor=10, max_delay=50)
        self.assertEqual(capped_delay(policy, 0), 1.0)
        self.assertEqual(capped_delay(policy, 1), 10.0)
        self.assertEqual(capped_delay(policy, 2), 50.0)
        self.assertEqual(capped_delay(policy, 9), 50.0)

    def test_base_above_cap_is_clamped_from_the_first_attempt(self) -> None:
        policy = BackoffPolicy(base=100, max_delay=5)
        self.assertEqual(capped_delay(policy, 0), 5.0)

    def test_factor_one_is_constant(self) -> None:
        policy = BackoffPolicy(base=3, factor=1, max_delay=10)
        self.assertEqual({capped_delay(policy, n) for n in range(20)}, {3.0})

    def test_huge_attempt_does_not_overflow(self) -> None:
        policy = BackoffPolicy(base=1, factor=2, max_delay=30)
        self.assertEqual(capped_delay(policy, 10**6), 30.0)

    def test_rejects_negative_or_non_integer_attempt(self) -> None:
        policy = BackoffPolicy(base=1)
        for bad in (-1, 1.0, "2", None, True):
            with self.subTest(attempt=bad), self.assertRaises(RetryScheduleError):
                capped_delay(policy, bad)  # type: ignore[arg-type]


class TestDelayForAttempt(unittest.TestCase):
    def test_without_jitter_equals_capped_delay(self) -> None:
        policy = BackoffPolicy(base=2, factor=3, max_delay=100, seed=99)
        for attempt in range(8):
            with self.subTest(attempt=attempt):
                self.assertEqual(
                    delay_for_attempt(policy, attempt),
                    capped_delay(policy, attempt),
                )

    def test_jitter_is_deterministic_across_calls(self) -> None:
        policy = BackoffPolicy(base=1, factor=2, max_delay=64, jitter=0.5, seed=42)
        first = [delay_for_attempt(policy, n) for n in range(10)]
        second = [delay_for_attempt(policy, n) for n in range(10)]
        self.assertEqual(first, second)

    def test_same_seed_in_equal_policies_gives_same_delays(self) -> None:
        a = BackoffPolicy(base=1, jitter=1, seed=5)
        b = BackoffPolicy(base=1.0, factor=2.0, max_delay=60.0, jitter=1.0, seed=5)
        self.assertEqual(schedule(a, 6), schedule(b, 6))

    def test_different_seeds_change_jittered_delays(self) -> None:
        one = BackoffPolicy(base=1, factor=2, max_delay=1000, jitter=1, seed=1)
        two = BackoffPolicy(base=1, factor=2, max_delay=1000, jitter=1, seed=2)
        self.assertNotEqual(schedule(one, 8), schedule(two, 8))

    def test_jitter_only_shortens_delays(self) -> None:
        policy = BackoffPolicy(base=1, factor=2, max_delay=16, jitter=1, seed=3)
        for attempt in range(12):
            with self.subTest(attempt=attempt):
                delay = delay_for_attempt(policy, attempt)
                self.assertGreater(delay, 0)
                self.assertLessEqual(delay, capped_delay(policy, attempt))

    def test_jitter_draws_stay_strictly_below_one(self) -> None:
        for seed in range(-5, 6):
            for attempt in range(20):
                with self.subTest(seed=seed, attempt=attempt):
                    draw = (
                        int.from_bytes(
                            hashlib.sha256(f"{seed}:{attempt}".encode("ascii")).digest()[:7],
                            "big",
                        )
                        / 2**56
                    )
                    self.assertGreaterEqual(draw, 0.0)
                    self.assertLess(draw, 1.0)

    def test_jitter_never_exceeds_max_delay(self) -> None:
        policy = BackoffPolicy(base=10, factor=2, max_delay=7, jitter=0.25, seed=11)
        for attempt in range(50):
            with self.subTest(attempt=attempt):
                self.assertLessEqual(delay_for_attempt(policy, attempt), 7.0)

    def test_full_jitter_draw_matches_hash_definition(self) -> None:
        policy = BackoffPolicy(base=4, factor=2, max_delay=100, jitter=0.5, seed=8)
        attempt = 2
        digest = hashlib.sha256(b"8:2").digest()
        draw = int.from_bytes(digest[:7], "big") / 2**56
        expected = 16.0 * (1 - 0.5 * draw)
        self.assertEqual(delay_for_attempt(policy, attempt), expected)

    def test_negative_seed_is_supported_and_deterministic(self) -> None:
        policy = BackoffPolicy(base=1, jitter=1, seed=-17)
        self.assertEqual(schedule(policy, 5), schedule(policy, 5))
        self.assertNotEqual(schedule(policy, 5), schedule(BackoffPolicy(base=1, jitter=1, seed=17), 5))


class TestSchedule(unittest.TestCase):
    def test_zero_retries_is_empty(self) -> None:
        self.assertEqual(schedule(BackoffPolicy(base=1), 0), ())

    def test_returns_tuple_of_requested_length(self) -> None:
        result = schedule(BackoffPolicy(base=1), 5)
        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 5)

    def test_exact_unjittered_schedule(self) -> None:
        policy = BackoffPolicy(base=0.1, factor=2, max_delay=0.5)
        self.assertEqual(schedule(policy, 6), (0.1, 0.2, 0.4, 0.5, 0.5, 0.5))

    def test_schedule_is_prefix_consistent(self) -> None:
        policy = BackoffPolicy(base=1, factor=1.5, max_delay=20, jitter=0.3, seed=4)
        self.assertEqual(schedule(policy, 3), schedule(policy, 10)[:3])

    def test_schedule_is_monotone_non_decreasing_without_jitter(self) -> None:
        policy = BackoffPolicy(base=0.25, factor=1.7, max_delay=9)
        result = schedule(policy, 30)
        self.assertEqual(list(result), sorted(result))
        self.assertLessEqual(max(result), 9.0)

    def test_rejects_negative_or_non_integer_retries(self) -> None:
        policy = BackoffPolicy(base=1)
        for bad in (-1, 2.0, "3", None, False):
            with self.subTest(retries=bad), self.assertRaises(RetryScheduleError):
                schedule(policy, bad)  # type: ignore[arg-type]


class TestErrorType(unittest.TestCase):
    def test_retry_schedule_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(RetryScheduleError, ValueError))
        with self.assertRaises(ValueError):
            BackoffPolicy(base=-1)


if __name__ == "__main__":
    unittest.main()
