import unittest

from repo_ready.d28c_backoff_jitter_192 import (
    BackoffError,
    BackoffPolicy,
    compute_backoff_delays,
    total_delay,
)


def policy(**overrides) -> BackoffPolicy:
    values = {"base_delay": 1.0, "max_delay": 60.0, "max_attempts": 8, "seed": 7}
    values.update(overrides)
    return BackoffPolicy(**values)


class TestHappyPath(unittest.TestCase):
    def test_returns_tuple_with_requested_attempts(self) -> None:
        delays = compute_backoff_delays(policy())
        self.assertIsInstance(delays, tuple)
        self.assertEqual(len(delays), 8)

    def test_same_policy_gives_same_schedule(self) -> None:
        self.assertEqual(compute_backoff_delays(policy()), compute_backoff_delays(policy()))

    def test_different_seed_changes_schedule(self) -> None:
        self.assertNotEqual(
            compute_backoff_delays(policy(seed=1)), compute_backoff_delays(policy(seed=2))
        )

    def test_every_delay_within_bounds(self) -> None:
        for seed in range(50):
            delays = compute_backoff_delays(policy(seed=seed, max_attempts=20))
            for delay in delays:
                self.assertGreaterEqual(delay, 1.0)
                self.assertLessEqual(delay, 60.0)

    def test_ceiling_grows_then_clips_to_max(self) -> None:
        delays = compute_backoff_delays(policy(max_attempts=30, multiplier=3.0))
        self.assertLessEqual(delays[0], 3.0)
        self.assertTrue(all(d <= 60.0 for d in delays))
        self.assertGreater(max(delays), 3.0)

    def test_each_delay_bounded_by_previous_times_multiplier(self) -> None:
        delays = compute_backoff_delays(policy(max_attempts=15, multiplier=2.0))
        previous = 1.0
        for delay in delays:
            self.assertLessEqual(delay, min(60.0, previous * 2.0) + 1e-12)
            self.assertGreaterEqual(delay, 1.0)
            previous = delay

    def test_multiplier_one_gives_constant_base_delay(self) -> None:
        delays = compute_backoff_delays(policy(multiplier=1.0, max_attempts=5))
        self.assertEqual(delays, (1.0,) * 5)

    def test_ints_accepted_as_numbers(self) -> None:
        delays = compute_backoff_delays(BackoffPolicy(base_delay=1, max_delay=4, max_attempts=3))
        self.assertEqual(len(delays), 3)
        self.assertTrue(all(1.0 <= d <= 4.0 for d in delays))

    def test_default_multiplier_seed_and_no_timeout(self) -> None:
        p = BackoffPolicy(base_delay=0.5, max_delay=10.0, max_attempts=4)
        self.assertEqual(p.multiplier, 2.0)
        self.assertEqual(p.seed, 0)
        self.assertIsNone(p.total_timeout)
        self.assertEqual(len(compute_backoff_delays(p)), 4)

    def test_total_delay_sums_schedule(self) -> None:
        delays = compute_backoff_delays(policy())
        self.assertAlmostEqual(total_delay(delays), sum(delays))


class TestTimeoutCap(unittest.TestCase):
    def test_total_never_exceeds_timeout(self) -> None:
        for seed in range(30):
            delays = compute_backoff_delays(
                policy(seed=seed, max_attempts=50, total_timeout=20.0)
            )
            self.assertLessEqual(total_delay(delays), 20.0)

    def test_timeout_truncates_to_prefix(self) -> None:
        full = compute_backoff_delays(policy(max_attempts=10))
        capped = compute_backoff_delays(policy(max_attempts=10, total_timeout=sum(full[:3]) + 1e-9))
        self.assertEqual(capped, full[:3])

    def test_zero_timeout_gives_no_delays(self) -> None:
        self.assertEqual(compute_backoff_delays(policy(total_timeout=0.0)), ())

    def test_timeout_larger_than_schedule_keeps_all(self) -> None:
        full = compute_backoff_delays(policy())
        self.assertEqual(compute_backoff_delays(policy(total_timeout=1e9)), full)

    def test_timeout_exact_boundary_is_inclusive(self) -> None:
        full = compute_backoff_delays(policy(max_attempts=4))
        exact = BackoffPolicy(
            base_delay=1.0, max_delay=60.0, max_attempts=4, seed=7, total_timeout=sum(full)
        )
        self.assertEqual(compute_backoff_delays(exact), full)


class TestBoundaryValues(unittest.TestCase):
    def test_zero_attempts_gives_empty_tuple(self) -> None:
        self.assertEqual(compute_backoff_delays(policy(max_attempts=0)), ())

    def test_zero_base_gives_zero_delays(self) -> None:
        self.assertEqual(
            compute_backoff_delays(BackoffPolicy(base_delay=0.0, max_delay=0.0, max_attempts=3)),
            (0.0, 0.0, 0.0),
        )

    def test_base_equal_to_max_is_constant(self) -> None:
        delays = compute_backoff_delays(BackoffPolicy(base_delay=2.0, max_delay=2.0, max_attempts=4))
        self.assertEqual(delays, (2.0,) * 4)

    def test_huge_int_timeout_is_accepted(self) -> None:
        delays = compute_backoff_delays(policy(total_timeout=10**30))
        self.assertEqual(len(delays), 8)

    def test_total_delay_of_empty_is_zero(self) -> None:
        self.assertEqual(total_delay(()), 0.0)


class TestInvalidInput(unittest.TestCase):
    def test_bool_base_delay_rejected(self) -> None:
        with self.assertRaises(TypeError):
            policy(base_delay=True)

    def test_string_max_delay_rejected(self) -> None:
        with self.assertRaises(TypeError):
            policy(max_delay="60")

    def test_none_base_delay_rejected(self) -> None:
        with self.assertRaises(TypeError):
            policy(base_delay=None)

    def test_float_max_attempts_rejected(self) -> None:
        with self.assertRaises(TypeError):
            policy(max_attempts=3.0)

    def test_bool_max_attempts_rejected(self) -> None:
        with self.assertRaises(TypeError):
            policy(max_attempts=True)

    def test_bool_seed_rejected(self) -> None:
        with self.assertRaises(TypeError):
            policy(seed=False)

    def test_list_seed_rejected(self) -> None:
        with self.assertRaises(TypeError):
            policy(seed=[1])

    def test_bool_multiplier_rejected(self) -> None:
        with self.assertRaises(TypeError):
            policy(multiplier=True)

    def test_bool_timeout_rejected(self) -> None:
        with self.assertRaises(TypeError):
            policy(total_timeout=True)

    def test_nan_base_rejected(self) -> None:
        with self.assertRaises(BackoffError):
            policy(base_delay=float("nan"))

    def test_infinite_max_delay_rejected(self) -> None:
        with self.assertRaises(BackoffError):
            policy(max_delay=float("inf"))

    def test_nan_timeout_rejected(self) -> None:
        with self.assertRaises(BackoffError):
            policy(total_timeout=float("nan"))

    def test_too_large_int_base_raises_backoff_error_not_overflow(self) -> None:
        with self.assertRaises(BackoffError):
            policy(base_delay=10**400, max_delay=10**400)

    def test_too_large_int_timeout_raises_backoff_error(self) -> None:
        with self.assertRaises(BackoffError):
            policy(total_timeout=10**400)

    def test_negative_base_rejected(self) -> None:
        with self.assertRaises(BackoffError):
            policy(base_delay=-1.0)

    def test_max_below_base_rejected(self) -> None:
        with self.assertRaises(BackoffError):
            policy(base_delay=5.0, max_delay=4.0)

    def test_multiplier_below_one_rejected(self) -> None:
        with self.assertRaises(BackoffError):
            policy(multiplier=0.5)

    def test_negative_attempts_rejected(self) -> None:
        with self.assertRaises(BackoffError):
            policy(max_attempts=-1)

    def test_negative_timeout_rejected(self) -> None:
        with self.assertRaises(BackoffError):
            policy(total_timeout=-0.1)

    def test_compute_rejects_non_policy(self) -> None:
        with self.assertRaises(TypeError):
            compute_backoff_delays({"base_delay": 1.0})  # type: ignore[arg-type]

    def test_total_delay_rejects_list(self) -> None:
        with self.assertRaises(TypeError):
            total_delay([1.0, 2.0])  # type: ignore[arg-type]

    def test_total_delay_rejects_bool_element(self) -> None:
        with self.assertRaises(TypeError):
            total_delay((True,))

    def test_total_delay_rejects_nested_list_element(self) -> None:
        with self.assertRaises(TypeError):
            total_delay(([1.0],))  # type: ignore[arg-type]

    def test_total_delay_rejects_negative_element(self) -> None:
        with self.assertRaises(BackoffError):
            total_delay((1.0, -2.0))

    def test_total_delay_rejects_nan_element(self) -> None:
        with self.assertRaises(BackoffError):
            total_delay((float("nan"),))

    def test_total_delay_rejects_overflowing_sum(self) -> None:
        with self.assertRaises(BackoffError):
            total_delay((1e308, 1e308))

    def test_backoff_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(BackoffError, ValueError))


if __name__ == "__main__":
    unittest.main()
