import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28c_backoff_jitter_152 import (
    BackoffError,
    BackoffPolicy,
    BackoffSchedule,
    compute_backoff_schedule,
)


class TestBackoffPolicyValidation(unittest.TestCase):
    def make(self, **overrides) -> BackoffPolicy:
        kwargs = {"base": 1.0, "cap": 10.0, "max_attempts": 3, "total_timeout": 100.0, "seed": 1}
        kwargs.update(overrides)
        return BackoffPolicy(**kwargs)

    def test_valid_policy(self) -> None:
        policy = self.make()
        self.assertEqual(policy.base, 1.0)
        self.assertEqual(policy.seed, 1)

    def test_rejects_non_positive_base(self) -> None:
        for bad in (0, 0.0, -1):
            with self.subTest(bad=bad), self.assertRaises(BackoffError):
                self.make(base=bad)

    def test_rejects_cap_below_base(self) -> None:
        with self.assertRaises(BackoffError):
            self.make(base=2.0, cap=1.0)

    def test_cap_equal_to_base_is_allowed(self) -> None:
        self.assertEqual(self.make(base=2.0, cap=2.0).cap, 2.0)

    def test_rejects_negative_total_timeout(self) -> None:
        with self.assertRaises(BackoffError):
            self.make(total_timeout=-0.5)

    def test_zero_total_timeout_allowed(self) -> None:
        self.assertEqual(self.make(total_timeout=0).total_timeout, 0)

    def test_rejects_non_finite_numbers(self) -> None:
        for field in ("base", "cap", "total_timeout"):
            for bad in (float("nan"), float("inf")):
                with self.subTest(field=field, bad=bad), self.assertRaises(BackoffError):
                    self.make(**{field: bad})

    def test_rejects_bool_and_string_numbers(self) -> None:
        with self.assertRaises(BackoffError):
            self.make(base=True)
        with self.assertRaises(BackoffError):
            self.make(cap="10")

    def test_rejects_bad_max_attempts(self) -> None:
        for bad in (-1, 1.5, True, "3"):
            with self.subTest(bad=bad), self.assertRaises(BackoffError):
                self.make(max_attempts=bad)

    def test_rejects_bad_seed(self) -> None:
        for bad in (1.0, None, False):
            with self.subTest(bad=bad), self.assertRaises(BackoffError):
                self.make(seed=bad)

    def test_policy_is_frozen(self) -> None:
        policy = self.make()
        with self.assertRaises(FrozenInstanceError):
            policy.base = 5.0  # type: ignore[misc]


class TestComputeBackoffSchedule(unittest.TestCase):
    def test_first_delay_is_base_and_rest_are_bounded(self) -> None:
        schedule = compute_backoff_schedule(
            BackoffPolicy(base=1.0, cap=10.0, max_attempts=6, total_timeout=1000.0, seed=7)
        )
        self.assertIsInstance(schedule, BackoffSchedule)
        self.assertEqual(len(schedule.delays), 6)
        self.assertEqual(schedule.delays[0], 1.0)
        for delay in schedule.delays:
            self.assertGreaterEqual(delay, 1.0)
            self.assertLessEqual(delay, 10.0)
        self.assertFalse(schedule.truncated)
        self.assertAlmostEqual(schedule.total, sum(schedule.delays))

    def test_each_delay_bounded_by_three_times_previous(self) -> None:
        schedule = compute_backoff_schedule(
            BackoffPolicy(base=1.0, cap=1000.0, max_attempts=8, total_timeout=1e9, seed=3)
        )
        for previous, current in zip(schedule.delays, schedule.delays[1:]):
            self.assertLessEqual(current, previous * 3 + 1e-9)
            self.assertGreaterEqual(current, 1.0)

    def test_deterministic_for_same_seed(self) -> None:
        policy = BackoffPolicy(base=0.5, cap=20.0, max_attempts=5, total_timeout=500.0, seed=42)
        self.assertEqual(compute_backoff_schedule(policy), compute_backoff_schedule(policy))

    def test_different_seeds_differ(self) -> None:
        first = compute_backoff_schedule(BackoffPolicy(1.0, 1000.0, 6, 1e9, seed=1))
        second = compute_backoff_schedule(BackoffPolicy(1.0, 1000.0, 6, 1e9, seed=2))
        self.assertNotEqual(first.delays, second.delays)

    def test_cap_is_respected(self) -> None:
        schedule = compute_backoff_schedule(BackoffPolicy(1.0, 2.0, 10, 1e9, seed=5))
        for delay in schedule.delays:
            self.assertLessEqual(delay, 2.0)

    def test_base_equals_cap_gives_constant_delays(self) -> None:
        schedule = compute_backoff_schedule(BackoffPolicy(3.0, 3.0, 4, 1e9, seed=9))
        self.assertEqual(schedule.delays, (3.0, 3.0, 3.0, 3.0))
        self.assertEqual(schedule.total, 12.0)

    def test_zero_attempts_is_empty(self) -> None:
        schedule = compute_backoff_schedule(BackoffPolicy(1.0, 5.0, 0, 10.0, seed=0))
        self.assertEqual(schedule.delays, ())
        self.assertEqual(schedule.total, 0)
        self.assertFalse(schedule.truncated)

    def test_timeout_truncates_schedule(self) -> None:
        schedule = compute_backoff_schedule(BackoffPolicy(base=1.0, cap=1.0, max_attempts=10, total_timeout=3.5, seed=0))
        self.assertEqual(schedule.delays, (1.0, 1.0, 1.0))
        self.assertEqual(schedule.total, 3.0)
        self.assertTrue(schedule.truncated)

    def test_total_never_exceeds_timeout(self) -> None:
        for seed in range(10):
            schedule = compute_backoff_schedule(BackoffPolicy(0.5, 30.0, 20, 60.0, seed=seed))
            self.assertLessEqual(schedule.total, 60.0 + 1e-9)

    def test_timeout_zero_yields_no_delays(self) -> None:
        schedule = compute_backoff_schedule(BackoffPolicy(1.0, 5.0, 3, 0.0, seed=0))
        self.assertEqual(schedule.delays, ())
        self.assertTrue(schedule.truncated)

    def test_timeout_exactly_fits_all_attempts(self) -> None:
        schedule = compute_backoff_schedule(BackoffPolicy(1.0, 1.0, 4, 4.0, seed=0))
        self.assertEqual(schedule.delays, (1.0, 1.0, 1.0, 1.0))
        self.assertEqual(schedule.total, 4.0)
        self.assertFalse(schedule.truncated)

    def test_generous_budget_is_not_truncated(self) -> None:
        schedule = compute_backoff_schedule(BackoffPolicy(1.0, 5.0, 3, 1000.0, seed=4))
        self.assertEqual(len(schedule.delays), 3)
        self.assertFalse(schedule.truncated)

    def test_single_attempt_over_budget_is_empty_and_truncated(self) -> None:
        schedule = compute_backoff_schedule(BackoffPolicy(2.0, 2.0, 1, 1.0, seed=0))
        self.assertEqual(schedule.delays, ())
        self.assertEqual(schedule.total, 0)
        self.assertTrue(schedule.truncated)

    def test_first_delay_is_base_even_with_seed_zero(self) -> None:
        schedule = compute_backoff_schedule(BackoffPolicy(0.25, 8.0, 1, 10.0, seed=0))
        self.assertEqual(schedule.delays, (0.25,))

    def test_rejects_non_policy(self) -> None:
        with self.assertRaises(BackoffError):
            compute_backoff_schedule({"base": 1.0})  # type: ignore[arg-type]
        with self.assertRaises(BackoffError):
            compute_backoff_schedule(None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
