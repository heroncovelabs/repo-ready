import math
import unittest

from repo_ready.d28c_backoff_jitter_052 import (
    BackoffError,
    BackoffPolicy,
    BackoffStep,
    compute_delays,
    compute_schedule,
)


class TestBackoffPolicy(unittest.TestCase):
    def test_defaults_and_normalization(self) -> None:
        policy = BackoffPolicy(base_delay=1, max_delay=10)
        self.assertEqual(policy.multiplier, 3.0)
        self.assertEqual(policy.max_attempts, 5)
        self.assertIsNone(policy.total_timeout)
        self.assertEqual(policy.seed, 0)
        self.assertIsInstance(policy.base_delay, float)
        self.assertIsInstance(policy.max_delay, float)

    def test_total_timeout_is_normalized_to_float(self) -> None:
        self.assertIsInstance(BackoffPolicy(1, 2, total_timeout=5).total_timeout, float)

    def test_rejects_invalid_values(self) -> None:
        bad = [
            {"base_delay": 0, "max_delay": 1},
            {"base_delay": -1, "max_delay": 1},
            {"base_delay": 2, "max_delay": 1},
            {"base_delay": "1", "max_delay": 2},
            {"base_delay": True, "max_delay": 2},
            {"base_delay": 1, "max_delay": math.inf},
            {"base_delay": math.nan, "max_delay": 1},
            {"base_delay": 1, "max_delay": 2, "multiplier": 0.5},
            {"base_delay": 1, "max_delay": 2, "multiplier": None},
            {"base_delay": 1, "max_delay": 2, "max_attempts": -1},
            {"base_delay": 1, "max_delay": 2, "max_attempts": 2.0},
            {"base_delay": 1, "max_delay": 2, "max_attempts": False},
            {"base_delay": 1, "max_delay": 2, "total_timeout": 0},
            {"base_delay": 1, "max_delay": 2, "total_timeout": -3},
            {"base_delay": 1, "max_delay": 2, "total_timeout": "5"},
            {"base_delay": 1, "max_delay": 2, "seed": 1.5},
            {"base_delay": 1, "max_delay": 2, "seed": "x"},
        ]
        for kwargs in bad:
            with self.subTest(kwargs=kwargs), self.assertRaises(BackoffError):
                BackoffPolicy(**kwargs)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(BackoffError, ValueError))


class TestFromMapping(unittest.TestCase):
    def test_builds_policy(self) -> None:
        policy = BackoffPolicy.from_mapping({"base_delay": 0.5, "max_delay": 4, "seed": 7, "max_attempts": 3})
        self.assertEqual(policy, BackoffPolicy(0.5, 4.0, max_attempts=3, seed=7))

    def test_rejects_malformed_records(self) -> None:
        bad = [
            None,
            [("base_delay", 1)],
            {},
            {"base_delay": 1},
            {"max_delay": 1},
            {"base_delay": 1, "max_delay": 2, "jitter": "full"},
            {"base_delay": 1, "max_delay": 2, 3: "x"},
            {"base_delay": "fast", "max_delay": 2},
        ]
        for record in bad:
            with self.subTest(record=record), self.assertRaises(BackoffError):
                BackoffPolicy.from_mapping(record)  # type: ignore[arg-type]

    def test_unknown_keys_reported_sorted(self) -> None:
        with self.assertRaisesRegex(BackoffError, "unknown policy keys: alpha, zeta"):
            BackoffPolicy.from_mapping({"base_delay": 1, "max_delay": 2, "zeta": 1, "alpha": 2})


class TestComputeSchedule(unittest.TestCase):
    def test_zero_attempts_yields_empty_schedule(self) -> None:
        policy = BackoffPolicy(1, 10, max_attempts=0)
        self.assertEqual(compute_schedule(policy), ())
        self.assertEqual(compute_delays(policy), ())

    def test_first_delay_is_base(self) -> None:
        self.assertEqual(compute_schedule(BackoffPolicy(0.25, 10, max_attempts=1)), (BackoffStep(1, 0.25, 0.25),))

    def test_same_seed_is_deterministic(self) -> None:
        policy = BackoffPolicy(0.1, 30, max_attempts=20, seed=42)
        self.assertEqual(compute_schedule(policy), compute_schedule(BackoffPolicy(0.1, 30, max_attempts=20, seed=42)))

    def test_different_seeds_differ(self) -> None:
        first = compute_delays(BackoffPolicy(0.1, 30, max_attempts=10, seed=1))
        second = compute_delays(BackoffPolicy(0.1, 30, max_attempts=10, seed=2))
        self.assertNotEqual(first, second)

    def test_delays_respect_bounds_and_recurrence(self) -> None:
        for seed in range(25):
            policy = BackoffPolicy(0.5, 8, multiplier=3, max_attempts=15, seed=seed)
            delays = compute_delays(policy)
            self.assertEqual(len(delays), 15)
            for previous, delay in zip(delays, delays[1:]):
                with self.subTest(seed=seed, delay=delay):
                    self.assertGreaterEqual(delay, policy.base_delay)
                    self.assertLessEqual(delay, min(policy.max_delay, previous * policy.multiplier))

    def test_schedule_is_ordered_with_cumulative_elapsed(self) -> None:
        steps = compute_schedule(BackoffPolicy(1, 20, max_attempts=8, seed=3))
        self.assertEqual([step.attempt for step in steps], list(range(1, 9)))
        running = 0.0
        for step in steps:
            running += step.delay
            self.assertAlmostEqual(step.elapsed, running)

    def test_base_equal_to_max_gives_constant_delays(self) -> None:
        self.assertEqual(compute_delays(BackoffPolicy(2, 2, max_attempts=4, seed=9)), (2.0, 2.0, 2.0, 2.0))

    def test_multiplier_one_stays_at_base(self) -> None:
        self.assertEqual(compute_delays(BackoffPolicy(1.5, 10, multiplier=1, max_attempts=3)), (1.5, 1.5, 1.5))

    def test_total_timeout_truncates_final_step(self) -> None:
        steps = compute_schedule(BackoffPolicy(2, 2, max_attempts=10, total_timeout=5))
        self.assertEqual(steps, (BackoffStep(1, 2.0, 2.0), BackoffStep(2, 2.0, 4.0), BackoffStep(3, 1.0, 5.0)))

    def test_total_timeout_exact_boundary(self) -> None:
        steps = compute_schedule(BackoffPolicy(2, 2, max_attempts=10, total_timeout=6))
        self.assertEqual([step.delay for step in steps], [2.0, 2.0, 2.0])
        self.assertEqual(steps[-1].elapsed, 6.0)

    def test_total_timeout_smaller_than_base(self) -> None:
        self.assertEqual(compute_schedule(BackoffPolicy(3, 5, total_timeout=0.5)), (BackoffStep(1, 0.5, 0.5),))

    def test_total_timeout_never_exceeded_with_jitter(self) -> None:
        for seed in range(25):
            with self.subTest(seed=seed):
                steps = compute_schedule(BackoffPolicy(0.2, 5, max_attempts=50, total_timeout=12.5, seed=seed))
                self.assertLessEqual(steps[-1].elapsed, 12.5)
                self.assertAlmostEqual(sum(step.delay for step in steps), steps[-1].elapsed)
                self.assertTrue(all(step.delay > 0 for step in steps))

    def test_unreached_timeout_does_not_change_schedule(self) -> None:
        capped = compute_delays(BackoffPolicy(0.1, 1, max_attempts=5, total_timeout=1000, seed=4))
        uncapped = compute_delays(BackoffPolicy(0.1, 1, max_attempts=5, seed=4))
        self.assertEqual(capped, uncapped)

    def test_rejects_non_policy(self) -> None:
        for value in (None, {"base_delay": 1, "max_delay": 2}):
            with self.subTest(value=value), self.assertRaises(BackoffError):
                compute_schedule(value)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
