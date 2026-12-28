import math
import unittest

from repo_ready.d28c_backoff_jitter_172 import (
    BackoffJitterError,
    BackoffPolicy,
    BackoffStep,
    compute_backoff_schedule,
    policy_from_mapping,
)


class TestBackoffPolicy(unittest.TestCase):
    def test_defaults_and_normalisation(self) -> None:
        policy = BackoffPolicy(base_delay=1, max_delay=5, multiplier=2, total_timeout=7)
        self.assertEqual(policy, BackoffPolicy(1.0, 5.0, 2.0, 5, 7.0, 0))
        self.assertIsInstance(policy.base_delay, float)
        self.assertIsInstance(policy.total_timeout, float)
        self.assertIsNone(BackoffPolicy().total_timeout)

    def test_boundary_values_are_accepted(self) -> None:
        BackoffPolicy(base_delay=2.0, max_delay=2.0)
        BackoffPolicy(multiplier=1.0)
        BackoffPolicy(max_attempts=0)
        BackoffPolicy(total_timeout=0)
        BackoffPolicy(seed=-3)

    def test_rejects_invalid_values(self) -> None:
        bad = [
            {"base_delay": 0},
            {"base_delay": -1.0},
            {"base_delay": math.nan},
            {"base_delay": "1"},
            {"base_delay": True},
            {"max_delay": math.inf},
            {"base_delay": 2.0, "max_delay": 1.0},
            {"multiplier": 0.5},
            {"multiplier": None},
            {"max_attempts": -1},
            {"max_attempts": 2.0},
            {"max_attempts": False},
            {"total_timeout": -0.1},
            {"total_timeout": math.inf},
            {"total_timeout": "5"},
            {"seed": 1.5},
            {"seed": True},
            {"seed": None},
        ]
        for kwargs in bad:
            with self.subTest(kwargs=kwargs), self.assertRaises(BackoffJitterError):
                BackoffPolicy(**kwargs)

    def test_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            BackoffPolicy(base_delay=-1)


class TestComputeBackoffSchedule(unittest.TestCase):
    def test_happy_path_is_bounded_and_ordered(self) -> None:
        policy = BackoffPolicy(base_delay=0.5, max_delay=4.0, multiplier=3.0, max_attempts=8, seed=42)
        steps = compute_backoff_schedule(policy)
        self.assertEqual([step.attempt for step in steps], list(range(1, 9)))
        previous = policy.base_delay
        elapsed = 0.0
        for step in steps:
            self.assertIsInstance(step, BackoffStep)
            self.assertGreaterEqual(step.delay, policy.base_delay)
            self.assertLessEqual(step.delay, min(policy.max_delay, previous * policy.multiplier))
            elapsed = round(elapsed + step.delay, 6)
            self.assertEqual(step.elapsed, elapsed)
            previous = step.delay

    def test_same_seed_is_deterministic(self) -> None:
        policy = BackoffPolicy(max_attempts=10, seed=7)
        self.assertEqual(compute_backoff_schedule(policy), compute_backoff_schedule(policy))
        self.assertEqual(
            compute_backoff_schedule(policy),
            compute_backoff_schedule(BackoffPolicy(max_attempts=10, seed=7)),
        )

    def test_different_seeds_differ(self) -> None:
        first = compute_backoff_schedule(BackoffPolicy(max_attempts=5, seed=1))
        second = compute_backoff_schedule(BackoffPolicy(max_attempts=5, seed=2))
        self.assertNotEqual(first, second)

    def test_prefix_is_stable_when_attempts_grow(self) -> None:
        short = compute_backoff_schedule(BackoffPolicy(max_attempts=3, seed=9))
        long = compute_backoff_schedule(BackoffPolicy(max_attempts=6, seed=9))
        self.assertEqual(long[:3], short)

    def test_zero_attempts_is_empty(self) -> None:
        self.assertEqual(compute_backoff_schedule(BackoffPolicy(max_attempts=0)), ())

    def test_zero_timeout_is_empty(self) -> None:
        self.assertEqual(compute_backoff_schedule(BackoffPolicy(total_timeout=0)), ())

    def test_fixed_delay_when_bounds_collapse(self) -> None:
        steps = compute_backoff_schedule(BackoffPolicy(base_delay=1.5, max_delay=1.5, max_attempts=3))
        self.assertEqual(
            steps,
            (BackoffStep(1, 1.5, 1.5), BackoffStep(2, 1.5, 3.0), BackoffStep(3, 1.5, 4.5)),
        )

    def test_multiplier_one_repeats_base(self) -> None:
        steps = compute_backoff_schedule(BackoffPolicy(base_delay=0.25, multiplier=1.0, max_attempts=4))
        self.assertEqual([step.delay for step in steps], [0.25] * 4)

    def test_total_timeout_truncates_last_step(self) -> None:
        policy = BackoffPolicy(base_delay=1.0, max_delay=1.0, max_attempts=10, total_timeout=3.5)
        steps = compute_backoff_schedule(policy)
        self.assertEqual([step.delay for step in steps], [1.0, 1.0, 1.0, 0.5])
        self.assertEqual(steps[-1].elapsed, 3.5)

    def test_total_timeout_exact_fit_stops_cleanly(self) -> None:
        policy = BackoffPolicy(base_delay=1.0, max_delay=1.0, max_attempts=10, total_timeout=3.0)
        steps = compute_backoff_schedule(policy)
        self.assertEqual([step.elapsed for step in steps], [1.0, 2.0, 3.0])

    def test_total_timeout_never_exceeded_with_jitter(self) -> None:
        for seed in range(20):
            policy = BackoffPolicy(base_delay=0.1, max_delay=5.0, max_attempts=50, total_timeout=12.3, seed=seed)
            steps = compute_backoff_schedule(policy)
            with self.subTest(seed=seed):
                self.assertTrue(steps)
                self.assertLessEqual(steps[-1].elapsed, 12.3)
                self.assertTrue(all(step.delay > 0 for step in steps))

    def test_timeout_larger_than_schedule_has_no_effect(self) -> None:
        uncapped = compute_backoff_schedule(BackoffPolicy(max_attempts=4, seed=3))
        capped = compute_backoff_schedule(BackoffPolicy(max_attempts=4, seed=3, total_timeout=1000))
        self.assertEqual(capped, uncapped)

    def test_rejects_non_policy(self) -> None:
        for value in (None, {}, "policy"):
            with self.subTest(value=value), self.assertRaises(BackoffJitterError):
                compute_backoff_schedule(value)


class TestPolicyFromMapping(unittest.TestCase):
    def test_empty_record_uses_defaults(self) -> None:
        self.assertEqual(policy_from_mapping({}), BackoffPolicy())

    def test_full_record(self) -> None:
        record = {
            "base_delay": 0.2,
            "max_delay": 3,
            "multiplier": 2.5,
            "max_attempts": 4,
            "total_timeout": 6,
            "seed": 11,
        }
        self.assertEqual(policy_from_mapping(record), BackoffPolicy(0.2, 3.0, 2.5, 4, 6.0, 11))

    def test_explicit_none_timeout(self) -> None:
        self.assertIsNone(policy_from_mapping({"total_timeout": None}).total_timeout)

    def test_rejects_malformed_records(self) -> None:
        bad = [
            None,
            [],
            [("seed", 1)],
            "seed=1",
            {"jitter": "full"},
            {1: 2},
            {"seed": "1"},
            {"max_attempts": -2},
            {"base_delay": None},
        ]
        for record in bad:
            with self.subTest(record=record), self.assertRaises(BackoffJitterError):
                policy_from_mapping(record)

    def test_unknown_keys_are_reported_sorted(self) -> None:
        with self.assertRaisesRegex(BackoffJitterError, "unknown policy keys: alpha, zeta"):
            policy_from_mapping({"zeta": 1, "alpha": 2, "seed": 0})


if __name__ == "__main__":
    unittest.main()
