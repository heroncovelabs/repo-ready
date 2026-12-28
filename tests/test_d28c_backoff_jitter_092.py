import math
import random
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28c_backoff_jitter_092 import (
    BackoffDelay,
    BackoffJitterError,
    BackoffPolicy,
    compute_backoff_schedule,
    policy_from_mapping,
)


def policy(**overrides) -> BackoffPolicy:
    kwargs = {"base_delay": 1.0, "max_delay": 20.0, "max_attempts": 6, "seed": 42}
    kwargs.update(overrides)
    return BackoffPolicy(**kwargs)


class TestComputeBackoffSchedule(unittest.TestCase):
    def test_matches_decorrelated_jitter_reference(self) -> None:
        rng = random.Random(42)
        previous, elapsed, expected = 1.0, 0.0, []
        for attempt in range(1, 7):
            previous = rng.uniform(1.0, min(20.0, previous * 3.0))
            delay = round(previous, 6)
            elapsed = round(elapsed + delay, 6)
            expected.append(BackoffDelay(attempt=attempt, delay=delay, elapsed=elapsed))
        self.assertEqual(compute_backoff_schedule(policy()), tuple(expected))

    def test_is_deterministic_per_seed(self) -> None:
        self.assertEqual(compute_backoff_schedule(policy()), compute_backoff_schedule(policy()))
        self.assertNotEqual(compute_backoff_schedule(policy(seed=1)), compute_backoff_schedule(policy(seed=2)))

    def test_does_not_touch_global_random_state(self) -> None:
        random.seed(123)
        expected = random.random()
        random.seed(123)
        compute_backoff_schedule(policy())
        self.assertEqual(random.random(), expected)

    def test_delays_are_bounded_and_ordered(self) -> None:
        schedule = compute_backoff_schedule(policy(max_attempts=50, max_delay=5.0, seed=9))
        self.assertEqual([item.attempt for item in schedule], list(range(1, 51)))
        for item in schedule:
            self.assertGreaterEqual(item.delay, 1.0)
            self.assertLessEqual(item.delay, 5.0)
        elapsed = [item.elapsed for item in schedule]
        self.assertEqual(elapsed, sorted(elapsed))
        self.assertAlmostEqual(elapsed[-1], math.fsum(item.delay for item in schedule), places=4)

    def test_multiplier_one_and_equal_bounds_give_constant_delays(self) -> None:
        for kwargs in ({"multiplier": 1.0}, {"max_delay": 1.0}):
            with self.subTest(kwargs=kwargs):
                schedule = compute_backoff_schedule(policy(max_attempts=3, **kwargs))
                self.assertEqual([item.delay for item in schedule], [1.0, 1.0, 1.0])
                self.assertEqual([item.elapsed for item in schedule], [1.0, 2.0, 3.0])

    def test_zero_attempts_or_zero_timeout_is_empty(self) -> None:
        self.assertEqual(compute_backoff_schedule(policy(max_attempts=0)), ())
        self.assertEqual(compute_backoff_schedule(policy(total_timeout=0)), ())

    def test_total_timeout_truncates_last_delay(self) -> None:
        uncapped = compute_backoff_schedule(policy())
        cap = uncapped[2].elapsed - 0.25
        capped = compute_backoff_schedule(policy(total_timeout=cap))
        self.assertEqual(capped[:2], uncapped[:2])
        self.assertEqual(len(capped), 3)
        self.assertEqual(capped[-1].elapsed, round(cap, 6))
        self.assertAlmostEqual(capped[-1].delay, uncapped[2].delay - 0.25, places=6)

    def test_total_timeout_exactly_at_boundary_stops(self) -> None:
        uncapped = compute_backoff_schedule(policy())
        capped = compute_backoff_schedule(policy(total_timeout=uncapped[1].elapsed))
        self.assertEqual(capped, uncapped[:2])

    def test_generous_timeout_changes_nothing(self) -> None:
        self.assertEqual(compute_backoff_schedule(policy(total_timeout=1e9)), compute_backoff_schedule(policy()))

    def test_accepts_integer_numbers(self) -> None:
        schedule = compute_backoff_schedule(policy(base_delay=2, max_delay=2, multiplier=2, total_timeout=5))
        self.assertEqual([item.delay for item in schedule], [2.0, 2.0, 1.0])

    def test_rejects_non_policy(self) -> None:
        for value in (None, {}, "policy"):
            with self.subTest(value=value), self.assertRaises(BackoffJitterError):
                compute_backoff_schedule(value)


class TestBackoffPolicyValidation(unittest.TestCase):
    def test_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            policy().seed = 1

    def test_rejects_invalid_values(self) -> None:
        bad = [
            {"base_delay": 0},
            {"base_delay": -1.0},
            {"base_delay": "1"},
            {"base_delay": True},
            {"base_delay": math.nan},
            {"max_delay": math.inf},
            {"max_delay": 0.5},
            {"max_delay": None},
            {"multiplier": 0.99},
            {"multiplier": "3"},
            {"max_attempts": -1},
            {"max_attempts": 2.0},
            {"max_attempts": False},
            {"total_timeout": -0.1},
            {"total_timeout": math.nan},
            {"total_timeout": "10"},
            {"seed": 1.5},
            {"seed": None},
            {"seed": True},
        ]
        for kwargs in bad:
            with self.subTest(kwargs=kwargs), self.assertRaises(BackoffJitterError):
                policy(**kwargs)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(BackoffJitterError, ValueError))


class TestPolicyFromMapping(unittest.TestCase):
    def test_builds_policy_with_defaults(self) -> None:
        built = policy_from_mapping({"base_delay": 0.5, "max_delay": 10, "max_attempts": 3})
        self.assertEqual(
            built,
            BackoffPolicy(base_delay=0.5, max_delay=10, max_attempts=3, multiplier=3.0, total_timeout=None, seed=0),
        )

    def test_builds_policy_with_all_keys(self) -> None:
        record = {
            "base_delay": 1.0,
            "max_delay": 20.0,
            "max_attempts": 6,
            "multiplier": 2.0,
            "total_timeout": 30.0,
            "seed": 42,
        }
        self.assertEqual(policy_from_mapping(record), BackoffPolicy(**record))

    def test_rejects_malformed_records(self) -> None:
        bad = [
            None,
            [],
            "base_delay=1",
            {},
            {"base_delay": 1.0, "max_delay": 2.0},
            {"base_delay": 1.0, "max_delay": 2.0, "max_attempts": 3, "jitter": "full"},
            {"base_delay": 1.0, "max_delay": 2.0, "max_attempts": 3, 1: "x"},
            {"base_delay": "fast", "max_delay": 2.0, "max_attempts": 3},
        ]
        for record in bad:
            with self.subTest(record=record), self.assertRaises(BackoffJitterError):
                policy_from_mapping(record)

    def test_error_lists_keys_sorted(self) -> None:
        with self.assertRaisesRegex(BackoffJitterError, "missing keys: max_attempts, max_delay$"):
            policy_from_mapping({"base_delay": 1.0})
        with self.assertRaisesRegex(BackoffJitterError, "unknown keys: a, b$"):
            policy_from_mapping({"base_delay": 1.0, "max_delay": 2.0, "max_attempts": 1, "b": 0, "a": 0})


if __name__ == "__main__":
    unittest.main()
